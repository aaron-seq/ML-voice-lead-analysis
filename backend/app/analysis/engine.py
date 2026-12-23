"""The analysis engine.

Single entry point: give it a transcript, get a ``CallAnalysis``. Pure and
synchronous -- no I/O, no database, no network -- which is what makes it
trivially testable and safe to run in a worker, a Lambda or a CLI.

The engine is deterministic: the same transcript always produces the same
analysis for a given ``ENGINE_VERSION``. Tests assert this directly, because a
scoring system that drifts silently between runs cannot be trusted or debugged.
"""

from __future__ import annotations

import logging
import time

from app.analysis import diarization, parsing, scoring, signals
from app.analysis import dynamics as dynamics_mod
from app.analysis import outcome as outcome_mod
from app.analysis.sentiment import (
    LexiconSentimentAnalyzer,
    SentimentAnalyzer,
    analyse_sentiment,
    build_analyzer,
)
from app.core.config import Settings
from app.core.metrics import record_analysis, record_dynamics
from app.domain.models import (
    ENGINE_VERSION,
    AnalysisMetadata,
    CallAnalysis,
    SpeakerRole,
    Transcript,
    utcnow,
)

logger = logging.getLogger(__name__)

# Below this, a "call" is a voicemail or a fragment. Still analysed, but the
# result carries a warning so nobody builds a forecast on it.
_MIN_MEANINGFUL_WORDS = 40


class AnalysisEngine:
    """Orchestrates the analyzers into a complete call analysis.

    Construct once and reuse: building the sentiment analyzer may load a model,
    and the phrase matchers are compiled at import time.
    """

    def __init__(self, sentiment_analyzer: SentimentAnalyzer | None = None) -> None:
        self._sentiment = sentiment_analyzer or LexiconSentimentAnalyzer()

    @classmethod
    def from_settings(cls, settings: Settings) -> AnalysisEngine:
        return cls(
            build_analyzer(
                use_transformer=settings.enable_transformer_sentiment,
                model_name=settings.transformer_model,
                use_trained=settings.enable_trained_sentiment,
            )
        )

    def analyse_text(
        self, content: str | bytes, call_id: str, filename: str | None = None
    ) -> tuple[Transcript, CallAnalysis]:
        """Parse raw transcript content and analyse it in one step.

        Returns the *role-enriched* transcript -- the same one the analysis was
        computed from -- so that a caller persisting both cannot end up with a
        stored transcript whose speaker roles disagree with the analysis that
        cites them.
        """
        transcript = parsing.parse_transcript(content, filename=filename)
        transcript = diarization.infer_roles(transcript)
        return transcript, self.analyse(transcript, call_id)

    def analyse(self, transcript: Transcript, call_id: str) -> CallAnalysis:
        """Run every analyzer over an already-parsed transcript.

        Role inference is idempotent, so this is safe to call with either a
        raw or an already-enriched transcript.
        """
        started = time.perf_counter()
        warnings: list[str] = []

        # Roles first: signal attribution, talk metrics and per-role sentiment
        # all depend on knowing who is who.
        transcript = diarization.infer_roles(transcript)
        unattributed = dynamics_mod.unattributed_share(transcript)
        roles_uncertain = unattributed > diarization.MAX_UNATTRIBUTED_SHARE
        if roles_uncertain and len({s.speaker.lower() for s in transcript.segments}) > 2:
            unplaced = list(dict.fromkeys(
                seg.speaker for seg in transcript.segments
                if seg.role is SpeakerRole.UNKNOWN
            ))
            names = ", ".join(unplaced[:3]) + (", ..." if len(unplaced) > 3 else "")
            warnings.append(
                f"{unattributed:.0%} of the talk is from speakers whose side of "
                f"the call is not known ({names}). No talk ratio is reported and "
                "engagement is scored neutrally. Label every speaker with a "
                "role, for example Rep, Sales Engineer, Prospect or Customer 2."
            )
        elif roles_uncertain:
            warnings.append(
                "Speaker roles could not be inferred. Signals are attributed "
                "conservatively and engagement is scored neutrally. Supply a "
                "diarised transcript for a materially better analysis."
            )

        if transcript.word_count < _MIN_MEANINGFUL_WORDS:
            warnings.append(
                f"Transcript is very short ({transcript.word_count} words); "
                "treat the score as indicative only."
            )

        sentiment = analyse_sentiment(transcript, self._sentiment)
        detected_signals = signals.detect_signals(transcript)
        objections = signals.detect_objections(transcript)
        talk = outcome_mod.compute_talk_metrics(transcript)
        if roles_uncertain:
            talk = talk.model_copy(update={
                "roles_uncertain": True,
                "rep_talk_ratio": 0.0,
                "prospect_talk_ratio": 0.0,
            })
        call_outcome = outcome_mod.classify_outcome(transcript)
        if call_outcome.superseded_rejection is not None:
            # Overriding a rejection is a judgement call, so say so where a
            # reviewer will see it, quoting the words that were overridden.
            overridden = call_outcome.superseded_rejection
            warnings.append(
                f'The {overridden.role.value} said "{overridden.matched_phrase}", but '
                "a day to meet was agreed later in the call, so the outcome is "
                f"recorded as {call_outcome.label.value.replace('_', ' ')} instead of "
                f'a rejection. Worth a listen: "{overridden.quote}"'
            )

        call_dynamics = dynamics_mod.analyse_dynamics(transcript)
        call_dynamics.observations = dynamics_mod.describe(call_dynamics)
        if not call_dynamics.available and transcript.duration_s is not None:
            # The transcript has an overall duration but not per-segment
            # timings, so it is worth saying why the dynamics block is empty.
            warnings.append(
                "Conversation dynamics unavailable: "
                f"{call_dynamics.unavailable_reason}"
            )

        # A prospect who objects and then agrees a day has got past the
        # objection, exactly as with a rejection. It is still reported and still
        # costs its penalty; it just no longer writes the lead off by itself.
        agreements = outcome_mod.slot_agreements(transcript)
        standing_objections = (
            signals.detect_objections(transcript, settled=agreements)
            if agreements else objections
        )

        lead_score = scoring.score_lead(
            transcript=transcript,
            signals=detected_signals,
            objections=objections,
            sentiment=sentiment,
            talk=talk,
            dynamics=call_dynamics,
            outcome_is_rejection=call_outcome.label in outcome_mod.REJECTION_OUTCOMES,
            standing_objections=standing_objections,
        )

        summary = outcome_mod.summarise(
            transcript, detected_signals, objections, call_outcome, lead_score, talk
        )
        next_actions = outcome_mod.recommend_actions(
            lead_score, detected_signals, objections, call_outcome
        )
        topics = outcome_mod.extract_topics(transcript)

        actual_duration = transcript.duration_s
        duration = (
            actual_duration
            if actual_duration is not None
            else transcript.estimated_duration_s()
        )
        if actual_duration is None:
            warnings.append(
                "Transcript carried no timings; duration is estimated from word "
                "count at 150 wpm."
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record_analysis(
            band=lead_score.band.value,
            outcome=call_outcome.label.value,
            duration_s=elapsed_ms / 1000.0,
        )
        # Tracks what share of a team's corpus actually carries timings, which
        # is the difference between this product measuring talk balance in
        # seconds or in words. Actionable: it points at the transcript export.
        record_dynamics(available=call_dynamics.available)
        logger.info(
            "Analysed call",
            extra={
                "call_id": call_id,
                "words": transcript.word_count,
                "lead_score": lead_score.score,
                "band": lead_score.band.value,
                "outcome": call_outcome.label.value,
                "processing_ms": round(elapsed_ms, 2),
            },
        )

        return CallAnalysis(
            call_id=call_id,
            analyzed_at=utcnow(),
            summary=summary,
            sentiment=sentiment,
            signals=detected_signals,
            objections=objections,
            lead_score=lead_score,
            outcome=call_outcome,
            next_actions=next_actions,
            talk_metrics=talk,
            dynamics=call_dynamics,
            topics=topics,
            metadata=AnalysisMetadata(
                engine_version=ENGINE_VERSION,
                analyzers={
                    "sentiment": self._sentiment.name,
                    "signals": "lexicon-v1",
                    "objections": "lexicon-v1",
                    "scoring": "weighted-rubric-v1",
                    "outcome": "lexicon-v1",
                    "diarization": "heuristic-v1",
                    "dynamics": "timings-v1",
                },
                processing_ms=round(elapsed_ms, 2),
                word_count=transcript.word_count,
                duration_s=round(duration, 2),
                duration_is_estimated=actual_duration is None,
                warnings=warnings,
            ),
        )
