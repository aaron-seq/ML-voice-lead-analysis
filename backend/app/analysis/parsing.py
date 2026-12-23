"""Transcript ingestion.

Accepts the formats teams actually have and normalises them into a
``Transcript``. Format is sniffed from content, not the file extension, because
in practice ``.json`` covers at least four incompatible shapes.

Supported:
  * AWS Transcribe JSON (with or without speaker labels)
  * OpenAI Whisper JSON (``segments`` array)
  * CallSense native JSON (a serialised ``Transcript``)
  * Generic ``{"segments": [...]}`` / ``{"turns": [...]}`` shapes
  * WebVTT and SRT subtitles
  * Diarised plain text (``Speaker 1: hello``)
  * Unlabelled plain text
"""

from __future__ import annotations

import codecs
import json
import re
from collections import Counter
from typing import Any

from app.analysis.lexicons import STOPWORDS
from app.analysis.text import clean_transcript_text, split_sentences
from app.core.errors import EmptyTranscriptError, UnsupportedFormatError
from app.domain.models import SpeakerRole, Transcript, TranscriptSegment

# A speaker name starts with a letter of any script ("Élodie", "Прия") and holds
# no sentence punctuation. Its length is bounded, which bounds backtracking.
_NAME = r"(?P<speaker>[^\W\d_][^:<>\[\]{}\"\u201c\u201d?!,;\t]{0,40}?)"
_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:\[(?P<ts>[\d:.,]+)\]\s*)?"
    # The colon in "10:30" or "https://" does not end a name.
    + _NAME + r"\s*(?!(?<=\d):\d|://)[:>]\s*"
    r"(?P<text>.*)$"
)
# "Dana Lee  0:12" or "Dana Lee (00:12):", with the speech on the lines below.
_SPEAKER_HEADER_RE = re.compile(
    "^" + _NAME + r"\s+[\[(]?(?P<ts>\d{1,2}(?::\d{2}){1,2})[\])]?(?:\s*:)?(?P<text>)$"
)
_VTT_CUE_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
    r"(?P<end>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
)
# Tag and annotation patterns exclude their own opening character, here and in
# text.py: a match never scans past the next opener, which keeps parsing linear.
_VTT_VOICE_RE = re.compile(r"<v\s([^<>]+)>", re.IGNORECASE)
_VTT_TAG_RE = re.compile(r"</?[a-z][^<>]*>")
_VTT_COMMENT_RE = re.compile(r"(?:WEBVTT|NOTE|STYLE|REGION)(?:\s|$)")


def _timestamp_to_seconds(value: str) -> float:
    """Parse ``HH:MM:SS.mmm`` / ``MM:SS.mmm`` into seconds."""
    value = value.replace(",", ".")
    parts = value.split(":")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def _finalise(
    raw_segments: list[dict[str, Any]],
    source_format: str,
    language: str = "en",
) -> Transcript:
    """Clean, drop empties and index a list of raw segment dicts."""
    segments: list[TranscriptSegment] = []
    for item in raw_segments:
        text = clean_transcript_text(str(item.get("text", "")))
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                index=len(segments),
                speaker=str(item.get("speaker") or "unknown"),
                role=item.get("role", SpeakerRole.UNKNOWN),
                text=text,
                start_s=item.get("start_s"),
                end_s=item.get("end_s"),
            )
        )
    if not segments:
        raise EmptyTranscriptError(
            "Transcript contains no usable text after cleaning",
            source_format=source_format,
        )
    return Transcript(source_format=source_format, segments=segments, language=language)


# --------------------------------------------------------------------------
# JSON dialects
# --------------------------------------------------------------------------


def _parse_aws_transcribe(payload: dict[str, Any]) -> Transcript:
    """AWS Transcribe output.

    When speaker labels are present, items are grouped into turns by the
    ``speaker_labels`` segment list. Otherwise the flat transcript string is
    split into sentences so downstream timeline analysis still has structure.
    """
    results = payload["results"]
    language = payload.get("LanguageCode", "en").split("-")[0]

    items = results.get("items", [])
    labels = results.get("speaker_labels", {}).get("segments", [])

    if labels and items:
        # Labels say which segment each start time belongs to. Walking the items
        # themselves keeps every word, and the punctuation that follows it:
        # punctuation carries no timing, so no label refers to it.
        segment_at = {
            entry["start_time"]: index
            for index, seg in enumerate(labels)
            for entry in seg.get("items", [])
        }
        words: list[list[str]] = [[] for _ in labels]
        current = 0
        for item in items if segment_at else []:
            content = item["alternatives"][0]["content"]
            if item.get("type") != "punctuation":
                current = segment_at.get(item.get("start_time"), current)
                words[current].append(content)
            elif words[current]:
                words[current][-1] += content
        raw: list[dict[str, Any]] = [
            {
                "speaker": seg.get("speaker_label", "unknown"),
                "text": " ".join(spoken),
                "start_s": float(seg["start_time"]),
                "end_s": float(seg["end_time"]),
            }
            for seg, spoken in zip(labels, words, strict=True)
            if spoken
        ]
        if raw:
            return _finalise(raw, "aws_transcribe", language)

    transcripts = results.get("transcripts", [])
    if not transcripts:
        raise UnsupportedFormatError("AWS Transcribe payload has no transcripts")
    text = transcripts[0].get("transcript", "")
    raw = [{"speaker": "unknown", "text": sentence} for sentence in split_sentences(text)]
    return _finalise(raw or [{"speaker": "unknown", "text": text}],
                     "aws_transcribe", language)


def _parse_segment_list(
    payload: dict[str, Any], key: str, source_format: str
) -> Transcript:
    """Whisper-style and generic ``{key: [{start, end, text, speaker}]}``."""
    raw = []
    for item in payload[key]:
        if not isinstance(item, dict):
            continue
        raw.append({
            "speaker": item.get("speaker") or item.get("speaker_label") or "unknown",
            "role": item.get("role", SpeakerRole.UNKNOWN),
            "text": item.get("text") or item.get("content") or "",
            "start_s": _coerce_float(item.get("start", item.get("start_s"))),
            "end_s": _coerce_float(item.get("end", item.get("end_s"))),
        })
    return _finalise(raw, source_format, payload.get("language", "en"))


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_json(payload: dict[str, Any]) -> Transcript:
    """Dispatch on the shape of a decoded JSON transcript."""
    if "results" in payload and isinstance(payload["results"], dict):
        return _parse_aws_transcribe(payload)

    # Native CallSense transcript round-trips exactly.
    if payload.get("source_format") and isinstance(payload.get("segments"), list):
        return _parse_segment_list(payload, "segments", str(payload["source_format"]))

    if isinstance(payload.get("segments"), list):
        is_whisper = "language" in payload or "duration" in payload
        fmt = "whisper" if is_whisper else "segments_json"
        return _parse_segment_list(payload, "segments", fmt)

    for key in ("turns", "utterances", "messages"):
        if isinstance(payload.get(key), list):
            return _parse_segment_list(payload, key, f"{key}_json")

    if isinstance(payload.get("transcript"), str):
        return parse_text(payload["transcript"])

    if isinstance(payload.get("text"), str):
        return parse_text(payload["text"])

    raise UnsupportedFormatError(
        "Unrecognised JSON transcript shape",
        top_level_keys=sorted(payload.keys())[:12],
    )


# --------------------------------------------------------------------------
# Subtitles
# --------------------------------------------------------------------------


def _subtitle_cues(
    content: str, is_vtt: bool
) -> list[tuple[re.Match[str], list[str]]]:
    """Each cue's timing with its lines of text, in order.

    Only headers, comments, cue numbers and cue identifiers are left out. Text
    separated from its cue by a blank line still belongs to that cue.
    """
    # Padded so that the lines around the first and last line can be inspected.
    lines = ["", *(line.strip() for line in content.splitlines()), "", ""]
    timings = [_VTT_CUE_RE.search(line) for line in lines]
    cues: list[tuple[re.Match[str], list[str]]] = []
    leading: list[str] = []
    is_comment = False
    for i in range(1, len(lines) - 2):
        line, timing = lines[i], timings[i]
        starts_block = not lines[i - 1]
        if starts_block:
            is_comment = is_vtt and _VTT_COMMENT_RE.match(line) is not None
        if timing:
            is_comment = False
            # Whisper's console output puts the text after a bracketed timing.
            # Anything else after a timing is cue settings.
            rest = line[timing.end():]
            text = rest[1:] if rest.startswith("]") else ""
            cues.append((timing, [*leading, text]))
            leading = []
            continue

        names_next_cue = timings[i + 1] and (starts_block or line.isdigit())
        # Double-spaced files put a blank line between the number and the timing.
        numbers_next_cue = (
            line == str(len(cues) + 1) and not lines[i + 1] and timings[i + 2]
        )
        if not line or is_comment or names_next_cue or numbers_next_cue:
            continue
        if cues:
            cues[-1][1].append(line)
        elif not is_vtt:
            leading.append(line)
    return cues


def parse_subtitles(content: str) -> Transcript:
    """WebVTT / SRT. Cue numbers and styling blocks are discarded."""
    is_vtt = "WEBVTT" in content[:64].upper()
    raw: list[dict[str, Any]] = []
    for timing, lines in _subtitle_cues(content, is_vtt):
        text = " ".join(lines).strip()
        if not text:
            continue

        speaker = "unknown"
        voice = _VTT_VOICE_RE.search(text)
        if voice:
            speaker = voice.group(1).strip()
            text = _VTT_VOICE_RE.sub("", text)
        text = _VTT_TAG_RE.sub("", text)

        # A leading "Name:" inside the cue is a common diarisation convention.
        inline = _SPEAKER_LINE_RE.match(text)
        if speaker == "unknown" and inline and len(inline.group("speaker")) <= 25:
            speaker = inline.group("speaker").strip()
            text = inline.group("text")

        raw.append({
            "speaker": speaker,
            "text": text,
            "start_s": _timestamp_to_seconds(timing.group("start")),
            "end_s": _timestamp_to_seconds(timing.group("end")),
        })

    if not raw:
        raise UnsupportedFormatError("No subtitle cues found")
    return _finalise(raw, "vtt" if is_vtt else "srt")


# --------------------------------------------------------------------------
# Plain text
# --------------------------------------------------------------------------


def _reads_as_name(label: str) -> bool:
    """False for the start of a sentence, such as "and the thing is: price"."""
    words = label.split()
    return (
        len(words) == 1
        or not (words[0][0].islower() or words[-1][0].islower())
        or STOPWORDS.isdisjoint(words)
    )


def _find_turns(pattern: re.Pattern[str], lines: list[str]) -> dict[int, re.Match[str]]:
    """Lines that open a speaker's turn, by line number.

    A label that recurs is a speaker. One that appears once must also look like
    a name and carry something, or it is a line of speech that has a colon.
    """
    matches = {i: m for i, line in enumerate(lines) if (m := pattern.match(line))}
    seen = Counter(m["speaker"].lower() for m in matches.values())
    return {
        i: m
        for i, m in matches.items()
        if seen[m["speaker"].lower()] > 1
        or ((m["text"] or m["ts"]) and _reads_as_name(m["speaker"]))
    }


def parse_text(content: str) -> Transcript:
    """Diarised or undiarised plain text.

    A document counts as diarised when at least two distinct speakers appear and
    either a third of its non-empty lines open a turn or two speakers recur. The
    threshold avoids misreading prose containing a stray colon as a transcript.

    A line that opens no turn continues the one above it, as in a file wrapped
    at a fixed width. Text above the first label joins the first turn: nothing
    in the file is left out.
    """
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        raise EmptyTranscriptError("Transcript is empty")

    turns = max(
        _find_turns(_SPEAKER_LINE_RE, lines),
        _find_turns(_SPEAKER_HEADER_RE, lines),
        key=len,
    )
    speakers = Counter(m["speaker"].lower() for m in turns.values())
    recurring = sum(count > 1 for count in speakers.values())
    if len(speakers) >= 2 and (
        len(turns) >= max(2, len(lines) // 3) or recurring >= 2
    ):
        raw: list[dict[str, Any]] = []
        spoken = lines[: min(turns)]
        for i in range(min(turns), len(lines)):
            turn = turns.get(i)
            if turn is None:
                spoken.append(lines[i])
                continue
            if raw:
                spoken = []
            spoken.append(turn["text"])
            raw.append({
                "speaker": turn["speaker"],
                "text": spoken,
                "start_s": _timestamp_to_seconds(turn["ts"]) if turn["ts"] else None,
            })
        for item in raw:
            item["text"] = " ".join(item["text"])
        return _finalise(raw, "diarized_text")

    # Undiarised: split into sentences so the timeline still has resolution.
    sentences = split_sentences(content)
    raw = [{"speaker": "unknown", "text": s} for s in sentences]
    return _finalise(raw or [{"speaker": "unknown", "text": content}], "plain_text")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _decode(content: bytes) -> str:
    """Bytes to text, honouring a byte-order mark. Never fails on a stray byte."""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return content.decode("utf-16", errors="replace")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        # No valid multi-byte sequence at all means a Windows "ANSI" file, whose
        # apostrophes and accents would otherwise be lost. Any other file is
        # UTF-8 with damage: replacement characters are recoverable, a rejected
        # transcript is not.
        legacy = content.decode("utf-8", errors="ignore").isascii()
        return content.decode("cp1252" if legacy else "utf-8", errors="replace")


def parse_transcript(content: str | bytes, filename: str | None = None) -> Transcript:
    """Parse any supported transcript. Format is detected from content.

    Args:
        content: Raw transcript bytes or text.
        filename: Optional, used only to improve error messages.

    Raises:
        EmptyTranscriptError: Nothing usable after cleaning.
        UnsupportedFormatError: Content matched no known dialect.
    """
    text = _decode(content) if isinstance(content, bytes) else content
    text = text.removeprefix("\ufeff")

    if not text.strip():
        raise EmptyTranscriptError("Transcript is empty", filename=filename)

    stripped = text.lstrip()

    if stripped.startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            # A leading '{' means JSON was clearly intended, so report the
            # parse error. A leading '[' does not: transcripts routinely open
            # with an annotation like "[inaudible]" or "[00:01] Rep: ...", and
            # rejecting those as malformed JSON would be wrong.
            if stripped.startswith("{"):
                raise UnsupportedFormatError(
                    f"Content looks like JSON but failed to parse: {exc.msg}",
                    filename=filename, line=exc.lineno,
                ) from exc
            payload = None

        if payload is not None:
            if isinstance(payload, list):
                payload = {"segments": payload}
            if not isinstance(payload, dict):
                raise UnsupportedFormatError(
                    "JSON transcript must be an object or array", filename=filename
                )
            return parse_json(payload)

    if stripped.upper().startswith("WEBVTT") or _VTT_CUE_RE.search(text[:4000]):
        return parse_subtitles(text)

    return parse_text(text)
