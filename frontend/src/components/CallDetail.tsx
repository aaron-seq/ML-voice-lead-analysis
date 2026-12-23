'use client';

/**
 * Full call view.
 *
 * Information hierarchy, top to bottom: what to do next, why the score is what
 * it is, what was said. A rep opening this before a follow-up call should get
 * their answer in the first screenful.
 */

import { useEffect, useRef, useState } from 'react';

import { ApiError, api } from '@/lib/api';
import {
  OUTCOME_LABEL,
  PRIORITY_LABEL,
  classNames,
  formatDuration,
  formatPercent,
  formatTimestamp,
  sentimentLabel,
  titleise,
} from '@/lib/format';
import type { CallDetail as CallDetailType, Evidence } from '@/lib/types';

import { ConversationDynamics } from './ConversationDynamics';
import { ScoreBreakdown } from './ScoreBreakdown';
import { SentimentTimeline } from './SentimentTimeline';
import { BandBadge } from './ui/BandBadge';
import { ErrorNotice } from './ui/ErrorNotice';
import { Spinner } from './ui/Spinner';

/**
 * Map each score component to the signals that fed it, mirroring
 * `_COMPONENT_SIGNALS` in backend/app/analysis/scoring.py, so the UI can show
 * the transcript quotes behind a component's points.
 */
const COMPONENT_SIGNALS: Record<string, string[]> = {
  need: ['need', 'technical_fit'],
  next_step: ['next_step'],
  budget: ['budget'],
  authority: ['authority'],
  timeline: ['timeline', 'urgency'],
};

function buildEvidenceMap(call: CallDetailType): Record<string, Evidence[]> {
  const map: Record<string, Evidence[]> = {};
  if (!call.analysis) return map;
  for (const [component, types] of Object.entries(COMPONENT_SIGNALS)) {
    const evidence = call.analysis.signals
      .filter((s) => types.includes(s.type))
      .flatMap((s) => s.evidence)
      .slice(0, 3);
    if (evidence.length) map[component] = evidence;
  }
  return map;
}

export function CallDetailView({
  callId,
  onChanged,
  onDeleted,
}: {
  callId: string;
  /** Called after a re-analysis, whose new band or status the list must show. */
  onChanged?: () => void;
  onDeleted?: () => void;
}) {
  const [call, setCall] = useState<CallDetailType | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [showTranscript, setShowTranscript] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    api
      .getCall(callId, true)
      .then((data) => {
        // Guard against a stale response overwriting a newer selection.
        if (!cancelled) setCall(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err as ApiError);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [callId, attempt]);

  // Focus is on something around the heading, not on a control, when a button was
  // disabled or removed while it had focus, or when the page moved it here.
  useEffect(() => {
    if (!busy && document.activeElement?.contains(headingRef.current)) {
      headingRef.current?.focus({ preventScroll: true });
    }
  }, [busy, loading]);

  async function handleReanalyse() {
    setBusy(true);
    try {
      await api.reanalyse(callId).finally(onChanged);
      setCall(await api.getCall(callId, true));
      setError(null);
    } catch (err) {
      setError(err as ApiError);
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete() {
    if (!window.confirm('Delete this call and its transcript permanently?')) {
      return;
    }
    setBusy(true);
    try {
      await api.deleteCall(callId);
      onDeleted?.();
    } catch (err) {
      setError(err as ApiError);
      setBusy(false);
    }
  }

  if (loading) return <Spinner label="Loading call…" />;
  if (error && !call) {
    return <ErrorNotice error={error} onRetry={() => setAttempt((n) => n + 1)} />;
  }
  if (!call) return null;

  const { analysis } = call;
  const failed = call.status === 'failed';
  const heading = (
    <h1 ref={headingRef} tabIndex={-1}>
      {call.title}
    </h1>
  );
  const actions = (
    <div className="detail-actions">
      <button type="button" onClick={handleReanalyse} disabled={busy}>
        {busy ? 'Working…' : failed || !analysis ? 'Retry analysis' : 'Re-analyse'}
      </button>
      <button
        type="button"
        className="danger"
        onClick={handleDelete}
        disabled={busy}
      >
        Delete
      </button>
    </div>
  );

  if (failed || !analysis) {
    return (
      <div className="detail">
        {heading}
        {/* A retry that fails for the stored reason has nothing to add to it. */}
        {error && error.message !== call.error && <ErrorNotice error={error} />}
        {failed ? (
          <div className="notice notice-critical" role="alert">
            <strong>Analysis failed.</strong> {call.error ?? 'Unknown error.'}
            <p>
              A retry runs the same stored transcript again. If the transcript
              itself is wrong, upload a corrected file and delete this call.
            </p>
            {actions}
          </div>
        ) : (
          <div className="notice notice-warning">
            <strong>Not analysed yet.</strong>
            <p>
              If this does not change, the server stopped during the analysis.
              Retry it, or delete the call.
            </p>
            {actions}
          </div>
        )}
      </div>
    );
  }

  const unaddressed = analysis.objections.filter((o) => !o.addressed);

  // Seconds when the transcript is timed, words otherwise, and nothing when the
  // call could not be split into two sides. Two zeros mean the same thing in
  // analyses stored before `roles_uncertain` existed.
  const { dynamics, talk_metrics: talk } = analysis;
  const timeRatio = dynamics.rep_talk_time_ratio;
  const splitKnown =
    !talk.roles_uncertain && talk.rep_talk_ratio + talk.prospect_talk_ratio > 0;
  const talkBasis =
    timeRatio !== null ? 'of airtime' : splitKnown ? 'of words' : 'sides not known';

  return (
    <article className="detail">
      {error && <ErrorNotice error={error} />}

      <header className="detail-header">
        <div>
          {heading}
          <p className="detail-meta">
            <BandBadge band={analysis.lead_score.band} score={analysis.lead_score.score} />
            <span>{OUTCOME_LABEL[analysis.outcome.label]}</span>
            <span>{formatDuration(analysis.metadata.duration_s)}</span>
            <span>{analysis.metadata.word_count} words</span>
            {call.owner && <span>Owner: {call.owner}</span>}
          </p>
        </div>
        {actions}
      </header>

      {analysis.metadata.warnings.length > 0 && (
        <div className="notice notice-warning" role="status">
          <strong>Caveats</strong>
          <ul>
            {analysis.metadata.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <p className="headline">{analysis.summary.headline}</p>

      {/* Actions come first: this is what the user is here to find out. */}
      <section className="panel" aria-labelledby="actions-heading">
        <header className="panel-header">
          <h2 id="actions-heading">Do next</h2>
        </header>
        <ol className="action-list">
          {analysis.next_actions.map((action) => (
            <li key={action.action} className={`action prio-${action.priority}`}>
              <div className="action-head">
                <span className={`prio-tag prio-${action.priority}`}>
                  {PRIORITY_LABEL[action.priority]}
                </span>
                <span className="action-title">{action.action}</span>
                <span className="action-due">
                  within {action.due_within_hours}h
                </span>
              </div>
              <p className="action-why">{action.rationale}</p>
            </li>
          ))}
        </ol>
      </section>

      {unaddressed.length > 0 && (
        <section className="panel" aria-labelledby="objections-heading">
          <header className="panel-header">
            <h2 id="objections-heading">Unaddressed objections</h2>
            <p className="panel-sub">
              Raised by the prospect with no substantive response on the call.
            </p>
          </header>
          {unaddressed.map((objection) => (
            <div key={objection.category} className="objection">
              <div className="objection-head">
                <span className="status-icon status-critical" aria-hidden="true">
                  !
                </span>
                <strong>{titleise(objection.category)}</strong>
                <span className="muted">
                  severity {formatPercent(objection.severity)}
                </span>
              </div>
              {objection.evidence[0] && (
                <blockquote className="quote">
                  &ldquo;{objection.evidence[0].quote}&rdquo;
                </blockquote>
              )}
              <p className="playbook">{objection.suggested_response}</p>
            </div>
          ))}
        </section>
      )}

      <ScoreBreakdown
        leadScore={analysis.lead_score}
        evidenceByComponent={buildEvidenceMap(call)}
      />

      <section className="panel" aria-labelledby="conversation-heading">
        <header className="panel-header">
          <h2 id="conversation-heading">Conversation</h2>
        </header>
        <dl className="stat-grid">
          <div>
            <dt>
              {analysis.sentiment.prospect === null ? 'Sentiment, all speakers' : 'Prospect sentiment'}
            </dt>
            <dd>
              {sentimentLabel(analysis.sentiment.prospect ?? analysis.sentiment.overall)}
              <span className="muted">
                {' '}
                ({(analysis.sentiment.prospect ?? analysis.sentiment.overall).toFixed(2)})
              </span>
            </dd>
          </div>
          <div>
            <dt>Trend</dt>
            <dd>
              {analysis.sentiment.trend > 0.1
                ? 'Warming'
                : analysis.sentiment.trend < -0.1
                  ? 'Cooling'
                  : 'Flat'}
            </dd>
          </div>
          <div>
            <dt>{timeRatio !== null ? 'Talk time (rep)' : 'Talk ratio (rep)'}</dt>
            <dd>
              {formatPercent(timeRatio ?? (splitKnown ? talk.rep_talk_ratio : null))}
              <span className="muted small"> {talkBasis}</span>
            </dd>
          </div>
          <div>
            <dt>Rep questions</dt>
            <dd>{splitKnown || talk.question_count_rep > 0 ? talk.question_count_rep : '—'}</dd>
          </div>
        </dl>

        <SentimentTimeline points={analysis.sentiment.timeline} />
      </section>

      <ConversationDynamics dynamics={dynamics} />

      {analysis.summary.key_quotes.length > 0 && (
        <section className="panel" aria-labelledby="quotes-heading">
          <header className="panel-header">
            <h2 id="quotes-heading">Key moments</h2>
          </header>
          {analysis.summary.key_quotes.map((quote, i) => (
            <blockquote key={i} className="quote">
              {quote.start_s != null && (
                <span className="quote-time">{formatTimestamp(quote.start_s)}</span>
              )}
              <span className={classNames('quote-role', `role-${quote.role}`)}>
                {titleise(quote.role)}
              </span>
              <span className="quote-text">&ldquo;{quote.quote}&rdquo;</span>
            </blockquote>
          ))}
        </section>
      )}

      {call.transcript && (
        <section className="panel">
          <header className="panel-header">
            <h2>
              <button
                type="button"
                className="link-button"
                aria-expanded={showTranscript}
                onClick={() => setShowTranscript((v) => !v)}
              >
                {showTranscript ? 'Hide' : 'Show'} full transcript (
                {call.transcript.segments.length} turns)
              </button>
            </h2>
          </header>
          {showTranscript && (
            /* Focusable because it scrolls, or a keyboard cannot reach the end. */
            <ol className="transcript" tabIndex={0} aria-label="Full transcript">
              {call.transcript.segments.map((segment) => (
                <li key={segment.index} className={`turn role-${segment.role}`}>
                  <span className="turn-speaker">{segment.speaker}</span>
                  <span className="turn-text">{segment.text}</span>
                </li>
              ))}
            </ol>
          )}
        </section>
      )}

      <footer className="detail-footer muted">
        Analysed with engine {analysis.metadata.engine_version} in{' '}
        {analysis.metadata.processing_ms.toFixed(0)}ms &middot; sentiment via{' '}
        {analysis.metadata.analyzers.sentiment}
      </footer>
    </article>
  );
}
