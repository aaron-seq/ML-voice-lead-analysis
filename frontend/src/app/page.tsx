'use client';

import { useEffect, useRef, useState } from 'react';

import { CallDetailView } from '@/components/CallDetail';
import { CallList } from '@/components/CallList';
import { PipelineOverview } from '@/components/PipelineOverview';
import { UploadPanel } from '@/components/UploadPanel';
import { EmptyState } from '@/components/ui/EmptyState';
import { classNames } from '@/lib/format';

type View = 'calls' | 'overview' | 'upload';

export default function HomePage() {
  const [view, setView] = useState<View>('calls');
  // An object, so that choosing the open call again is a change as well.
  const [selected, setSelected] = useState<{ id: string } | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);
  const listRef = useRef<HTMLElement>(null);
  const detailRef = useRef<HTMLElement>(null);
  const hadSelection = useRef(false);

  /** Make the call list refetch: a call was added, changed or deleted. */
  const refreshList = () => setRefreshToken((n) => n + 1);

  useEffect(() => {
    if (selected) {
      // Same breakpoint as `.split` in globals.css. Below it the call opens
      // under the whole list, where choosing one seemed to do nothing.
      if (window.matchMedia('(max-width: 900px)').matches) {
        detailRef.current?.focus();
        detailRef.current?.scrollIntoView();
      }
    } else if (hadSelection.current && document.activeElement === document.body) {
      // The Delete button had the focus and went with the call.
      listRef.current?.focus();
    }
    hadSelection.current = selected !== null;
  }, [selected]);

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <div>
            <h1>CallSense</h1>
            <p>Call intelligence for sales teams</p>
          </div>
        </div>
        <nav aria-label="Main">
          {(
            [
              ['calls', 'Calls'],
              ['overview', 'Pipeline'],
              ['upload', 'Add call'],
            ] as [View, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={classNames('nav-item', view === id && 'nav-active')}
              aria-current={view === id ? 'page' : undefined}
              onClick={() => setView(id)}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      {/* tabIndex -1: areas that take the focus when the control in them is gone. */}
      <main className="app-main" tabIndex={-1}>
        {view === 'calls' && (
          <div className="split">
            <aside
              ref={listRef}
              className="split-list"
              aria-label="Call list"
              tabIndex={-1}
            >
              <CallList
                selectedId={selected?.id ?? null}
                onSelect={(id) => setSelected({ id })}
                refreshToken={refreshToken}
              />
            </aside>
            <section
              ref={detailRef}
              className="split-detail"
              aria-label="Call detail"
              tabIndex={-1}
            >
              {selected ? (
                <CallDetailView
                  key={selected.id}
                  callId={selected.id}
                  onChanged={refreshList}
                  onDeleted={() => {
                    // Another call may have been opened in the meantime.
                    setSelected((now) => (now?.id === selected.id ? null : now));
                    refreshList();
                  }}
                />
              ) : (
                <EmptyState title="Select a call">
                  <p className="muted">
                    Pick a call to see its score breakdown, objections and
                    recommended next actions.
                  </p>
                </EmptyState>
              )}
            </section>
          </div>
        )}

        {view === 'overview' && <PipelineOverview />}
        {view === 'upload' && (
          <UploadPanel
            onUploaded={(id) => {
              setSelected({ id });
              setView('calls');
            }}
            onFinished={refreshList}
          />
        )}
      </main>
    </div>
  );
}
