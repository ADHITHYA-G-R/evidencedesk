"use client";

import { TriangleAlert } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { api } from "@/lib/api";
import {
  CATEGORY_LABELS,
  errorMessage,
  formatDateTime,
  NON_RISK_STATUSES,
  RELATIONSHIP_LABELS,
  REVIEW_LABELS,
} from "@/lib/format";
import type { Finding, ReviewStatus } from "@/lib/types";

import { SnapshotCard } from "./evidence";
import { Button, cx, FindingStatusTag, Notice, SeverityTag, Tag } from "./ui";

const RELATIONSHIP_VALUE_LABELS: Record<string, string> = { yes: "Yes", no: "No", unclear: "Unclear", not_applicable: "n/a" };

/** How the status was reached: the model's relationship assessment and any deterministic reclassification. */
function Classification({ finding }: { finding: Finding }) {
  const assessment = finding.assessment ?? {};
  const relationship = assessment.relationship;
  const notes = assessment.classification_notes ?? [];
  if (!relationship && notes.length === 0) return null;
  return (
    <details className="mt-3 rounded-md border border-line bg-paper px-3 py-2 text-xs text-ink-soft">
      <summary className="cursor-pointer select-none font-medium text-muted">How this was classified</summary>
      {notes.length ? (
        <ul className="mt-2 list-disc space-y-0.5 pl-4">
          {notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      ) : null}
      {relationship ? (
        <>
          <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-4 gap-y-0.5">
            {Object.entries(RELATIONSHIP_LABELS).map(([key, label]) => (
              <div key={key} className="contents">
                <dt>{label}</dt>
                <dd className="text-right font-medium">
                  {RELATIONSHIP_VALUE_LABELS[(relationship as Record<string, string>)[key] ?? ""] ?? "—"}
                </dd>
              </div>
            ))}
          </dl>
          {relationship.rationale ? <p className="mt-2 whitespace-pre-line">{relationship.rationale}</p> : null}
          <p className="mt-2 text-[0.7rem] text-faint">
            The relationship assessment is model output; the status rules applied to it are deterministic.
          </p>
        </>
      ) : null}
    </details>
  );
}

export function FindingCard({
  finding,
  selected,
  onSelect,
  onUpdated,
  showInvestigation = false,
  showEvidence = false,
}: {
  finding: Finding;
  selected?: boolean;
  onSelect?: () => void;
  onUpdated?: (finding: Finding) => void;
  showInvestigation?: boolean;
  showEvidence?: boolean;
}) {
  const [note, setNote] = useState(finding.review_note ?? "");
  const [saving, setSaving] = useState<ReviewStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function review(status: ReviewStatus) {
    if (saving) return;
    setSaving(status);
    setError(null);
    try {
      onUpdated?.(await api.reviewFinding(finding.investigation_id, finding.id, status, note.trim() || undefined));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(null);
    }
  }

  return (
    <article
      id={`finding-${finding.id}`}
      className={cx(
        "print-break-avoid rounded-lg border bg-surface px-5 py-4",
        selected ? "border-accent ring-1 ring-accent/30" : "border-line",
      )}
    >
      <div className="flex flex-wrap items-center gap-2">
        <SeverityTag severity={finding.severity} />
        <FindingStatusTag status={finding.finding_status} />
        <span className="text-xs text-muted">{CATEGORY_LABELS[finding.category] ?? finding.category}</span>
        {finding.review_status !== "open" ? <Tag tone="ok">{REVIEW_LABELS[finding.review_status]}</Tag> : null}
      </div>
      <h3 className="mt-2 text-[0.95rem] font-semibold leading-snug">
        {onSelect ? (
          <button type="button" onClick={onSelect} className="text-left hover:underline">
            {finding.title}
          </button>
        ) : (
          finding.title
        )}
      </h3>
      {showInvestigation && finding.investigation_title ? (
        <Link href={`/investigations/${finding.investigation_id}?finding=${finding.id}`} className="text-xs text-accent hover:underline">
          {finding.investigation_title}
        </Link>
      ) : null}
      <p className="mt-2 text-sm leading-relaxed text-ink-soft">{finding.explanation}</p>

      {!finding.verification_passed || finding.warnings.length ? (
        <div className="mt-3 flex gap-2 rounded-md bg-medium-soft px-3 py-2 text-xs text-medium">
          <TriangleAlert aria-hidden className="mt-0.5 size-3.5 shrink-0" />
          <div>
            {!finding.verification_passed ? <p className="font-medium">Partially verified — review the cited passages before relying on it.</p> : null}
            {finding.warnings.map((w) => (
              <p key={w}>{w}</p>
            ))}
          </div>
        </div>
      ) : null}

      <dl className="mt-3 grid gap-2 text-sm">
        {finding.uncertainty ? (
          <div>
            <dt className="text-xs font-medium uppercase tracking-[0.05em] text-muted">Uncertainty</dt>
            <dd className="mt-0.5 whitespace-pre-line text-ink-soft">{finding.uncertainty}</dd>
          </div>
        ) : null}
        {finding.recommended_action ? (
          <div>
            <dt className="text-xs font-medium uppercase tracking-[0.05em] text-muted">Recommended action</dt>
            <dd className="mt-0.5 whitespace-pre-line text-ink-soft">{finding.recommended_action}</dd>
          </div>
        ) : null}
      </dl>

      <Classification finding={finding} />

      {showEvidence ? (
        <div className="mt-3 space-y-2">
          {[...finding.supporting_evidence, ...finding.contradicting_evidence, ...(finding.qualifying_evidence ?? [])].map((s) => (
            <SnapshotCard key={s.id} snapshot={s} calm={NON_RISK_STATUSES.has(finding.finding_status)} />
          ))}
        </div>
      ) : (
        <p className="mt-3 text-xs text-muted">
          {finding.supporting_evidence.length} supporting · {finding.contradicting_evidence.length} contradicting ·{" "}
          {finding.qualifying_evidence?.length ?? 0} qualifying passage(s)
        </p>
      )}

      {onUpdated ? (
        <div className="no-print mt-4 border-t border-line pt-3">
          {error ? <div className="mb-2"><Notice tone="error">{error}</Notice></div> : null}
          <label className="block text-xs text-muted">
            Review note
            <input
              value={note}
              maxLength={4000}
              onChange={(e) => setNote(e.target.value)}
              className="mt-1 h-8 w-full rounded-md border border-line-strong px-2 text-sm text-ink"
            />
          </label>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            {finding.review_status !== "acknowledged" ? (
              <Button className="h-8 text-xs" busy={saving === "acknowledged"} disabled={saving !== null} onClick={() => void review("acknowledged")}>
                Acknowledge
              </Button>
            ) : null}
            {finding.review_status !== "dismissed" ? (
              <Button className="h-8 text-xs" variant="ghost" busy={saving === "dismissed"} disabled={saving !== null} onClick={() => void review("dismissed")}>
                Dismiss
              </Button>
            ) : null}
            {finding.review_status !== "open" ? (
              <Button className="h-8 text-xs" variant="ghost" busy={saving === "open"} disabled={saving !== null} onClick={() => void review("open")}>
                Reopen
              </Button>
            ) : null}
            <span className="ml-auto text-[0.7rem] text-faint">Updated {formatDateTime(finding.updated_at)}</span>
          </div>
        </div>
      ) : null}
    </article>
  );
}
