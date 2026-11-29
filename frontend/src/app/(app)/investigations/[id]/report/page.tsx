"use client";

import { ArrowLeft, Download, Printer } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";

import { SnapshotCard } from "@/components/evidence";
import { FindingCard } from "@/components/finding-card";
import { Button, Notice, Spinner, Tag } from "@/components/ui";
import { VerificationSummaryLine, VerificationTag } from "@/components/verification";
import { api } from "@/lib/api";
import {
  ANSWER_STATUS_LABELS,
  AVAILABILITY_LABELS,
  errorMessage,
  FINDING_STATUS_LABELS,
  formatDateTime,
  NON_RISK_STATUSES,
  SEVERITY_LABELS,
  SEVERITY_ORDER,
  STATUS_LABELS,
} from "@/lib/format";
import type { Availability, DocumentStatus, FindingStatus } from "@/lib/types";
import { useResource } from "@/lib/use-resource";

export default function ReportPage() {
  const { id } = useParams<{ id: string }>();
  const report = useResource((signal) => api.report(id, signal), [id]);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function download() {
    setDownloading(true);
    setError(null);
    try {
      const { blob, filename } = await api.reportMarkdown(id);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = filename;
      anchor.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setDownloading(false);
    }
  }

  if (report.loading && !report.data) return <div className="px-8 py-8"><Spinner label="Building report…" /></div>;
  if (report.error || !report.data) {
    return (
      <div className="mx-auto max-w-4xl space-y-4 px-8 py-8">
        <Notice tone="error" title="Report unavailable">{report.error ?? "Not found."}</Notice>
      </div>
    );
  }

  const data = report.data;
  const { investigation: inv } = data;
  const questions = inv.entries.filter((e) => e.kind === "question");
  const analyses = inv.entries.filter((e) => e.kind === "analysis");
  const findings = [...inv.findings].sort((a, b) => SEVERITY_ORDER.indexOf(a.severity) - SEVERITY_ORDER.indexOf(b.severity));

  return (
    <div className="mx-auto max-w-4xl px-8 py-8">
      <div className="no-print mb-6 flex flex-wrap items-center justify-between gap-3">
        <Link href={`/investigations/${id}`} className="inline-flex items-center gap-1 text-sm text-muted hover:text-ink">
          <ArrowLeft className="size-4" /> Back to investigation
        </Link>
        <div className="flex gap-2">
          <Button icon={<Printer className="size-4" />} onClick={() => window.print()}>
            Print
          </Button>
          <Button variant="primary" icon={<Download className="size-4" />} busy={downloading} onClick={() => void download()}>
            Download Markdown
          </Button>
        </div>
      </div>
      {error ? <div className="no-print mb-4"><Notice tone="error">{error}</Notice></div> : null}

      <article className="print-plain space-y-8 rounded-lg border border-line bg-surface px-10 py-10">
        <header className="border-b border-line pb-6">
          <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted">EvidenceDesk investigation report</p>
          <h1 className="mt-2 text-2xl font-semibold tracking-[-0.02em]">{inv.title}</h1>
          {inv.description ? <p className="mt-2 text-sm text-ink-soft">{inv.description}</p> : null}
          <p className="mt-3 text-xs text-muted">
            Generated {formatDateTime(data.generated_at)} by {data.generated_by}
          </p>
        </header>

        <section>
          <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Important limitations</h2>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-ink-soft">
            {data.disclaimers.map((d) => (
              <li key={d}>{d}</li>
            ))}
          </ul>
        </section>

        <section className="grid gap-6 sm:grid-cols-2">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Findings by severity</h2>
            <table className="mt-2 w-full text-sm">
              <tbody className="divide-y divide-line">
                {SEVERITY_ORDER.map((s) => (
                  <tr key={s}>
                    <td className="py-1.5">{SEVERITY_LABELS[s]}</td>
                    <td className="tabular py-1.5 text-right">{data.finding_counts_by_severity[s] ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Findings by classification</h2>
            <table className="mt-2 w-full text-sm">
              <tbody className="divide-y divide-line">
                {(Object.keys(FINDING_STATUS_LABELS) as FindingStatus[]).map((s) => (
                  <tr key={s}>
                    <td className="py-1.5">
                      {FINDING_STATUS_LABELS[s]}
                      {NON_RISK_STATUSES.has(s) ? <span className="text-muted"> (not a risk)</span> : null}
                    </td>
                    <td className="tabular py-1.5 text-right">{data.finding_counts_by_status[s] ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section>
          <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Documents in scope</h2>
          {inv.scope_documents.length === 0 ? (
            <p className="mt-2 text-sm text-muted">All processed documents accessible to the investigator at the time of each question.</p>
          ) : (
            <ul className="mt-2 space-y-1 text-sm">
              {inv.scope_documents.map((d) => (
                <li key={d.document_id}>
                  {d.filename ?? "Unavailable document"}
                  {d.availability !== "processed" ? (
                    <span className="ml-2 text-xs text-medium">
                      ({AVAILABILITY_LABELS[d.availability as Availability] ?? STATUS_LABELS[d.availability as DocumentStatus] ?? d.availability})
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Findings</h2>
          {findings.length === 0 ? (
            <p className="text-sm text-muted">No verified findings were recorded. This does not establish that no issues exist.</p>
          ) : (
            findings.map((f) => <FindingCard key={f.id} finding={f} showEvidence />)
          )}
        </section>

        {analyses.length ? (
          <section className="space-y-3">
            <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Analysis coverage</h2>
            {analyses.map((a) => (
              <div key={a.id} className="print-break-avoid rounded-md border border-line px-4 py-3 text-sm">
                <p className="font-medium">
                  {formatDateTime(a.created_at)}
                  {a.question ? ` · Focus: ${a.question}` : ""}
                </p>
                <p className="mt-1 text-ink-soft">
                  {a.coverage.passages_analyzed ?? 0} passages from {a.coverage.documents_with_analyzed_passages ?? 0} of{" "}
                  {a.coverage.documents_in_scope ?? 0} document(s); {a.finding_ids.length} verified finding(s).
                </p>
                {a.coverage.statement ? <p className="mt-1 text-xs text-muted">{a.coverage.statement}</p> : null}
              </div>
            ))}
          </section>
        ) : null}

        <section className="space-y-6">
          <h2 className="text-sm font-semibold uppercase tracking-[0.06em] text-ink-soft">Questions and grounded answers</h2>
          {questions.length === 0 ? <p className="text-sm text-muted">No questions were asked.</p> : null}
          {questions.map((q, index) => (
            <div key={q.id} className="print-break-avoid space-y-2">
              <p className="text-sm font-semibold">
                Q{index + 1}. {q.question}
              </p>
              <div className="flex flex-wrap gap-2">
                {q.answer_status ? <Tag>{ANSWER_STATUS_LABELS[q.answer_status] ?? q.answer_status}</Tag> : null}
                <VerificationTag entry={q} />
              </div>
              <p className="whitespace-pre-line text-sm leading-relaxed">{q.answer}</p>
              <VerificationSummaryLine entry={q} />
              {q.uncertainty.length ? (
                <div className="text-xs text-ink-soft">
                  <p className="font-medium uppercase tracking-[0.05em] text-muted">Uncertainty and gaps</p>
                  {q.uncertainty.map((u) => (
                    <p key={u}>{u}</p>
                  ))}
                </div>
              ) : null}
              <div className="space-y-2">
                {q.citations.map((c) => (
                  <SnapshotCard key={c.id} snapshot={c} />
                ))}
              </div>
            </div>
          ))}
        </section>
      </article>
    </div>
  );
}
