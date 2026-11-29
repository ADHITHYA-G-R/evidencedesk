"use client";

import Link from "next/link";

import { EmptyState, FindingStatusTag, Notice, PageHeader, Panel, SeverityTag, Spinner, Tag } from "@/components/ui";
import { api } from "@/lib/api";
import { formatDateTime, REVIEW_LABELS, SEVERITY_LABELS, SEVERITY_ORDER } from "@/lib/format";
import { useSystemStatus } from "@/lib/system-status";
import { useResource } from "@/lib/use-resource";

function Figure({ label, value, href }: { label: string; value: number; href?: string }) {
  const body = (
    <>
      <p className="tabular text-[1.75rem] font-semibold tracking-[-0.02em] text-ink">{value}</p>
      <p className="mt-0.5 text-[0.8125rem] text-muted">{label}</p>
    </>
  );
  return (
    <div className="px-5 py-4">
      {href ? (
        <Link href={href} className="block hover:opacity-80">
          {body}
        </Link>
      ) : (
        body
      )}
    </div>
  );
}

export default function OverviewPage() {
  const overview = useResource((signal) => api.overview(signal));
  const status = useSystemStatus();
  const data = overview.data;

  // Severity calibration gives "info" to exactly the non-risk classifications, so it is never a risk count.
  const openRisks = data
    ? Object.entries(data.open_findings_by_severity).reduce((sum, [severity, n]) => (severity === "info" ? sum : sum + n), 0)
    : 0;
  const attention = data
    ? (data.documents_by_status.failed ?? 0) +
      (data.documents_by_status.uploaded ?? 0) +
      data.documents_requiring_reprocessing
    : 0;

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-8 py-8">
      <PageHeader title="Overview" description="Current state of the documents and investigations you can access." />

      {status.data && !status.data.llm.configured ? (
        <Notice tone="warning" title="No language model is configured">
          Grounded answers and document analysis are unavailable until an administrator configures a provider. Document
          upload, processing, evidence viewing and lexical search continue to work.
        </Notice>
      ) : null}

      {overview.loading && !data ? <Spinner label="Loading overview…" /> : null}
      {overview.error ? <Notice tone="error" title="Overview could not be loaded">{overview.error}</Notice> : null}

      {data ? (
        <>
          <section
            aria-label="Totals"
            className="grid grid-cols-2 divide-line rounded-lg border border-line bg-surface sm:grid-cols-5 sm:divide-x"
          >
            <Figure label="Documents" value={data.documents_total} href="/documents" />
            <Figure label="Processed" value={data.documents_by_status.processed ?? 0} href="/documents" />
            <Figure label="Need attention" value={attention} href="/documents" />
            <Figure label="Investigations" value={data.investigations_total} href="/investigations" />
            <Figure label="Open risk findings" value={openRisks} href="/findings" />
          </section>

          <div className="grid gap-6 lg:grid-cols-2">
            <Panel title="Recent investigations" bodyClassName="p-0">
              {data.recent_investigations.length === 0 ? (
                <div className="p-5">
                  <EmptyState title="No investigations yet">
                    Create an investigation to ask grounded questions and analyse documents.
                  </EmptyState>
                </div>
              ) : (
                <ul className="divide-y divide-line">
                  {data.recent_investigations.map((inv) => (
                    <li key={inv.id}>
                      <Link href={`/investigations/${inv.id}`} className="flex items-center justify-between gap-4 px-5 py-3 hover:bg-paper">
                        <div className="min-w-0">
                          <p className="truncate text-sm font-medium">{inv.title}</p>
                          <p className="text-xs text-muted">Updated {formatDateTime(inv.updated_at)}</p>
                        </div>
                        <span className="tabular shrink-0 text-xs text-muted">
                          {inv.open_finding_count} open / {inv.finding_count} findings
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Panel>

            <Panel title="Recent findings" bodyClassName="p-0">
              {data.recent_findings.length === 0 ? (
                <div className="p-5">
                  <EmptyState title="No findings recorded">
                    Findings appear only after an analysis run produces verifiable results.
                  </EmptyState>
                </div>
              ) : (
                <ul className="divide-y divide-line">
                  {data.recent_findings.map((finding) => (
                    <li key={finding.id}>
                      <Link
                        href={`/investigations/${finding.investigation_id}?finding=${finding.id}`}
                        className="block px-5 py-3 hover:bg-paper"
                      >
                        <div className="flex items-center gap-2">
                          <SeverityTag severity={finding.severity} />
                          <FindingStatusTag status={finding.finding_status} />
                          {finding.review_status !== "open" ? <Tag tone="ok">{REVIEW_LABELS[finding.review_status]}</Tag> : null}
                        </div>
                        <p className="mt-1.5 truncate text-sm font-medium">{finding.title}</p>
                        <p className="truncate text-xs text-muted">{finding.investigation_title}</p>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Panel>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <Panel title="Open findings by severity">
              <table className="w-full text-sm">
                <tbody className="divide-y divide-line">
                  {SEVERITY_ORDER.map((severity) => (
                    <tr key={severity}>
                      <td className="py-2">
                        {SEVERITY_LABELS[severity]}
                        {severity === "info" ? <span className="text-muted"> (exceptions, resolved and informational; not risks)</span> : null}
                      </td>
                      <td className="tabular py-2 text-right">{data.open_findings_by_severity[severity] ?? 0}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
            <Panel title="Documents by format">
              {Object.keys(data.documents_by_format).length === 0 ? (
                <p className="text-sm text-muted">No documents uploaded.</p>
              ) : (
                <table className="w-full text-sm">
                  <tbody className="divide-y divide-line">
                    {Object.entries(data.documents_by_format)
                      .sort((a, b) => b[1] - a[1])
                      .map(([fmt, count]) => (
                        <tr key={fmt}>
                          <td className="py-2 uppercase">{fmt}</td>
                          <td className="tabular py-2 text-right">{count}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              )}
              {data.documents_requiring_reprocessing > 0 ? (
                <p className="mt-3 text-xs text-muted">
                  {data.documents_requiring_reprocessing} document(s) were indexed by an older pipeline and must be reprocessed
                  before they can be cited.
                </p>
              ) : null}
            </Panel>
          </div>
        </>
      ) : null}
    </div>
  );
}
