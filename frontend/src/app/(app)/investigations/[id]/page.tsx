"use client";

import { ArrowLeft, ClipboardList, PanelLeftOpen, ScanSearch, Send, Square, Trash2, X } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Fragment, Suspense, useEffect, useMemo, useRef, useState, type FormEvent } from "react";

import { DocumentPicker } from "@/components/document-picker";
import { SnapshotCard } from "@/components/evidence";
import { FindingCard } from "@/components/finding-card";
import { Button, ConfirmDialog, EmptyState, Notice, Spinner, Tag, cx } from "@/components/ui";
import { ClaimChecks, VerificationSummaryLine, VerificationTag } from "@/components/verification";
import { api, ApiError } from "@/lib/api";
import {
  ANSWER_STATUS_LABELS,
  AVAILABILITY_LABELS,
  errorMessage,
  formatDateTime,
  isAbort,
  NON_RISK_STATUSES,
  SEVERITY_ORDER,
  STATUS_LABELS,
} from "@/lib/format";
import { useSystemStatus } from "@/lib/system-status";
import type {
  Availability,
  DocumentStatus,
  EvidenceSnapshot,
  Finding,
  InvestigationDetail,
  InvestigationEntry,
  ProviderUsage,
} from "@/lib/types";
import { useResource } from "@/lib/use-resource";

// Scope entries carry the document's processing status, or one of these when it is gone or hidden.
const UNAVAILABLE = new Set(["document_deleted", "access_restricted"]);

type Selection = { kind: "entry"; id: string } | { kind: "finding"; id: string } | null;
type Busy = { kind: "question" | "analysis"; text: string } | null;

function providerErrorTitle(status: number | undefined): string {
  if (status === 429) return "Model rate limit reached";
  if (status === 504) return "Model request timed out";
  if (status === 503) return "Model provider unavailable";
  return "Model provider error";
}

function usageLabel(usage: ProviderUsage | undefined): string | null {
  if (!usage || (usage.input_tokens == null && usage.output_tokens == null)) return null;
  const parts = [`${(usage.input_tokens ?? 0).toLocaleString()} in`, `${(usage.output_tokens ?? 0).toLocaleString()} out tokens`];
  return parts.join(" / ");
}

function AnswerText({ text, onCite }: { text: string; onCite: (label: string) => void }) {
  const parts = text.split(/(\[E\d+\])/g);
  return (
    <p className="whitespace-pre-line text-[0.9375rem] leading-relaxed text-ink">
      {parts.map((part, index) => {
        const match = /^\[(E\d+)\]$/.exec(part);
        if (!match) return <Fragment key={index}>{part}</Fragment>;
        return (
          <button
            key={index}
            type="button"
            onClick={() => onCite(match[1]!)}
            className="mx-0.5 rounded bg-accent-soft px-1 text-[0.75rem] font-semibold text-accent hover:bg-accent hover:text-white"
          >
            {match[1]}
          </button>
        );
      })}
    </p>
  );
}

function EntryView({
  entry,
  selected,
  onSelect,
  onCite,
  onShowFindings,
}: {
  entry: InvestigationEntry;
  selected: boolean;
  onSelect: () => void;
  onCite: (label: string) => void;
  onShowFindings: () => void;
}) {
  if (entry.kind === "analysis") {
    const coverage = entry.coverage;
    const rejected = Array.isArray(entry.verification.rejected_findings) ? entry.verification.rejected_findings.length : 0;
    const uncovered = coverage.documents_without_analyzed_passages?.length ?? 0;
    return (
      <article
        className={cx("rounded-lg border bg-surface px-5 py-4", selected ? "border-accent ring-1 ring-accent/30" : "border-line")}
        onClick={onSelect}
      >
        <div className="flex flex-wrap items-center gap-2">
          <ScanSearch aria-hidden className="size-4 text-accent" />
          <span className="text-sm font-semibold">Document analysis</span>
          <span className="text-xs text-muted">{formatDateTime(entry.created_at)}</span>
        </div>
        {entry.question ? <p className="mt-1 text-xs text-muted">Focus: {entry.question}</p> : null}
        {entry.answer ? <p className="mt-2 text-sm leading-relaxed text-ink-soft">{entry.answer}</p> : null}
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
          <span>
            <button type="button" className="font-medium text-accent hover:underline" onClick={onShowFindings}>
              {entry.finding_ids.length} verified finding(s)
            </button>
          </span>
          {rejected ? <span>{rejected} model finding(s) rejected by verification</span> : null}
          <span>
            {coverage.passages_analyzed ?? 0} passages from {coverage.documents_with_analyzed_passages ?? 0} of{" "}
            {coverage.documents_in_scope ?? 0} document(s)
          </span>
          {entry.llm_model ? <span>Model {entry.llm_model}</span> : null}
          <span>{entry.retrieval_mode === "hybrid" ? "Hybrid retrieval" : "Lexical retrieval"}</span>
          {usageLabel(coverage.provider_usage) ? <span>{usageLabel(coverage.provider_usage)}</span> : null}
        </div>
        <p className="mt-2 text-xs text-muted">{coverage.statement}</p>
        {uncovered ? (
          <p className="mt-1 text-xs text-medium">{uncovered} document(s) in scope contributed no passages to this analysis.</p>
        ) : null}
        {entry.warnings.length ? (
          <ul className="mt-2 list-disc pl-5 text-xs text-medium">
            {entry.warnings.slice(0, 6).map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        ) : null}
      </article>
    );
  }

  const statusLabel = entry.answer_status ? ANSWER_STATUS_LABELS[entry.answer_status] ?? entry.answer_status : null;
  return (
    <div className="space-y-2">
      <div className="ml-auto max-w-[85%] rounded-lg bg-ink px-4 py-2.5 text-sm text-white">{entry.question}</div>
      <article
        className={cx(
          "cursor-pointer rounded-lg border bg-surface px-5 py-4",
          selected ? "border-accent ring-1 ring-accent/30" : "border-line",
        )}
        onClick={onSelect}
      >
        <div className="mb-2 flex flex-wrap items-center gap-2">
          {statusLabel ? (
            <Tag tone={entry.answer_status === "answered" ? "ok" : entry.answer_status === "insufficient_evidence" ? "neutral" : "warning"}>
              {statusLabel}
            </Tag>
          ) : null}
          <VerificationTag entry={entry} />
          <span className="text-xs text-muted">{formatDateTime(entry.created_at)}</span>
        </div>
        {entry.answer ? <AnswerText text={entry.answer} onCite={onCite} /> : <p className="text-sm text-muted">No answer.</p>}
        <VerificationSummaryLine entry={entry} />
        <ClaimChecks entry={entry} />
        {entry.uncertainty.length ? (
          <div className="mt-3 rounded-md bg-paper px-3 py-2 text-xs text-ink-soft">
            <p className="font-medium uppercase tracking-[0.05em] text-muted">Uncertainty and gaps</p>
            {entry.uncertainty.map((u) => (
              <p key={u} className="mt-1">{u}</p>
            ))}
          </div>
        ) : null}
        {entry.warnings.length ? (
          <ul className="mt-2 list-disc pl-5 text-xs text-medium">
            {entry.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        ) : null}
        <p className="mt-3 text-xs text-muted">
          {entry.citations.length} citation(s)
          {entry.llm_model ? ` · ${entry.llm_model}` : ""} · {entry.retrieval_mode === "hybrid" ? "hybrid retrieval" : "lexical retrieval"}
          {usageLabel(entry.coverage.provider_usage) ? ` · ${usageLabel(entry.coverage.provider_usage)}` : ""}
        </p>
      </article>
    </div>
  );
}

function EvidencePanel({
  detail,
  selection,
  activeLabel,
}: {
  detail: InvestigationDetail;
  selection: Selection;
  activeLabel: string | null;
}) {
  const refs = useRef<Record<string, HTMLDivElement | null>>({});
  useEffect(() => {
    if (activeLabel) refs.current[activeLabel]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [activeLabel, selection]);

  let heading = "Evidence";
  let groups: { title: string | null; items: EvidenceSnapshot[]; calm?: boolean }[] = [];
  if (selection?.kind === "entry") {
    const entry = detail.entries.find((e) => e.id === selection.id);
    if (entry?.kind === "analysis") {
      heading = "Analysis evidence";
      groups = detail.findings
        .filter((f) => f.entry_id === entry.id)
        .map((f) => ({
          title: f.title,
          items: [...f.supporting_evidence, ...f.contradicting_evidence, ...(f.qualifying_evidence ?? [])],
          calm: NON_RISK_STATUSES.has(f.finding_status),
        }));
      if (entry.citations.length) groups.push({ title: "Other passages", items: entry.citations });
    } else if (entry) {
      heading = "Answer citations";
      groups = [{ title: null, items: entry.citations }];
    }
  } else if (selection?.kind === "finding") {
    const finding = detail.findings.find((f) => f.id === selection.id);
    if (finding) {
      heading = "Finding evidence";
      const calm = NON_RISK_STATUSES.has(finding.finding_status);
      groups = [
        { title: "Supporting", items: finding.supporting_evidence },
        { title: "Contradicting", items: finding.contradicting_evidence, calm },
        { title: "Qualifying (exceptions, amendments, approvals)", items: finding.qualifying_evidence ?? [] },
      ];
    }
  }
  const total = groups.reduce((n, g) => n + g.items.length, 0);

  return (
    <div className="flex h-full flex-col">
      <div className="border-b border-line px-5 py-3">
        <h2 className="text-[0.8125rem] font-semibold uppercase tracking-[0.06em] text-ink-soft">{heading}</h2>
        <p className="mt-0.5 text-xs text-muted">Excerpts are stored exactly as cited and remain readable after reprocessing or deletion.</p>
      </div>
      <div className="flex-1 space-y-4 overflow-auto px-5 py-4">
        {!selection || total === 0 ? (
          <p className="text-sm text-muted">{selection ? "No evidence passages are attached." : "Select an answer or finding to see its evidence."}</p>
        ) : (
          groups.map((group, index) =>
            group.items.length || group.title === "Supporting" ? (
              <section key={`${group.title ?? "all"}-${index}`} className="space-y-2">
                {group.title ? <h3 className="text-xs font-medium tracking-[0.02em] text-muted">{group.title}</h3> : null}
                {group.items.length === 0 ? <p className="text-xs text-muted">None.</p> : null}
                {group.items.map((snapshot) => (
                  <div key={snapshot.id} ref={(el) => { refs.current[snapshot.evidence_label] = el; }}>
                    <SnapshotCard snapshot={snapshot} selected={activeLabel === snapshot.evidence_label} calm={group.calm} />
                  </div>
                ))}
              </section>
            ) : null,
          )
        )}
      </div>
    </div>
  );
}

function Workspace() {
  const { id } = useParams<{ id: string }>();
  const search = useSearchParams();
  const router = useRouter();
  const status = useSystemStatus();
  const detail = useResource((signal) => api.getInvestigation(id, signal), [id]);
  const documents = useResource((signal) => api.listDocuments(signal));
  const [selection, setSelection] = useState<Selection>(null);
  const [activeLabel, setActiveLabel] = useState<string | null>(null);
  const [tab, setTab] = useState<"conversation" | "findings">("conversation");
  const [question, setQuestion] = useState("");
  const [focus, setFocus] = useState("");
  const [showAnalyze, setShowAnalyze] = useState(false);
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState<{ message: string; provider: boolean; status?: number } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [editingScope, setEditingScope] = useState(false);
  const [scopeDraft, setScopeDraft] = useState<Set<string>>(new Set());
  const [savingScope, setSavingScope] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const controllerRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const data = detail.data;
  const llmReady = status.data?.llm.configured ?? false;

  useEffect(() => {
    const findingId = search.get("finding");
    if (findingId && data?.findings.some((f) => f.id === findingId)) {
      setTab("findings");
      setSelection({ kind: "finding", id: findingId });
      document.getElementById(`finding-${findingId}`)?.scrollIntoView({ block: "center" });
    } else if (data && !selection && data.entries.length) {
      setSelection({ kind: "entry", id: data.entries[data.entries.length - 1]!.id });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, search]);

  useEffect(() => () => controllerRef.current?.abort(), []);

  const sortedFindings = useMemo(() => {
    const findings = data?.findings ?? [];
    return [...findings].sort(
      (a, b) =>
        SEVERITY_ORDER.indexOf(a.severity) - SEVERITY_ORDER.indexOf(b.severity) ||
        Number(a.review_status !== "open") - Number(b.review_status !== "open"),
    );
  }, [data?.findings]);

  async function run(kind: "question" | "analysis") {
    if (busy || !data) return;
    const text = kind === "question" ? question.trim() : focus.trim();
    if (kind === "question" && !text) return;
    const controller = new AbortController();
    controllerRef.current = controller;
    setBusy({ kind, text });
    setError(null);
    setNotice(null);
    try {
      const updated =
        kind === "question" ? await api.askQuestion(id, text, controller.signal) : await api.analyze(id, text || null, controller.signal);
      detail.setData(updated);
      const newest = updated.entries[updated.entries.length - 1];
      if (newest) setSelection({ kind: "entry", id: newest.id });
      setActiveLabel(null);
      if (kind === "question") setQuestion("");
      else {
        setFocus("");
        setShowAnalyze(false);
      }
      setTab("conversation");
      window.setTimeout(() => endRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
    } catch (err) {
      if (isAbort(err)) {
        setNotice("Stopped waiting for the server. If the request had already reached the model it may still complete; refresh to check.");
      } else {
        const status = err instanceof ApiError ? err.status : undefined;
        setError({
          message: errorMessage(err),
          provider: status !== undefined && [429, 502, 503, 504].includes(status),
          status,
        });
      }
    } finally {
      controllerRef.current = null;
      setBusy(null);
    }
  }

  async function saveScope() {
    setSavingScope(true);
    setError(null);
    try {
      detail.setData(await api.updateInvestigation(id, { document_ids: Array.from(scopeDraft) }));
      setEditingScope(false);
    } catch (err) {
      setError({ message: errorMessage(err), provider: false });
    } finally {
      setSavingScope(false);
    }
  }

  async function removeInvestigation() {
    setDeleting(true);
    try {
      await api.deleteInvestigation(id);
      router.replace("/investigations");
    } catch (err) {
      setError({ message: errorMessage(err), provider: false });
      setConfirmDelete(false);
      setDeleting(false);
    }
  }

  function updateFinding(updated: Finding) {
    if (!data) return;
    detail.setData({ ...data, findings: data.findings.map((f) => (f.id === updated.id ? { ...f, ...updated } : f)) });
  }

  if (detail.loading && !data) return <div className="px-8 py-8"><Spinner label="Loading investigation…" /></div>;
  if (detail.error || !data) {
    return (
      <div className="mx-auto max-w-4xl space-y-4 px-8 py-8">
        <Link href="/investigations" className="inline-flex items-center gap-1 text-sm text-muted hover:text-ink">
          <ArrowLeft className="size-4" /> Investigations
        </Link>
        <Notice tone="error" title="Investigation unavailable">{detail.error ?? "Not found."}</Notice>
      </div>
    );
  }

  const openCount = data.findings.filter((f) => f.review_status === "open").length;
  const limits = status.data?.investigation_limits;

  return (
    <div className="flex h-screen min-h-0">
      {/* Left: investigation navigation and scope; a drawer below the 2xl breakpoint */}
      {detailsOpen ? <div className="fixed inset-0 z-30 bg-ink/20 2xl:hidden" onClick={() => setDetailsOpen(false)} /> : null}
      <aside
        className={cx(
          "w-72 shrink-0 flex-col border-r border-line bg-surface",
          detailsOpen ? "fixed inset-y-0 left-0 z-40 flex shadow-xl 2xl:static 2xl:z-auto 2xl:shadow-none" : "hidden 2xl:flex",
        )}
      >
        <div className="border-b border-line px-5 py-4">
          <div className="flex items-center justify-between">
            <Link href="/investigations" className="inline-flex items-center gap-1 text-xs text-muted hover:text-ink">
              <ArrowLeft className="size-3.5" /> Investigations
            </Link>
            <button
              type="button"
              aria-label="Close details"
              className="rounded p-1 text-muted hover:text-ink 2xl:hidden"
              onClick={() => setDetailsOpen(false)}
            >
              <X className="size-4" />
            </button>
          </div>
          <h1 className="mt-2 text-lg font-semibold leading-snug tracking-[-0.01em]">{data.title}</h1>
          {data.description ? <p className="mt-1 text-xs text-muted">{data.description}</p> : null}
          <p className="mt-2 text-[0.7rem] text-faint">Created {formatDateTime(data.created_at)}</p>
        </div>
        <div className="flex-1 overflow-auto px-5 py-4">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-ink-soft">Document scope</h2>
            {!editingScope ? (
              <button
                type="button"
                className="text-xs text-accent hover:underline"
                onClick={() => {
                  setScopeDraft(new Set(data.scope_documents.filter((d) => !UNAVAILABLE.has(d.availability)).map((d) => d.document_id)));
                  setEditingScope(true);
                }}
              >
                Edit
              </button>
            ) : null}
          </div>
          {editingScope ? (
            <div className="mt-2 space-y-2">
              {documents.data ? (
                <DocumentPicker documents={documents.data.documents} selected={scopeDraft} onChange={setScopeDraft} disabled={savingScope} />
              ) : documents.error ? (
                <Notice tone="error">{documents.error}</Notice>
              ) : (
                <Spinner label="Loading documents…" />
              )}
              <p className="text-xs text-muted">No selection means every processed document you can access.</p>
              <div className="flex gap-2">
                <Button className="h-8 text-xs" variant="primary" busy={savingScope} onClick={() => void saveScope()}>
                  Save scope
                </Button>
                <Button className="h-8 text-xs" onClick={() => setEditingScope(false)} disabled={savingScope}>
                  Cancel
                </Button>
              </div>
            </div>
          ) : data.scope_documents.length === 0 ? (
            <p className="mt-2 text-sm text-muted">All processed documents you can access.</p>
          ) : (
            <ul className="mt-2 space-y-1.5">
              {data.scope_documents.map((doc) => {
                const unavailable = UNAVAILABLE.has(doc.availability);
                return (
                  <li key={doc.document_id} className="text-sm">
                    {unavailable ? (
                      <span className="block truncate text-muted">{doc.filename ?? "Unavailable document"}</span>
                    ) : (
                      <Link href={`/documents/${doc.document_id}`} className="block truncate hover:underline">
                        {doc.filename}
                      </Link>
                    )}
                    {unavailable ? (
                      <span className="text-[0.7rem] text-medium">{AVAILABILITY_LABELS[doc.availability as Availability]}</span>
                    ) : doc.availability !== "processed" ? (
                      <span className="text-[0.7rem] text-medium">{STATUS_LABELS[doc.availability as DocumentStatus] ?? doc.availability} — not searchable</span>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}

          <h2 className="mt-6 text-xs font-semibold uppercase tracking-[0.06em] text-ink-soft">Record</h2>
          <ul className="mt-2 space-y-1 text-sm">
            <li className="flex justify-between"><span className="text-muted">Questions</span><span className="tabular">{data.entries.filter((e) => e.kind === "question").length}</span></li>
            <li className="flex justify-between"><span className="text-muted">Analysis runs</span><span className="tabular">{data.entries.filter((e) => e.kind === "analysis").length}</span></li>
            <li className="flex justify-between"><span className="text-muted">Open findings</span><span className="tabular">{openCount} / {data.findings.length}</span></li>
          </ul>
        </div>
        <div className="space-y-2 border-t border-line px-5 py-4">
          <Link
            href={`/investigations/${id}/report`}
            className="flex h-9 items-center justify-center gap-2 rounded-md border border-line-strong text-sm font-medium hover:border-ink/40"
          >
            <ClipboardList className="size-4" /> Report
          </Link>
          <Button variant="ghost" className="w-full text-xs text-muted" icon={<Trash2 className="size-3.5" />} onClick={() => setConfirmDelete(true)}>
            Delete investigation
          </Button>
        </div>
      </aside>

      {/* Center: conversation / findings */}
      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center gap-1 border-b border-line bg-surface px-6">
          <button
            type="button"
            onClick={() => setDetailsOpen(true)}
            className="mr-3 flex min-w-0 max-w-[18rem] items-center gap-2 border-r border-line py-3 pr-4 text-sm font-medium hover:text-accent 2xl:hidden"
            title="Scope, record and report"
          >
            <PanelLeftOpen aria-hidden className="size-4 shrink-0 text-muted" />
            <span className="truncate">{data.title}</span>
          </button>
          {(["conversation", "findings"] as const).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setTab(key)}
              className={cx(
                "-mb-px whitespace-nowrap border-b-2 px-3 py-3 text-sm",
                tab === key ? "border-ink font-medium text-ink" : "border-transparent text-muted hover:text-ink",
              )}
            >
              {key === "conversation" ? "Conversation" : `Findings (${data.findings.length})`}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-auto px-6 py-5">
          <div className="mx-auto max-w-3xl space-y-5">
            {!llmReady && status.data ? (
              <Notice tone="warning" title="Language model not configured">
                Questions and document analysis need a configured model provider. Nothing is generated without one. You can still
                review existing entries and evidence.
              </Notice>
            ) : null}
            {status.data && status.data.retrieval_mode !== "hybrid" ? (
              <p className="text-xs text-muted">Retrieval mode: lexical only (no embedding provider configured).</p>
            ) : null}

            {tab === "conversation" ? (
              <>
                {data.entries.length === 0 && !busy ? (
                  <EmptyState title="No questions yet">
                    Ask a question about the documents in scope, or run a bounded document analysis to look for contradictions,
                    discrepancies and gaps.
                  </EmptyState>
                ) : null}
                {data.entries.map((entry) => (
                  <EntryView
                    key={entry.id}
                    entry={entry}
                    selected={selection?.kind === "entry" && selection.id === entry.id}
                    onSelect={() => {
                      setSelection({ kind: "entry", id: entry.id });
                      setActiveLabel(null);
                    }}
                    onCite={(label) => {
                      setSelection({ kind: "entry", id: entry.id });
                      setActiveLabel(label);
                    }}
                    onShowFindings={() => setTab("findings")}
                  />
                ))}
                {busy ? (
                  <div className="space-y-2">
                    {busy.kind === "question" ? (
                      <div className="ml-auto max-w-[85%] rounded-lg bg-ink px-4 py-2.5 text-sm text-white">{busy.text}</div>
                    ) : null}
                    <div className="flex items-center justify-between rounded-lg border border-line bg-surface px-5 py-4">
                      <Spinner label={busy.kind === "question" ? "Retrieving evidence and generating a grounded answer…" : "Analysing documents within the configured limits…"} />
                      <Button variant="ghost" className="h-8 text-xs" icon={<Square className="size-3" />} onClick={() => controllerRef.current?.abort()}>
                        Stop waiting
                      </Button>
                    </div>
                  </div>
                ) : null}
                <div ref={endRef} />
              </>
            ) : sortedFindings.length === 0 ? (
              <EmptyState title="No findings">
                Findings are recorded only when an analysis run produces results that pass evidence verification. An empty list does not
                mean the documents are free of issues.
              </EmptyState>
            ) : (
              sortedFindings.map((finding) => (
                <FindingCard
                  key={finding.id}
                  finding={finding}
                  selected={selection?.kind === "finding" && selection.id === finding.id}
                  onSelect={() => {
                    setSelection({ kind: "finding", id: finding.id });
                    setActiveLabel(null);
                  }}
                  onUpdated={updateFinding}
                />
              ))
            )}
          </div>
        </div>

        <div className="border-t border-line bg-surface px-6 py-4">
          <div className="mx-auto max-w-3xl space-y-3">
            {error ? (
              <Notice tone="error" title={error.provider ? providerErrorTitle(error.status) : undefined} onDismiss={() => setError(null)}>
                {error.message}
              </Notice>
            ) : null}
            {notice ? <Notice onDismiss={() => setNotice(null)}>{notice}</Notice> : null}
            {showAnalyze ? (
              <div className="space-y-2 rounded-md border border-line bg-paper px-4 py-3">
                <p className="text-sm font-medium">Analyse documents</p>
                <p className="text-xs text-muted">
                  Runs a fixed set of searches
                  {limits ? ` (up to ${limits.max_queries} queries, ${limits.max_passages} passages, ${limits.max_findings} findings)` : ""} and
                  one model request. Only findings whose quotes are verified against the stored passages are kept. This is not an
                  exhaustive review.
                </p>
                <input
                  value={focus}
                  onChange={(e) => setFocus(e.target.value)}
                  maxLength={1000}
                  placeholder="Optional focus, e.g. approval of contract amendment CA-7"
                  className="h-9 w-full rounded-md border border-line-strong bg-surface px-3 text-sm"
                  disabled={busy !== null}
                />
                <div className="flex gap-2">
                  <Button variant="primary" icon={<ScanSearch className="size-4" />} busy={busy?.kind === "analysis"} disabled={!llmReady || busy !== null} onClick={() => void run("analysis")}>
                    Run analysis
                  </Button>
                  <Button onClick={() => setShowAnalyze(false)} disabled={busy !== null}>
                    Cancel
                  </Button>
                </div>
              </div>
            ) : null}
            <form
              onSubmit={(e: FormEvent) => {
                e.preventDefault();
                void run("question");
              }}
              className="space-y-2"
            >
              <label className="sr-only" htmlFor="question">Question</label>
              <textarea
                id="question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void run("question");
                  }
                }}
                rows={2}
                maxLength={2000}
                disabled={busy !== null}
                placeholder={llmReady ? "Ask a question about the documents in scope…" : "A language model must be configured to ask questions"}
                className="min-h-[2.75rem] w-full resize-none rounded-md border border-line-strong px-3 py-2 text-sm outline-none focus:border-accent disabled:bg-paper"
              />
              <div className="flex items-center justify-end gap-2">
                <span className="mr-auto hidden text-[0.7rem] text-faint xl:inline">Enter to send · Shift+Enter for a new line</span>
                {!showAnalyze ? (
                  <Button icon={<ScanSearch className="size-4" />} onClick={() => setShowAnalyze(true)} disabled={busy !== null}>
                    Analyse documents
                  </Button>
                ) : null}
                <Button type="submit" variant="primary" icon={<Send className="size-4" />} busy={busy?.kind === "question"} disabled={!llmReady || !question.trim() || busy !== null}>
                  Ask
                </Button>
              </div>
            </form>
          </div>
        </div>
      </section>

      {/* Right: evidence */}
      <aside className="w-80 shrink-0 border-l border-line bg-surface xl:w-[26rem]">
        <EvidencePanel detail={data} selection={selection} activeLabel={activeLabel} />
      </aside>

      <ConfirmDialog
        open={confirmDelete}
        title="Delete investigation?"
        confirmLabel="Delete investigation"
        busy={deleting}
        onCancel={() => setConfirmDelete(false)}
        onConfirm={() => void removeInvestigation()}
      >
        All questions, answers, findings and stored evidence excerpts in this investigation will be permanently removed. Source
        documents are not affected.
      </ConfirmDialog>
    </div>
  );
}

export default function InvestigationPage() {
  return (
    <Suspense fallback={<div className="px-8 py-8"><Spinner label="Loading…" /></div>}>
      <Workspace />
    </Suspense>
  );
}
