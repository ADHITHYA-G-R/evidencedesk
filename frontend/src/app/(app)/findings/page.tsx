"use client";

import { ScanSearch, Square } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { FindingCard } from "@/components/finding-card";
import { Button, EmptyState, Notice, PageHeader, Panel, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import {
  CATEGORY_LABELS,
  errorMessage,
  FINDING_STATUS_LABELS,
  isAbort,
  REVIEW_LABELS,
  SEVERITY_LABELS,
  SEVERITY_ORDER,
} from "@/lib/format";
import { useSystemStatus } from "@/lib/system-status";
import type { Finding } from "@/lib/types";
import { useResource } from "@/lib/use-resource";

function AnalysisRunner({ onCompleted }: { onCompleted: () => void }) {
  const status = useSystemStatus();
  const investigations = useResource((signal) => api.listInvestigations(signal));
  const [investigationId, setInvestigationId] = useState("");
  const [focus, setFocus] = useState("");
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<{ tone: "success" | "error" | "neutral"; text: string } | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const llmReady = status.data?.llm.configured ?? false;
  const limits = status.data?.investigation_limits;

  useEffect(() => () => controllerRef.current?.abort(), []);
  useEffect(() => {
    const first = investigations.data?.investigations[0];
    if (!investigationId && first) setInvestigationId(first.id);
  }, [investigations.data, investigationId]);

  async function run() {
    if (running || !investigationId) return;
    const controller = new AbortController();
    controllerRef.current = controller;
    setRunning(true);
    setResult(null);
    try {
      const detail = await api.analyze(investigationId, focus.trim() || null, controller.signal);
      const entry = detail.entries[detail.entries.length - 1];
      const count = entry?.finding_ids.length ?? 0;
      setResult({
        tone: "success",
        text: `Analysis completed: ${count} verified finding(s) recorded in “${detail.title}”. The review was bounded and is not exhaustive.`,
      });
      setFocus("");
      onCompleted();
    } catch (err) {
      if (isAbort(err)) setResult({ tone: "neutral", text: "Stopped waiting. If the model request was already sent it may still complete." });
      else setResult({ tone: "error", text: errorMessage(err) });
    } finally {
      controllerRef.current = null;
      setRunning(false);
    }
  }

  const list = investigations.data?.investigations ?? [];
  return (
    <Panel title="Analyse documents">
      <div className="space-y-3 text-sm">
        {!llmReady && status.data ? (
          <Notice tone="warning" title="Language model not configured">Analysis cannot run until an administrator configures a model provider.</Notice>
        ) : null}
        <p className="text-xs text-muted">
          Searches the investigation&apos;s documents with a fixed set of probes
          {limits ? ` (≤ ${limits.max_queries} queries, ≤ ${limits.max_passages} passages)` : ""}, sends them in one model request, and keeps
          only findings whose quotes match the stored passages.
        </p>
        {investigations.loading && !investigations.data ? (
          <Spinner label="Loading investigations…" />
        ) : list.length === 0 ? (
          <p className="text-sm text-muted">
            <Link href="/investigations" className="text-accent hover:underline">Create an investigation</Link> to choose the documents to analyse.
          </p>
        ) : (
          <>
            <label className="block">
              <span className="text-muted">Investigation</span>
              <select
                value={investigationId}
                onChange={(e) => setInvestigationId(e.target.value)}
                disabled={running}
                className="mt-1 h-9 w-full rounded-md border border-line-strong bg-surface px-2"
              >
                {list.map((inv) => (
                  <option key={inv.id} value={inv.id}>
                    {inv.title} — {inv.scope_document_ids.length ? `${inv.scope_document_ids.length} document(s)` : "all accessible documents"}
                  </option>
                ))}
              </select>
            </label>
            <label className="block">
              <span className="text-muted">Focus (optional)</span>
              <input
                value={focus}
                onChange={(e) => setFocus(e.target.value)}
                maxLength={1000}
                disabled={running}
                className="mt-1 h-9 w-full rounded-md border border-line-strong px-2"
              />
            </label>
            <div className="flex gap-2">
              <Button variant="primary" icon={<ScanSearch className="size-4" />} busy={running} disabled={!llmReady || !investigationId} onClick={() => void run()}>
                Run analysis
              </Button>
              {running ? (
                <Button variant="ghost" icon={<Square className="size-3" />} onClick={() => controllerRef.current?.abort()}>
                  Stop waiting
                </Button>
              ) : null}
            </div>
          </>
        )}
        {running ? <Spinner label="Analysing within the configured limits…" /> : null}
        {result ? <Notice tone={result.tone}>{result.text}</Notice> : null}
      </div>
    </Panel>
  );
}

export default function FindingsPage() {
  const [severity, setSeverity] = useState("");
  const [category, setCategory] = useState("");
  const [classification, setClassification] = useState("");
  const [review, setReview] = useState("open");
  const findings = useResource(
    (signal) => api.listFindings({ severity, category, review_status: review, finding_status: classification }, signal),
    [severity, category, review, classification],
  );
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  function update(updated: Finding) {
    if (!findings.data) return;
    findings.setData({
      ...findings.data,
      findings: findings.data.findings.map((f) => (f.id === updated.id ? { ...f, ...updated, investigation_title: f.investigation_title } : f)),
    });
  }

  const select = "h-9 rounded-md border border-line-strong bg-surface px-2 text-sm";

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-8 py-8">
      <PageHeader
        title="Findings"
        description="Verified findings from all investigations you can see: risks to review, plus exceptions, resolved differences and informational notes that are not risks. Findings are indicators for human review, not conclusions."
      />
      <div className="grid gap-6 lg:grid-cols-[1fr_20rem]">
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <select aria-label="Severity" value={severity} onChange={(e) => setSeverity(e.target.value)} className={select}>
              <option value="">All severities</option>
              {SEVERITY_ORDER.map((s) => (
                <option key={s} value={s}>{SEVERITY_LABELS[s]}</option>
              ))}
            </select>
            <select aria-label="Classification" value={classification} onChange={(e) => setClassification(e.target.value)} className={select}>
              <option value="">All classifications</option>
              {Object.entries(FINDING_STATUS_LABELS).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
            <select aria-label="Category" value={category} onChange={(e) => setCategory(e.target.value)} className={select}>
              <option value="">All categories</option>
              {Object.entries(CATEGORY_LABELS).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
            <select aria-label="Review status" value={review} onChange={(e) => setReview(e.target.value)} className={select}>
              <option value="">Any review status</option>
              {Object.entries(REVIEW_LABELS).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
            {findings.data ? <span className="text-xs text-muted">{findings.data.total} finding(s)</span> : null}
          </div>
          {findings.loading && !findings.data ? <Spinner label="Loading findings…" /> : null}
          {findings.error ? <Notice tone="error">{findings.error}</Notice> : null}
          {findings.data && findings.data.findings.length === 0 ? (
            <EmptyState title="No findings match these filters">
              Findings are created only by analysis runs and only when their evidence verifies. An empty list does not mean the documents
              contain no issues.
            </EmptyState>
          ) : null}
          {findings.data?.findings.map((finding) => (
            <div key={finding.id} className="space-y-1">
              <FindingCard finding={finding} showInvestigation onUpdated={update} showEvidence={expanded.has(finding.id)} />
              <button
                type="button"
                className="text-xs text-accent hover:underline"
                onClick={() =>
                  setExpanded((set) => {
                    const next = new Set(set);
                    if (next.has(finding.id)) next.delete(finding.id);
                    else next.add(finding.id);
                    return next;
                  })
                }
              >
                {expanded.has(finding.id) ? "Hide evidence" : "Show evidence"}
              </button>
            </div>
          ))}
        </div>
        <div>
          <AnalysisRunner onCompleted={findings.reload} />
        </div>
      </div>
    </div>
  );
}
