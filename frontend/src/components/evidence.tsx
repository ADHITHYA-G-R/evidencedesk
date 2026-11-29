"use client";

import { ExternalLink, Lock } from "lucide-react";
import Link from "next/link";

import { AVAILABILITY_LABELS, shortHash } from "@/lib/format";
import type { EvidenceSnapshot } from "@/lib/types";

import { cx, Tag } from "./ui";

/** Renders text with one highlighted span; offsets must come from stored provenance. */
export function HighlightedText({ text, start, end }: { text: string; start: number | null; end: number | null }) {
  if (start === null || end === null || start < 0 || end > text.length || start >= end) {
    return <>{text}</>;
  }
  return (
    <>
      {text.slice(0, start)}
      <mark className="evidence-mark">{text.slice(start, end)}</mark>
      {text.slice(end)}
    </>
  );
}

function quoteRange(excerpt: string, quote: string | null, status: string | null): [number, number] | null {
  if (!quote || status !== "exact_match") return null;
  const index = excerpt.indexOf(quote);
  return index >= 0 ? [index, index + quote.length] : null;
}

export function evidenceHref(snapshot: EvidenceSnapshot): string | null {
  if (snapshot.availability !== "current" || snapshot.block_index === null) return null;
  const params = new URLSearchParams({ block: String(snapshot.block_index) });
  if (snapshot.char_start !== null && snapshot.char_end !== null) {
    params.set("start", String(snapshot.char_start));
    params.set("end", String(snapshot.char_end));
  }
  return `/documents/${encodeURIComponent(snapshot.document_id)}?${params.toString()}`;
}

export function SnapshotCard({
  snapshot,
  compact = false,
  selected = false,
  onSelect,
  calm = false,
}: {
  snapshot: EvidenceSnapshot;
  compact?: boolean;
  selected?: boolean;
  onSelect?: () => void;
  /** Evidence of a non-risk finding: contradicting passages are not styled as a warning. */
  calm?: boolean;
}) {
  if (snapshot.redacted) {
    return (
      <div className="rounded-md border border-line bg-paper px-3 py-2.5 text-sm text-muted">
        <div className="flex items-center gap-2">
          <Lock aria-hidden className="size-3.5" />
          <span className="font-medium text-ink-soft">[{snapshot.evidence_label}]</span>
          <span>{AVAILABILITY_LABELS.access_restricted}</span>
        </div>
      </div>
    );
  }
  const excerpt = snapshot.excerpt ?? "";
  const range = quoteRange(excerpt, snapshot.quote, snapshot.quote_status);
  const href = evidenceHref(snapshot);
  const heading = snapshot.section?.heading_path?.length ? snapshot.section.heading_path.join(" › ") : null;

  return (
    <article
      className={cx(
        "print-break-avoid rounded-md border bg-surface px-3 py-2.5",
        selected ? "border-accent ring-1 ring-accent/30" : "border-line",
        onSelect && "cursor-pointer hover:border-line-strong",
      )}
      onClick={onSelect}
    >
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[0.8125rem]">
        <span className="font-semibold text-ink">[{snapshot.evidence_label}]</span>
        <span className="truncate font-medium text-ink-soft">{snapshot.document_filename ?? "Unknown document"}</span>
        {snapshot.location_label ? <span className="text-muted">· {snapshot.location_label}</span> : null}
        {snapshot.role !== "citation" ? (
          <Tag
            tone={
              snapshot.role === "contradicting" ? (calm ? "neutral" : "warning") : snapshot.role === "qualifying" ? "info" : "accent"
            }
          >
            {snapshot.role}
          </Tag>
        ) : null}
        {snapshot.content_type === "table" ? <Tag title="Header-paired rendering of a table on this page">table</Tag> : null}
        {snapshot.availability !== "current" ? <Tag tone="warning">{AVAILABILITY_LABELS[snapshot.availability]}</Tag> : null}
      </div>
      {heading ? <p className="mt-0.5 text-xs text-muted">{heading}</p> : null}
      {snapshot.quote ? (
        <blockquote className="mt-2 border-l-2 border-accent/60 pl-3 text-sm text-ink">
          “{snapshot.quote}”
          {snapshot.quote_status && snapshot.quote_status !== "exact_match" ? (
            <span className="ml-2 text-xs text-muted">({snapshot.quote_status.replaceAll("_", " ")})</span>
          ) : null}
        </blockquote>
      ) : null}
      {!compact && excerpt ? (
        <div className="evidence-text mt-2 max-h-56 overflow-auto rounded bg-paper px-2.5 py-2 text-ink-soft">
          <HighlightedText text={excerpt} start={range?.[0] ?? null} end={range?.[1] ?? null} />
        </div>
      ) : null}
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.7rem] text-faint">
        <span title="Document SHA-256 at the time of citation">sha256 {shortHash(snapshot.document_sha256)}</span>
        {snapshot.char_start !== null && snapshot.char_end !== null ? (
          <span className="tabular">
            block {snapshot.block_index} · chars {snapshot.char_start}–{snapshot.char_end}
          </span>
        ) : null}
        {href ? (
          <Link
            href={href}
            onClick={(e) => e.stopPropagation()}
            className="no-print inline-flex items-center gap-1 text-accent hover:underline"
          >
            Open in document <ExternalLink aria-hidden className="size-3" />
          </Link>
        ) : null}
      </div>
    </article>
  );
}
