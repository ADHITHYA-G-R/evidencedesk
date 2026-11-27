"use client";

import { ArrowLeft, Trash2 } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";

import { HighlightedText } from "@/components/evidence";
import { Button, ConfirmDialog, KeyValue, Notice, PageHeader, Panel, Spinner, Tag, cx } from "@/components/ui";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { ACCESS_LABELS, errorMessage, formatBytes, formatDateTime, STATUS_LABELS } from "@/lib/format";
import type { AccessLevel, DocumentSummary, EvidenceChunk } from "@/lib/types";
import { useResource } from "@/lib/use-resource";

interface Highlight {
  block: number;
  start: number | null;
  end: number | null;
  source: "link" | "passage";
}

function parseIntParam(value: string | null): number | null {
  if (value === null || !/^\d+$/.test(value)) return null;
  return Number(value);
}

function AccessEditor({ doc, onSaved }: { doc: DocumentSummary; onSaved: (doc: DocumentSummary) => void }) {
  const { user } = useAuth();
  const [level, setLevel] = useState<AccessLevel>(doc.access_level);
  const [department, setDepartment] = useState(doc.department ?? user?.department ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isAdmin = user?.role === "admin";

  async function save() {
    setSaving(true);
    setError(null);
    try {
      onSaved(await api.updateDocumentAccess(doc.id, level, level === "department" ? department.trim() || null : null));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-3 text-sm">
      {error ? <Notice tone="error">{error}</Notice> : null}
      <label className="block">
        <span className="text-muted">Visibility</span>
        <select
          value={level}
          onChange={(e) => setLevel(e.target.value as AccessLevel)}
          className="mt-1 h-9 w-full rounded-md border border-line-strong bg-surface px-2"
        >
          <option value="restricted">Restricted</option>
          <option value="department">Department</option>
          <option value="organization">Organization</option>
        </select>
      </label>
      {level === "department" ? (
        <label className="block">
          <span className="text-muted">Department</span>
          <input
            value={department}
            onChange={(e) => setDepartment(e.target.value)}
            disabled={!isAdmin}
            className="mt-1 h-9 w-full rounded-md border border-line-strong bg-surface px-2 disabled:bg-paper"
          />
          {!isAdmin ? <span className="mt-1 block text-xs text-muted">Analysts can share only with their own department.</span> : null}
        </label>
      ) : null}
      <Button variant="primary" busy={saving} onClick={() => void save()}>
        Save visibility
      </Button>
    </div>
  );
}

function DocumentView() {
  const params = useParams<{ id: string }>();
  const id = params.id;
  const search = useSearchParams();
  const router = useRouter();
  const meta = useResource((signal) => api.getDocument(id, signal), [id]);
  const evidence = useResource((signal) => api.documentEvidence(id, signal), [id]);
  const [highlight, setHighlight] = useState<Highlight | null>(null);
  const [processing, setProcessing] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    const block = parseIntParam(search.get("block"));
    if (block === null) return;
    setHighlight({ block, start: parseIntParam(search.get("start")), end: parseIntParam(search.get("end")), source: "link" });
  }, [search]);

  const blocks = evidence.data?.blocks ?? [];
  const chunks = evidence.data?.chunks ?? [];
  const highlightBlock = highlight ? blocks.find((b) => b.block_index === highlight.block) : undefined;
  const highlightValid =
    highlight && highlightBlock && highlight.start !== null && highlight.end !== null
      ? highlight.end <= highlightBlock.text.length && highlight.start < highlight.end
      : false;

  useEffect(() => {
    if (!highlight || !evidence.data) return;
    document.getElementById(`block-${highlight.block}`)?.scrollIntoView({ block: "center" });
  }, [highlight, evidence.data]);

  const chunksByBlock = useMemo(() => {
    const map = new Map<number, EvidenceChunk[]>();
    for (const chunk of chunks) {
      if (chunk.block_index === null) continue;
      map.set(chunk.block_index, [...(map.get(chunk.block_index) ?? []), chunk]);
    }
    return map;
  }, [chunks]);

  async function process() {
    setProcessing(true);
    setActionError(null);
    try {
      await api.processDocument(id);
      setHighlight(null);
    } catch (err) {
      setActionError(errorMessage(err));
    } finally {
      setProcessing(false);
      meta.reload();
      evidence.reload();
    }
  }

  async function remove() {
    setDeleting(true);
    try {
      await api.deleteDocument(id);
      router.replace("/documents");
    } catch (err) {
      setActionError(errorMessage(err));
      setConfirmDelete(false);
      setDeleting(false);
    }
  }

  const doc = meta.data;
  if (meta.loading && !doc) return <div className="px-8 py-8"><Spinner label="Loading document…" /></div>;
  if (meta.error || !doc) {
    return (
      <div className="mx-auto max-w-6xl space-y-4 px-8 py-8">
        <Link href="/documents" className="inline-flex items-center gap-1 text-sm text-muted hover:text-ink">
          <ArrowLeft className="size-4" /> Documents
        </Link>
        <Notice tone="error" title="Document unavailable">{meta.error ?? "Not found."}</Notice>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6 px-8 py-8">
      <Link href="/documents" className="inline-flex items-center gap-1 text-sm text-muted hover:text-ink">
        <ArrowLeft className="size-4" /> Documents
      </Link>
      <PageHeader
        title={doc.filename}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <Tag>{(doc.document_format ?? "pdf").toUpperCase()}</Tag>
            <Tag tone={doc.status === "processed" ? "ok" : doc.status === "failed" ? "danger" : "neutral"}>{STATUS_LABELS[doc.status]}</Tag>
            {doc.requires_reprocessing ? <Tag tone="warning">Needs reprocessing</Tag> : null}
          </span>
        }
        actions={
          <>
            <Button busy={processing} onClick={() => void process()}>
              {doc.status === "processed" ? "Reprocess" : doc.status === "failed" ? "Retry processing" : "Process"}
            </Button>
            {doc.can_manage ? (
              <Button variant="ghost" icon={<Trash2 className="size-4" />} onClick={() => setConfirmDelete(true)}>
                Delete
              </Button>
            ) : null}
          </>
        }
      />
      {actionError ? <Notice tone="error" onDismiss={() => setActionError(null)}>{actionError}</Notice> : null}
      {doc.status === "failed" && doc.processing_error ? (
        <Notice tone="error" title="Processing failed">{doc.processing_error}</Notice>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-[1fr_22rem]">
        <Panel title="Source text" bodyClassName="p-0">
          {evidence.loading && !evidence.data ? (
            <div className="p-5"><Spinner label="Loading extracted text…" /></div>
          ) : evidence.error ? (
            <div className="p-5"><Notice tone="error">{evidence.error}</Notice></div>
          ) : blocks.length === 0 ? (
            <p className="p-5 text-sm text-muted">
              {doc.status === "processed" ? "No extracted text is available." : "Process the document to extract its text."}
            </p>
          ) : (
            <div>
              <p className="border-b border-line px-5 py-2.5 text-xs text-muted">
                Extracted text shown block by block. Highlights use stored character offsets
                {doc.document_format === "pdf" || !doc.document_format ? "; they are not drawn on the PDF page image." : "."}
                {highlight && !highlightValid && highlight.source === "link"
                  ? " The requested passage offsets do not match the current text, so no highlight is shown."
                  : ""}
              </p>
              <ol className="divide-y divide-line">
                {blocks.map((block) => {
                  const active = highlight?.block === block.block_index;
                  return (
                    <li key={block.block_id} id={`block-${block.block_index}`} className={cx("px-5 py-4", active && "bg-accent-soft/40")}>
                      <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-muted">
                        <span className="font-medium text-ink-soft">{block.location_label ?? `Block ${block.block_index}`}</span>
                        {block.section?.heading_path?.length ? <span>· {block.section.heading_path.join(" › ")}</span> : null}
                        {block.content_type !== "text" ? <Tag>{block.content_type}</Tag> : null}
                        <span className="tabular">· block {block.block_index}</span>
                        <span className="tabular" title="SHA-256 of the block text">· {block.text_sha256.slice(0, 10)}</span>
                        {(chunksByBlock.get(block.block_index)?.length ?? 0) > 0 ? (
                          <span>· {chunksByBlock.get(block.block_index)!.length} passage(s)</span>
                        ) : null}
                      </div>
                      <div className="evidence-text text-ink">
                        {active && highlightValid ? (
                          <HighlightedText text={block.text} start={highlight!.start} end={highlight!.end} />
                        ) : block.has_text ? (
                          block.text
                        ) : (
                          <span className="italic text-muted">No extractable text in this block.</span>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            </div>
          )}
        </Panel>

        <div className="space-y-6">
          <Panel title="Identity">
            <KeyValue
              items={[
                ["SHA-256", <span key="h" className="font-mono text-xs break-all">{doc.sha256}</span>],
                ["Size", formatBytes(doc.file_size_bytes)],
                ["Extractor", doc.extractor_name ? `${doc.extractor_name} v${doc.extractor_version}` : "—"],
                ["Chunker", doc.chunker_version ?? "—"],
                ["Provenance", doc.provenance_version ?? doc.provenance_status],
                ["Blocks", doc.block_count],
                ["Passages", doc.chunk_count],
                ["Embeddings", doc.embedding_count ? doc.embedding_count : "None (lexical search)"],
                ["Owner", doc.owner_username ?? "None (legacy document)"],
                ["Visibility", `${ACCESS_LABELS[doc.access_level] ?? doc.access_level}${doc.department ? ` · ${doc.department}` : ""}`],
                ["Uploaded", formatDateTime(doc.created_at)],
              ]}
            />
          </Panel>
          {doc.can_manage ? (
            <Panel title="Visibility">
              <AccessEditor key={doc.updated_at} doc={doc} onSaved={(updated) => meta.setData(updated)} />
            </Panel>
          ) : null}
          <Panel title={`Passages · ${chunks.length}`} bodyClassName="max-h-[32rem] overflow-auto p-0">
            {chunks.length === 0 ? (
              <p className="p-5 text-sm text-muted">No indexed passages.</p>
            ) : (
              <ul className="divide-y divide-line">
                {chunks.map((chunk) => {
                  const canHighlight = chunk.provenance_verified && chunk.block_index !== null;
                  return (
                    <li key={chunk.chunk_id}>
                      <button
                        type="button"
                        disabled={!canHighlight}
                        onClick={() =>
                          setHighlight({ block: chunk.block_index!, start: chunk.char_start, end: chunk.char_end, source: "passage" })
                        }
                        className="w-full px-5 py-2.5 text-left text-xs hover:bg-paper disabled:cursor-default"
                      >
                        <span className="flex items-center justify-between gap-2">
                          <span className="font-medium text-ink-soft">Passage {chunk.chunk_index + 1}</span>
                          <span className="text-muted">{chunk.location_label}</span>
                        </span>
                        <span className="mt-1 line-clamp-2 text-muted">{chunk.text}</span>
                        {!chunk.provenance_verified ? (
                          <span className="mt-1 block text-danger">Offsets not verified — not highlightable</span>
                        ) : null}
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </Panel>
        </div>
      </div>

      <ConfirmDialog
        open={confirmDelete}
        title="Delete document?"
        confirmLabel="Delete document"
        busy={deleting}
        onCancel={() => setConfirmDelete(false)}
        onConfirm={() => void remove()}
      >
        Its indexed passages are removed. Investigations that cited it keep their stored excerpts.
      </ConfirmDialog>
    </div>
  );
}

export default function DocumentPage() {
  return (
    <Suspense fallback={<div className="px-8 py-8"><Spinner label="Loading…" /></div>}>
      <DocumentView />
    </Suspense>
  );
}
