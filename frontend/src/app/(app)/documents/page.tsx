"use client";

import { FolderSearch, RefreshCw, Trash2 } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";

import { UploadZone } from "@/components/upload-zone";
import { Button, ConfirmDialog, EmptyState, Notice, PageHeader, Panel, Spinner, Tag } from "@/components/ui";
import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { ACCESS_LABELS, errorMessage, formatBytes, formatDateTime, STATUS_LABELS } from "@/lib/format";
import { useSystemStatus } from "@/lib/system-status";
import type { AccessLevel, DocumentStatus, DocumentSummary } from "@/lib/types";
import { useResource } from "@/lib/use-resource";

type UploadState = "uploading" | "rejected" | "uploaded" | "processing" | "processed" | "failed";

interface UploadItem {
  key: string;
  filename: string;
  state: UploadState;
  detail?: string;
  documentId?: string;
}

const UPLOAD_LABELS: Record<UploadState, string> = {
  uploading: "Uploading",
  rejected: "Rejected",
  uploaded: "Uploaded",
  processing: "Processing",
  processed: "Processed",
  failed: "Processing failed",
};

function statusTone(status: DocumentStatus | UploadState): "ok" | "danger" | "warning" | "neutral" | "accent" {
  if (status === "processed") return "ok";
  if (status === "failed" || status === "rejected") return "danger";
  if (status === "processing" || status === "uploading") return "accent";
  return "neutral";
}

export default function DocumentsPage() {
  const router = useRouter();
  const { user } = useAuth();
  const status = useSystemStatus();
  const formats = useResource((signal) => api.supportedFormats(signal));
  const documents = useResource((signal) => api.listDocuments(signal));
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [busyUpload, setBusyUpload] = useState(false);
  const [processAfterUpload, setProcessAfterUpload] = useState(true);
  const [accessLevel, setAccessLevel] = useState<AccessLevel>(user?.department ? "department" : "restricted");
  const [processing, setProcessing] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [pendingDelete, setPendingDelete] = useState<DocumentSummary | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const uploadCounter = useRef(0);

  const extensions = useMemo(() => (formats.data ?? []).map((f) => f.extension), [formats.data]);
  const docs = documents.data?.documents ?? [];
  const anyProcessing = docs.some((d) => d.status === "processing");

  useEffect(() => {
    if (!anyProcessing) return;
    const timer = window.setInterval(documents.reload, 4000);
    return () => window.clearInterval(timer);
  }, [anyProcessing, documents.reload]);

  function patchUpload(key: string, patch: Partial<UploadItem>) {
    setUploads((items) => items.map((item) => (item.key === key ? { ...item, ...patch } : item)));
  }

  async function processOne(documentId: string, uploadKey?: string): Promise<void> {
    if (processing.has(documentId)) return;
    setProcessing((set) => new Set(set).add(documentId));
    if (uploadKey) patchUpload(uploadKey, { state: "processing" });
    try {
      const result = await api.processDocument(documentId);
      if (uploadKey) {
        patchUpload(uploadKey, {
          state: "processed",
          detail: `${result.chunk_count} passages indexed${result.embedding_status === "unconfigured" ? " (lexical search only)" : ""}`,
        });
      }
    } catch (error) {
      if (uploadKey) patchUpload(uploadKey, { state: "failed", detail: errorMessage(error) });
      else setActionError(errorMessage(error));
    } finally {
      setProcessing((set) => {
        const next = new Set(set);
        next.delete(documentId);
        return next;
      });
      documents.reload();
    }
  }

  async function handleFiles(files: File[]) {
    if (busyUpload) return;
    setActionError(null);
    const maxBytes = status.data?.max_upload_bytes ?? null;
    const accepted: File[] = [];
    const batch: UploadItem[] = [];
    for (const file of files) {
      const key = `u${++uploadCounter.current}`;
      const ext = `.${file.name.split(".").pop()?.toLowerCase() ?? ""}`;
      if (extensions.length && !extensions.includes(ext)) {
        batch.push({ key, filename: file.name, state: "rejected", detail: `Unsupported file type. Supported: ${extensions.join(", ")}` });
      } else if (maxBytes && file.size > maxBytes) {
        batch.push({ key, filename: file.name, state: "rejected", detail: `File exceeds the ${formatBytes(maxBytes)} limit.` });
      } else if (file.size === 0) {
        batch.push({ key, filename: file.name, state: "rejected", detail: "The file is empty." });
      } else {
        batch.push({ key, filename: file.name, state: "uploading" });
        accepted.push(file);
      }
    }
    setUploads((items) => [...batch, ...items].slice(0, 30));
    if (!accepted.length) return;

    setBusyUpload(true);
    const keysByName = new Map<string, string[]>();
    for (const item of batch.filter((b) => b.state === "uploading")) {
      keysByName.set(item.filename, [...(keysByName.get(item.filename) ?? []), item.key]);
    }
    const takeKey = (name: string) => keysByName.get(name)?.shift();
    try {
      const result = await api.uploadDocuments(accepted, {
        access_level: accessLevel,
        department: accessLevel === "department" ? user?.department ?? null : null,
      });
      const toProcess: [string, string][] = [];
      for (const doc of result.uploaded) {
        const key = takeKey(doc.filename);
        if (!key) continue;
        patchUpload(key, { state: "uploaded", documentId: doc.id, detail: "Stored; not yet processed" });
        toProcess.push([doc.id, key]);
      }
      for (const failure of result.failed) {
        const key = takeKey(failure.filename);
        if (key) patchUpload(key, { state: "rejected", detail: failure.detail });
      }
      for (const keys of keysByName.values()) {
        for (const key of keys) patchUpload(key, { state: "uploaded", detail: "Result not matched to this file; check the library below." });
      }
      keysByName.clear();
      documents.reload();
      if (processAfterUpload) {
        for (const [docId, key] of toProcess) await processOne(docId, key);
      }
    } catch (error) {
      for (const keys of keysByName.values()) for (const key of keys) patchUpload(key, { state: "rejected", detail: errorMessage(error) });
    } finally {
      setBusyUpload(false);
    }
  }

  async function confirmDelete() {
    if (!pendingDelete) return;
    setDeleting(true);
    try {
      await api.deleteDocument(pendingDelete.id);
      setSelected((set) => {
        const next = new Set(set);
        next.delete(pendingDelete.id);
        return next;
      });
      setPendingDelete(null);
      documents.reload();
    } catch (error) {
      setActionError(errorMessage(error));
      setPendingDelete(null);
    } finally {
      setDeleting(false);
    }
  }

  async function startInvestigation() {
    if (creating || selected.size === 0) return;
    setCreating(true);
    try {
      const names = docs.filter((d) => selected.has(d.id)).map((d) => d.filename);
      const title = names.length === 1 ? `Review of ${names[0]}` : `Review of ${names.length} documents`;
      const created = await api.createInvestigation({ title, document_ids: Array.from(selected) });
      router.push(`/investigations/${created.id}`);
    } catch (error) {
      setActionError(errorMessage(error));
      setCreating(false);
    }
  }

  const allSelected = docs.length > 0 && docs.every((d) => selected.has(d.id));

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-8 py-8">
      <PageHeader
        title="Documents"
        description="Upload, process and inspect source documents. Only processed documents can be searched or cited."
        actions={
          <Button
            variant="primary"
            icon={<FolderSearch className="size-4" />}
            disabled={selected.size === 0}
            busy={creating}
            onClick={() => void startInvestigation()}
          >
            Investigate selected{selected.size ? ` (${selected.size})` : ""}
          </Button>
        }
      />

      <div className="grid gap-6 lg:grid-cols-[1fr_20rem]">
        <UploadZone
          extensions={extensions}
          maxBytes={status.data?.max_upload_bytes ?? null}
          disabled={busyUpload || formats.loading}
          onFiles={(files) => void handleFiles(files)}
        />
        <Panel title="Upload options">
          <div className="space-y-3 text-sm">
            <label className="block">
              <span className="text-muted">Visibility</span>
              <select
                value={accessLevel}
                onChange={(e) => setAccessLevel(e.target.value as AccessLevel)}
                className="mt-1 h-9 w-full rounded-md border border-line-strong bg-surface px-2"
              >
                <option value="restricted">Restricted — only me and administrators</option>
                {user?.department ? <option value="department">Department — {user.department}</option> : null}
                <option value="organization">Organization — all signed-in users</option>
              </select>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={processAfterUpload} onChange={(e) => setProcessAfterUpload(e.target.checked)} />
              Process immediately after upload
            </label>
          </div>
        </Panel>
      </div>

      {formats.error ? <Notice tone="error" title="Supported formats could not be loaded">{formats.error}</Notice> : null}
      {actionError ? (
        <Notice tone="error" onDismiss={() => setActionError(null)}>
          {actionError}
        </Notice>
      ) : null}

      {uploads.length ? (
        <Panel
          title="This session's uploads"
          actions={
            <button type="button" className="text-xs text-muted hover:text-ink" onClick={() => setUploads([])} disabled={busyUpload}>
              Clear
            </button>
          }
          bodyClassName="p-0"
        >
          <ul className="divide-y divide-line">
            {uploads.map((item) => (
              <li key={item.key} className="flex items-center justify-between gap-4 px-5 py-2.5 text-sm">
                <div className="min-w-0">
                  <p className="truncate font-medium">{item.filename}</p>
                  {item.detail ? <p className="truncate text-xs text-muted" title={item.detail}>{item.detail}</p> : null}
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {item.state === "uploading" || item.state === "processing" ? <Spinner label={UPLOAD_LABELS[item.state]} /> : <Tag tone={statusTone(item.state)}>{UPLOAD_LABELS[item.state]}</Tag>}
                  {item.state === "failed" && item.documentId ? (
                    <Button variant="ghost" className="h-7 px-2" onClick={() => void processOne(item.documentId!, item.key)}>
                      Retry
                    </Button>
                  ) : null}
                </div>
              </li>
            ))}
          </ul>
        </Panel>
      ) : null}

      <Panel
        title={`Library${documents.data ? ` · ${documents.data.total}` : ""}`}
        actions={
          <Button variant="ghost" className="h-7 px-2" icon={<RefreshCw className="size-3.5" />} onClick={documents.reload}>
            Refresh
          </Button>
        }
        bodyClassName="p-0"
      >
        {documents.loading && !documents.data ? (
          <div className="p-5">
            <Spinner label="Loading documents…" />
          </div>
        ) : documents.error ? (
          <div className="p-5">
            <Notice tone="error" title="Documents could not be loaded">{documents.error}</Notice>
          </div>
        ) : docs.length === 0 ? (
          <div className="p-5">
            <EmptyState title="No documents you can access">Upload a supported file to begin.</EmptyState>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-line text-left text-xs uppercase tracking-[0.05em] text-muted">
                  <th className="w-10 px-5 py-2.5">
                    <input
                      type="checkbox"
                      aria-label="Select all documents"
                      checked={allSelected}
                      onChange={() => setSelected(allSelected ? new Set() : new Set(docs.map((d) => d.id)))}
                    />
                  </th>
                  <th className="py-2.5 pr-4 font-medium">Document</th>
                  <th className="py-2.5 pr-4 font-medium">Status</th>
                  <th className="py-2.5 pr-4 text-right font-medium">Passages</th>
                  <th className="py-2.5 pr-4 font-medium">Visibility</th>
                  <th className="py-2.5 pr-4 font-medium">Uploaded</th>
                  <th className="py-2.5 pr-5 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {docs.map((doc) => {
                  const isBusy = processing.has(doc.id) || doc.status === "processing";
                  return (
                    <tr key={doc.id} className="align-top hover:bg-paper/70">
                      <td className="px-5 py-3">
                        <input
                          type="checkbox"
                          aria-label={`Select ${doc.filename}`}
                          checked={selected.has(doc.id)}
                          onChange={() =>
                            setSelected((set) => {
                              const next = new Set(set);
                              if (next.has(doc.id)) next.delete(doc.id);
                              else next.add(doc.id);
                              return next;
                            })
                          }
                        />
                      </td>
                      <td className="max-w-xs py-3 pr-4">
                        <Link href={`/documents/${doc.id}`} className="block truncate font-medium hover:underline">
                          {doc.filename}
                        </Link>
                        <p className="text-xs text-muted">
                          {(doc.document_format ?? "pdf").toUpperCase()} · {formatBytes(doc.file_size_bytes)}
                        </p>
                      </td>
                      <td className="py-3 pr-4">
                        <div className="flex flex-wrap items-center gap-1.5">
                          {isBusy ? <Spinner label="Processing" /> : <Tag tone={statusTone(doc.status)}>{STATUS_LABELS[doc.status]}</Tag>}
                          {doc.requires_reprocessing && doc.status === "processed" ? <Tag tone="warning">Needs reprocessing</Tag> : null}
                        </div>
                        {doc.status === "failed" && doc.processing_error ? (
                          <p className="mt-1 max-w-xs text-xs text-danger">{doc.processing_error}</p>
                        ) : null}
                      </td>
                      <td className="tabular py-3 pr-4 text-right">{doc.chunk_count}</td>
                      <td className="py-3 pr-4 text-xs">
                        <span>{ACCESS_LABELS[doc.access_level] ?? doc.access_level}</span>
                        {doc.department ? <span className="text-muted"> · {doc.department}</span> : null}
                        <p className="text-muted">{doc.owner_username ? `Owner ${doc.owner_username}` : "No owner (legacy)"}</p>
                      </td>
                      <td className="py-3 pr-4 text-xs text-muted">{formatDateTime(doc.created_at)}</td>
                      <td className="py-3 pr-5">
                        <div className="flex justify-end gap-1">
                          {doc.status !== "processed" || doc.requires_reprocessing ? (
                            <Button
                              variant="secondary"
                              className="h-7 px-2 text-xs"
                              disabled={isBusy}
                              onClick={() => void processOne(doc.id)}
                            >
                              {doc.status === "failed" ? "Retry" : doc.requires_reprocessing ? "Reprocess" : "Process"}
                            </Button>
                          ) : null}
                          {doc.can_manage ? (
                            <Button
                              variant="ghost"
                              className="h-7 px-2"
                              aria-label={`Delete ${doc.filename}`}
                              disabled={isBusy}
                              onClick={() => setPendingDelete(doc)}
                            >
                              <Trash2 className="size-3.5" />
                            </Button>
                          ) : null}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <ConfirmDialog
        open={pendingDelete !== null}
        title="Delete document?"
        confirmLabel="Delete document"
        busy={deleting}
        onCancel={() => setPendingDelete(null)}
        onConfirm={() => void confirmDelete()}
      >
        <p>
          <span className="font-medium text-ink">{pendingDelete?.filename}</span> and its indexed passages will be removed. Answers and
          findings that cited it keep their stored excerpts and are marked as referring to a deleted document.
        </p>
      </ConfirmDialog>
    </div>
  );
}
