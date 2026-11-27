"use client";

import type { DocumentSummary } from "@/lib/types";

import { Tag } from "./ui";

export function DocumentPicker({
  documents,
  selected,
  onChange,
  disabled,
}: {
  documents: DocumentSummary[];
  selected: Set<string>;
  onChange: (next: Set<string>) => void;
  disabled?: boolean;
}) {
  if (documents.length === 0) {
    return <p className="text-sm text-muted">No documents available to you.</p>;
  }
  return (
    <ul className="max-h-72 divide-y divide-line overflow-auto rounded-md border border-line">
      {documents.map((doc) => {
        const usable = doc.status === "processed" && !doc.requires_reprocessing;
        return (
          <li key={doc.id}>
            <label className="flex cursor-pointer items-center gap-3 px-3 py-2 text-sm hover:bg-paper">
              <input
                type="checkbox"
                disabled={disabled || (!usable && !selected.has(doc.id))}
                checked={selected.has(doc.id)}
                onChange={() => {
                  const next = new Set(selected);
                  if (next.has(doc.id)) next.delete(doc.id);
                  else next.add(doc.id);
                  onChange(next);
                }}
              />
              <span className="min-w-0 flex-1 truncate">{doc.filename}</span>
              <span className="shrink-0 text-xs uppercase text-muted">{doc.document_format ?? "pdf"}</span>
              {!usable ? <Tag tone="warning">{doc.requires_reprocessing ? "Needs reprocessing" : doc.status}</Tag> : null}
            </label>
          </li>
        );
      })}
    </ul>
  );
}
