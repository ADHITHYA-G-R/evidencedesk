"use client";

import { Plus } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { DocumentPicker } from "@/components/document-picker";
import { Button, EmptyState, Notice, PageHeader, Panel, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { errorMessage, formatDateTime } from "@/lib/format";
import { useResource } from "@/lib/use-resource";

export default function InvestigationsPage() {
  const router = useRouter();
  const investigations = useResource((signal) => api.listInvestigations(signal));
  const documents = useResource((signal) => api.listDocuments(signal));
  const [showForm, setShowForm] = useState(false);
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [scope, setScope] = useState<Set<string>>(new Set());
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function create(event: FormEvent) {
    event.preventDefault();
    if (saving || !title.trim()) return;
    setSaving(true);
    setError(null);
    try {
      const created = await api.createInvestigation({
        title: title.trim(),
        description: description.trim() || null,
        document_ids: Array.from(scope),
      });
      router.push(`/investigations/${created.id}`);
    } catch (err) {
      setError(errorMessage(err));
      setSaving(false);
    }
  }

  const list = investigations.data?.investigations ?? [];

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-8 py-8">
      <PageHeader
        title="Investigations"
        description="Each investigation keeps its questions, grounded answers, analysis runs and findings with the exact evidence cited."
        actions={
          <Button variant="primary" icon={<Plus className="size-4" />} onClick={() => setShowForm((v) => !v)}>
            New investigation
          </Button>
        }
      />

      {showForm ? (
        <Panel title="New investigation">
          <form onSubmit={create} className="grid gap-5 lg:grid-cols-2">
            <div className="space-y-4">
              {error ? <Notice tone="error">{error}</Notice> : null}
              <label className="block text-sm">
                <span className="font-medium">Title</span>
                <input
                  required
                  maxLength={200}
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="mt-1.5 h-9 w-full rounded-md border border-line-strong px-3"
                />
              </label>
              <label className="block text-sm">
                <span className="font-medium">Description</span>
                <textarea
                  maxLength={4000}
                  rows={4}
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-line-strong px-3 py-2"
                />
              </label>
              <div className="flex gap-2">
                <Button type="submit" variant="primary" busy={saving} disabled={!title.trim()}>
                  Create
                </Button>
                <Button onClick={() => setShowForm(false)} disabled={saving}>
                  Cancel
                </Button>
              </div>
            </div>
            <div className="text-sm">
              <p className="font-medium">Documents in scope</p>
              <p className="mb-2 mt-0.5 text-xs text-muted">
                Leave empty to search every processed document you can access. Only processed documents can be selected.
              </p>
              {documents.loading && !documents.data ? (
                <Spinner label="Loading documents…" />
              ) : documents.error ? (
                <Notice tone="error">{documents.error}</Notice>
              ) : (
                <DocumentPicker documents={documents.data?.documents ?? []} selected={scope} onChange={setScope} disabled={saving} />
              )}
            </div>
          </form>
        </Panel>
      ) : null}

      <Panel title={`Your investigations${investigations.data ? ` · ${investigations.data.total}` : ""}`} bodyClassName="p-0">
        {investigations.loading && !investigations.data ? (
          <div className="p-5"><Spinner label="Loading investigations…" /></div>
        ) : investigations.error ? (
          <div className="p-5"><Notice tone="error">{investigations.error}</Notice></div>
        ) : list.length === 0 ? (
          <div className="p-5">
            <EmptyState title="No investigations yet">Create one to start asking grounded questions.</EmptyState>
          </div>
        ) : (
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-line text-left text-xs uppercase tracking-[0.05em] text-muted">
                <th className="px-5 py-2.5 font-medium">Title</th>
                <th className="py-2.5 pr-4 font-medium">Scope</th>
                <th className="py-2.5 pr-4 text-right font-medium">Entries</th>
                <th className="py-2.5 pr-4 text-right font-medium">Open / findings</th>
                <th className="py-2.5 pr-5 font-medium">Updated</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {list.map((inv) => (
                <tr key={inv.id} className="hover:bg-paper/70">
                  <td className="max-w-md px-5 py-3">
                    <Link href={`/investigations/${inv.id}`} className="font-medium hover:underline">
                      {inv.title}
                    </Link>
                    {inv.description ? <p className="truncate text-xs text-muted">{inv.description}</p> : null}
                  </td>
                  <td className="py-3 pr-4 text-xs text-muted">
                    {inv.scope_document_ids.length ? `${inv.scope_document_ids.length} document(s)` : "All accessible"}
                  </td>
                  <td className="tabular py-3 pr-4 text-right">{inv.entry_count}</td>
                  <td className="tabular py-3 pr-4 text-right">
                    {inv.open_finding_count} / {inv.finding_count}
                  </td>
                  <td className="py-3 pr-5 text-xs text-muted">{formatDateTime(inv.updated_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Panel>
    </div>
  );
}
