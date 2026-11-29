"use client";

import { RefreshCw, ShieldCheck, UserPlus } from "lucide-react";
import { useState, type FormEvent } from "react";

import { Button, KeyValue, Notice, PageHeader, Panel, Spinner, Tag } from "@/components/ui";
import { API_BASE_URL, api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { errorMessage, formatBytes, formatDateTime } from "@/lib/format";
import { useSystemStatus } from "@/lib/system-status";
import type { LLMModelList, ProviderStatus, Role, SystemStatus, UserResponse } from "@/lib/types";
import { useResource } from "@/lib/use-resource";

function ProviderValue({ status }: { status: ProviderStatus }) {
  if (!status.configured) {
    return (
      <span className="flex flex-wrap items-center gap-2">
        <Tag tone="warning">Not configured</Tag>
        {status.error ? <span className="text-xs text-danger">{status.error}</span> : null}
      </span>
    );
  }
  return (
    <span className="flex flex-wrap items-center gap-2">
      <Tag tone="neutral" title="Settings are present. This does not confirm that the provider is reachable or the credentials work.">
        Configured
      </Tag>
      <span>{status.provider}</span>
      {status.model ? <span className="text-muted">· {status.model}</span> : null}
      {status.endpoint_scope ? (
        <Tag tone={status.endpoint_scope === "remote" ? "warning" : "neutral"}>
          {status.endpoint_scope === "remote" ? "Remote endpoint" : "Local endpoint"}
        </Tag>
      ) : null}
    </span>
  );
}

function retrievalLabel(data: SystemStatus): string {
  if (data.retrieval_mode !== "hybrid") return "Lexical only (BM25)";
  const coverage = data.embedding_coverage;
  if (!coverage) return "Hybrid (lexical + semantic)";
  return `Hybrid (lexical + semantic) · ${coverage.embedded_documents} of ${coverage.searchable_documents} documents embedded`;
}

function ModelAccessCheck() {
  const [result, setResult] = useState<LLMModelList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  async function check() {
    setChecking(true);
    setError(null);
    try {
      setResult(await api.llmModels());
    } catch (err) {
      setResult(null);
      setError(errorMessage(err));
    } finally {
      setChecking(false);
    }
  }

  return (
    <div className="mt-4 border-t border-line pt-4 text-sm">
      <div className="flex flex-wrap items-center gap-3">
        <Button className="h-8 text-xs" icon={<ShieldCheck className="size-4" />} busy={checking} onClick={() => void check()}>
          Check model access
        </Button>
        <span className="text-xs text-muted">Lists the models this API key can use. No documents are sent and no tokens are billed.</span>
      </div>
      {error ? <div className="mt-3"><Notice tone="error">{error}</Notice></div> : null}
      {result ? (
        <div className="mt-3 space-y-2">
          {result.configured_model_available === false ? (
            <Notice tone="error">
              The configured model “{result.configured_model}” is not available to this key. Choose one of the models below and set LLM_MODEL.
            </Notice>
          ) : result.configured_model_available ? (
            <Notice tone="success">The configured model “{result.configured_model}” is available to this key.</Notice>
          ) : (
            <Notice>LLM_MODEL is not set. Choose one of the models below.</Notice>
          )}
          <ul className="divide-y divide-line rounded-md border border-line">
            {result.models.map((model) => (
              <li key={model.id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                <span>
                  <span className="font-mono text-xs">{model.id}</span>
                  {model.display_name ? <span className="ml-2 text-muted">{model.display_name}</span> : null}
                </span>
                <span className="flex items-center gap-2 text-xs text-muted">
                  {model.structured_outputs ? <Tag tone="neutral">Structured outputs</Tag> : null}
                  {model.selected ? <Tag tone="ok">Selected</Tag> : null}
                </span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

function UserRow({ user, self, onSaved }: { user: UserResponse; self: boolean; onSaved: (u: UserResponse) => void }) {
  const [role, setRole] = useState<Role>(user.role);
  const [department, setDepartment] = useState(user.department ?? "");
  const [active, setActive] = useState(user.is_active);
  const [password, setPassword] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dirty = role !== user.role || department !== (user.department ?? "") || active !== user.is_active || password.length > 0;

  async function save() {
    setSaving(true);
    setError(null);
    try {
      const updated = await api.updateUser(user.id, {
        role,
        department: department.trim() || null,
        is_active: active,
        ...(password ? { password } : {}),
      });
      setPassword("");
      onSaved(updated);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  const input = "h-8 rounded-md border border-line-strong bg-surface px-2 text-sm disabled:bg-paper";
  return (
    <tr className="align-top">
      <td className="px-5 py-3">
        <p className="font-medium">{user.username}</p>
        <p className="text-xs text-muted">{user.display_name ?? "—"} · last sign-in {formatDateTime(user.last_login_at)}</p>
        {error ? <p className="mt-1 text-xs text-danger">{error}</p> : null}
      </td>
      <td className="py-3 pr-3">
        <select aria-label={`Role for ${user.username}`} value={role} disabled={self} onChange={(e) => setRole(e.target.value as Role)} className={input}>
          <option value="analyst">Analyst</option>
          <option value="admin">Administrator</option>
        </select>
      </td>
      <td className="py-3 pr-3">
        <input aria-label={`Department for ${user.username}`} value={department} onChange={(e) => setDepartment(e.target.value)} className={`${input} w-36`} />
      </td>
      <td className="py-3 pr-3">
        <label className="flex items-center gap-1.5 text-xs">
          <input type="checkbox" checked={active} disabled={self} onChange={(e) => setActive(e.target.checked)} /> Active
        </label>
      </td>
      <td className="py-3 pr-3">
        <input
          aria-label={`New password for ${user.username}`}
          type="password"
          autoComplete="new-password"
          placeholder="Reset password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          className={`${input} w-36`}
        />
      </td>
      <td className="py-3 pr-5 text-right">
        <Button className="h-8 text-xs" disabled={!dirty || (password.length > 0 && password.length < 10)} busy={saving} onClick={() => void save()}>
          Save
        </Button>
      </td>
    </tr>
  );
}

function UserAdministration() {
  const { user: me } = useAuth();
  const users = useResource((signal) => api.listUsers(signal));
  const [form, setForm] = useState({ username: "", display_name: "", password: "", role: "analyst" as Role, department: "" });
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<string | null>(null);

  async function create(event: FormEvent) {
    event.preventDefault();
    if (creating) return;
    setCreating(true);
    setError(null);
    setCreated(null);
    try {
      const user = await api.createUser({
        username: form.username.trim().toLowerCase(),
        password: form.password,
        role: form.role,
        department: form.department.trim() || null,
        display_name: form.display_name.trim() || null,
      });
      setCreated(user.username);
      setForm({ username: "", display_name: "", password: "", role: "analyst", department: "" });
      users.reload();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setCreating(false);
    }
  }

  const input = "mt-1 h-9 w-full rounded-md border border-line-strong bg-surface px-2 text-sm";
  return (
    <Panel title="Users" bodyClassName="p-0">
      <form onSubmit={create} className="grid gap-3 border-b border-line px-5 py-4 text-sm sm:grid-cols-6">
        <label className="sm:col-span-1">
          <span className="text-muted">Username</span>
          <input required value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} className={input} />
        </label>
        <label className="sm:col-span-1">
          <span className="text-muted">Display name</span>
          <input value={form.display_name} onChange={(e) => setForm({ ...form, display_name: e.target.value })} className={input} />
        </label>
        <label className="sm:col-span-1">
          <span className="text-muted">Password (≥ 10)</span>
          <input
            required
            type="password"
            autoComplete="new-password"
            minLength={10}
            value={form.password}
            onChange={(e) => setForm({ ...form, password: e.target.value })}
            className={input}
          />
        </label>
        <label className="sm:col-span-1">
          <span className="text-muted">Role</span>
          <select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as Role })} className={input}>
            <option value="analyst">Analyst</option>
            <option value="admin">Administrator</option>
          </select>
        </label>
        <label className="sm:col-span-1">
          <span className="text-muted">Department</span>
          <input value={form.department} onChange={(e) => setForm({ ...form, department: e.target.value })} className={input} />
        </label>
        <div className="flex items-end sm:col-span-1">
          <Button type="submit" variant="primary" icon={<UserPlus className="size-4" />} busy={creating} disabled={!form.username || form.password.length < 10} className="w-full">
            Add user
          </Button>
        </div>
        {error ? <div className="sm:col-span-6"><Notice tone="error">{error}</Notice></div> : null}
        {created ? <div className="sm:col-span-6"><Notice tone="success">User {created} created.</Notice></div> : null}
      </form>
      {users.loading && !users.data ? (
        <div className="p-5"><Spinner label="Loading users…" /></div>
      ) : users.error ? (
        <div className="p-5"><Notice tone="error">{users.error}</Notice></div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-line text-left text-xs uppercase tracking-[0.05em] text-muted">
                <th className="px-5 py-2.5 font-medium">User</th>
                <th className="py-2.5 pr-3 font-medium">Role</th>
                <th className="py-2.5 pr-3 font-medium">Department</th>
                <th className="py-2.5 pr-3 font-medium">Status</th>
                <th className="py-2.5 pr-3 font-medium">Password</th>
                <th className="py-2.5 pr-5" />
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {(users.data ?? []).map((u) => (
                <UserRow
                  key={`${u.id}-${u.role}-${u.department}-${u.is_active}`}
                  user={u}
                  self={u.id === me?.id}
                  onSaved={(updated) => users.setData((users.data ?? []).map((x) => (x.id === updated.id ? updated : x)))}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

export default function SettingsPage() {
  const { user } = useAuth();
  const status = useSystemStatus();
  const data = status.data;

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-8 py-8">
      <PageHeader
        title="Settings & system status"
        description="Configuration is read from the server environment. Secrets are never displayed."
        actions={
          <Button variant="ghost" icon={<RefreshCw className="size-4" />} onClick={status.reload}>
            Refresh
          </Button>
        }
      />
      {status.loading && !data ? <Spinner label="Loading status…" /> : null}
      {status.error ? <Notice tone="error" title="Status unavailable">{status.error}</Notice> : null}
      {data ? (
        <div className="grid gap-6 lg:grid-cols-2">
          <Panel title="Service">
            <KeyValue
              items={[
                ["Application", `${data.app_name} ${data.app_version}`],
                ["API endpoint", <span key="api" className="font-mono text-xs">{API_BASE_URL}</span>],
                ["Database", data.database_ok ? <Tag key="db" tone="ok">Reachable</Tag> : <Tag key="db" tone="danger">Unavailable</Tag>],
                ["Schema revision", <span key="rev" className="font-mono text-xs">{data.schema_revision ?? "unknown"}</span>],
                ["Authentication", "Server-issued bearer sessions"],
                ["Server time", formatDateTime(data.server_time)],
              ]}
            />
          </Panel>
          <Panel title="Model providers">
            <KeyValue
              items={[
                ["Language model", <ProviderValue key="llm" status={data.llm} />],
                ["Embeddings", <ProviderValue key="emb" status={data.embeddings} />],
                ["Retrieval mode", retrievalLabel(data)],
              ]}
            />
            <p className="mt-3 text-xs text-muted">
              “Configured” means the server has the required settings; it is not a connectivity test. A provider that is unreachable or
              rejects its credentials is reported when a question or analysis runs
              {user?.role === "admin" && data.llm.provider === "anthropic" ? ", or by the model access check below." : "."}
            </p>
            {data.embeddings.configured && data.retrieval_mode !== "hybrid" ? (
              <p className="mt-3 text-xs text-medium">
                An embedding model is configured but no document has stored vectors yet, so search is lexical only. Run{" "}
                <span className="font-mono">python -m app.cli embed-missing</span> from the backend folder, or re-process documents.
              </p>
            ) : null}
            {data.llm.endpoint_scope === "remote" ? (
              <p className="mt-3 text-xs text-medium">
                The language model endpoint is remote: retrieved passages are sent to that provider when questions are asked or analyses run.
              </p>
            ) : null}
            {user?.role === "admin" && data.llm.provider === "anthropic" ? <ModelAccessCheck /> : null}
          </Panel>
          <Panel title="Supported formats">
            <ul className="space-y-1 text-sm">
              {data.supported_formats.map((f) => (
                <li key={f.extension} className="flex justify-between">
                  <span>{f.label}</span>
                  <span className="font-mono text-xs text-muted">{f.extension}</span>
                </li>
              ))}
            </ul>
            <p className="mt-3 text-xs text-muted">
              Maximum upload size {formatBytes(data.max_upload_bytes)}. PowerPoint, legacy Office formats, e-mail and scanned images (OCR) are not
              supported yet.
            </p>
            <p className="mt-2 text-xs text-muted">
              PDFs are read from their embedded text layer. Tables drawn with ruling lines are also rendered cell by cell and cited by page;
              tables without ruling lines remain plain page text.
            </p>
          </Panel>
          <Panel title="Analysis limits">
            <KeyValue
              items={[
                ["Search probes", data.investigation_limits.max_queries ?? "—"],
                ["Passages per run", data.investigation_limits.max_passages ?? "—"],
                ["Findings per run", data.investigation_limits.max_findings ?? "—"],
                ["Model output tokens", data.investigation_limits.max_output_tokens ?? "—"],
              ]}
            />
          </Panel>
        </div>
      ) : null}
      {user?.role === "admin" ? <UserAdministration /> : null}
    </div>
  );
}
