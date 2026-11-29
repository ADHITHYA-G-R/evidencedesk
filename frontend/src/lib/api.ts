import type {
  AccessLevel,
  BatchUploadResponse,
  CreateUserRequest,
  CurrentUser,
  DocumentEvidence,
  DocumentListResponse,
  DocumentProcessResponse,
  DocumentSummary,
  Finding,
  FindingList,
  InvestigationDetail,
  InvestigationList,
  InvestigationReport,
  LLMModelList,
  LoginResponse,
  Overview,
  ReviewStatus,
  SupportedFormat,
  SystemStatus,
  UpdateUserRequest,
  UserResponse,
} from "./types";

export const API_BASE_URL = (process.env.NEXT_PUBLIC_EVIDENCEDESK_API_URL || "http://127.0.0.1:8000").replace(
  /\/+$/,
  "",
);

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }

  get isUnavailableProvider(): boolean {
    return this.status === 503;
  }
}

let accessToken: string | null = null;
let unauthorizedHandler: (() => void) | null = null;

export function setAccessToken(token: string | null): void {
  accessToken = token;
}

export function onUnauthorized(handler: (() => void) | null): void {
  unauthorizedHandler = handler;
}

function describeDetail(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) {
          const loc = Array.isArray((item as { loc?: unknown[] }).loc)
            ? (item as { loc: unknown[] }).loc.filter((p) => p !== "body").join(".")
            : "";
          return loc ? `${loc}: ${String((item as { msg: unknown }).msg)}` : String((item as { msg: unknown }).msg);
        }
        return null;
      })
      .filter(Boolean);
    if (parts.length) return parts.join("; ");
  }
  if (status === 0) return "The EvidenceDesk server could not be reached.";
  return `Request failed (HTTP ${status}).`;
}

interface RequestOptions {
  method?: string;
  body?: unknown;
  form?: FormData;
  signal?: AbortSignal;
  query?: Record<string, string | number | undefined | null>;
  raw?: boolean;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const url = new URL(`${API_BASE_URL}${path}`);
  for (const [key, value] of Object.entries(options.query ?? {})) {
    if (value !== undefined && value !== null && value !== "") url.searchParams.set(key, String(value));
  }
  const headers: Record<string, string> = { Accept: "application/json" };
  if (accessToken) headers.Authorization = `Bearer ${accessToken}`;
  let body: BodyInit | undefined;
  if (options.form) {
    body = options.form;
  } else if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.body);
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method: options.method ?? "GET",
      headers,
      body,
      signal: options.signal,
      cache: "no-store",
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, describeDetail(null, 0));
  }

  if (!response.ok) {
    let detail: unknown = null;
    try {
      detail = (await response.json())?.detail;
    } catch {
      detail = null;
    }
    if (response.status === 401 && accessToken && unauthorizedHandler) unauthorizedHandler();
    throw new ApiError(response.status, describeDetail(detail, response.status));
  }
  if (options.raw) return response as unknown as T;
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  login: (username: string, password: string) =>
    request<LoginResponse>("/auth/login", { method: "POST", body: { username, password } }),
  logout: () => request<void>("/auth/logout", { method: "POST" }),
  me: (signal?: AbortSignal) => request<CurrentUser>("/auth/me", { signal }),

  listUsers: (signal?: AbortSignal) => request<UserResponse[]>("/users", { signal }),
  createUser: (payload: CreateUserRequest) => request<UserResponse>("/users", { method: "POST", body: payload }),
  updateUser: (id: string, payload: UpdateUserRequest) =>
    request<UserResponse>(`/users/${encodeURIComponent(id)}`, { method: "PATCH", body: payload }),

  systemStatus: (signal?: AbortSignal) => request<SystemStatus>("/system/status", { signal }),
  llmModels: (signal?: AbortSignal) => request<LLMModelList>("/system/llm/models", { signal }),
  overview: (signal?: AbortSignal) => request<Overview>("/system/overview", { signal }),

  supportedFormats: (signal?: AbortSignal) => request<SupportedFormat[]>("/documents/formats", { signal }),
  listDocuments: (signal?: AbortSignal) => request<DocumentListResponse>("/documents", { signal }),
  getDocument: (id: string, signal?: AbortSignal) =>
    request<DocumentSummary>(`/documents/${encodeURIComponent(id)}`, { signal }),
  uploadDocuments: (files: File[], access?: { access_level?: AccessLevel; department?: string | null }) => {
    const form = new FormData();
    for (const file of files) form.append("files", file, file.name);
    if (access?.access_level) form.append("access_level", access.access_level);
    if (access?.department) form.append("department", access.department);
    return request<BatchUploadResponse>("/documents/batch", { method: "POST", form });
  },
  processDocument: (id: string, signal?: AbortSignal) =>
    request<DocumentProcessResponse>(`/documents/${encodeURIComponent(id)}/process`, { method: "POST", signal }),
  documentEvidence: (id: string, signal?: AbortSignal) =>
    request<DocumentEvidence>(`/documents/${encodeURIComponent(id)}/evidence`, { signal }),
  updateDocumentAccess: (id: string, access_level: AccessLevel, department: string | null) =>
    request<DocumentSummary>(`/documents/${encodeURIComponent(id)}/access`, {
      method: "PATCH",
      body: { access_level, department },
    }),
  deleteDocument: (id: string) =>
    request<{ document_id: string; deleted: boolean }>(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),

  listInvestigations: (signal?: AbortSignal) => request<InvestigationList>("/investigations", { signal }),
  createInvestigation: (payload: { title: string; description?: string | null; document_ids?: string[] }) =>
    request<InvestigationDetail>("/investigations", { method: "POST", body: payload }),
  getInvestigation: (id: string, signal?: AbortSignal) =>
    request<InvestigationDetail>(`/investigations/${encodeURIComponent(id)}`, { signal }),
  updateInvestigation: (
    id: string,
    payload: { title?: string; description?: string | null; document_ids?: string[] },
  ) => request<InvestigationDetail>(`/investigations/${encodeURIComponent(id)}`, { method: "PATCH", body: payload }),
  deleteInvestigation: (id: string) =>
    request<void>(`/investigations/${encodeURIComponent(id)}`, { method: "DELETE" }),
  askQuestion: (id: string, question: string, signal?: AbortSignal) =>
    request<InvestigationDetail>(`/investigations/${encodeURIComponent(id)}/questions`, {
      method: "POST",
      body: { question },
      signal,
    }),
  analyze: (id: string, focus: string | null, signal?: AbortSignal) =>
    request<InvestigationDetail>(`/investigations/${encodeURIComponent(id)}/analyze`, {
      method: "POST",
      body: { focus: focus || null },
      signal,
    }),
  reviewFinding: (investigationId: string, findingId: string, review_status: ReviewStatus, review_note?: string) =>
    request<Finding>(
      `/investigations/${encodeURIComponent(investigationId)}/findings/${encodeURIComponent(findingId)}`,
      { method: "PATCH", body: { review_status, review_note: review_note || null } },
    ),
  listFindings: (
    filters: { severity?: string; category?: string; review_status?: string; finding_status?: string },
    signal?: AbortSignal,
  ) => request<FindingList>("/findings", { query: filters, signal }),
  report: (id: string, signal?: AbortSignal) =>
    request<InvestigationReport>(`/investigations/${encodeURIComponent(id)}/report`, { signal }),
  reportMarkdown: async (id: string): Promise<{ blob: Blob; filename: string }> => {
    const response = await request<Response>(`/investigations/${encodeURIComponent(id)}/report.md`, { raw: true });
    const disposition = response.headers.get("Content-Disposition") ?? "";
    const match = /filename="?([^";]+)"?/i.exec(disposition);
    return { blob: await response.blob(), filename: match?.[1] ?? "evidencedesk-report.md" };
  },
};
