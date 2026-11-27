import type { Availability, DocumentStatus, FindingSeverity, FindingStatus, ReviewStatus } from "./types";

export const CATEGORY_LABELS: Record<string, string> = {
  logical_inconsistency: "Logical inconsistency",
  conflicting_statements: "Conflicting statements",
  contractual_discrepancy: "Contractual discrepancy",
  missing_evidence: "Missing supporting evidence",
  approval_ambiguity: "Approval ambiguity",
  regulatory_review_indicator: "Regulatory review indicator",
  date_conflict: "Conflicting dates",
  amount_conflict: "Conflicting amounts",
  operational_anomaly: "Operational anomaly",
  financial_anomaly: "Financial anomaly",
};

export const SEVERITY_ORDER: FindingSeverity[] = ["critical", "high", "medium", "low"];

export const SEVERITY_LABELS: Record<FindingSeverity, string> = {
  critical: "Critical",
  high: "High",
  medium: "Medium",
  low: "Low",
};

export const FINDING_STATUS_LABELS: Record<FindingStatus, string> = {
  confirmed_contradiction: "Confirmed contradiction",
  potential_risk: "Potential risk",
  inference: "Inference",
  evidence_gap: "Evidence gap",
};

export const FINDING_STATUS_HELP: Record<FindingStatus, string> = {
  confirmed_contradiction: "Two verified passages state incompatible facts.",
  potential_risk: "The evidence suggests a risk but does not prove it.",
  inference: "An interpretation that goes beyond what the passages literally state.",
  evidence_gap: "Something referenced in the documents was not found in the analysed passages. Absence is not proof.",
};

export const REVIEW_LABELS: Record<ReviewStatus, string> = {
  open: "Open",
  acknowledged: "Acknowledged",
  dismissed: "Dismissed",
};

export const AVAILABILITY_LABELS: Record<Availability, string> = {
  current: "Current",
  document_reprocessed: "Historical excerpt — document reprocessed",
  document_deleted: "Historical excerpt — document deleted",
  access_restricted: "Restricted — you no longer have access",
};

export const STATUS_LABELS: Record<DocumentStatus, string> = {
  uploaded: "Uploaded — not processed",
  processing: "Processing",
  processed: "Processed",
  failed: "Failed",
};

export const ANSWER_STATUS_LABELS: Record<string, string> = {
  answered: "Answered",
  partially_answered: "Partially answered",
  conflicting_evidence: "Conflicting evidence",
  insufficient_evidence: "Insufficient evidence",
};

export const ACCESS_LABELS: Record<string, string> = {
  organization: "Organization",
  department: "Department",
  restricted: "Restricted",
};

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

const dateTimeFormat = new Intl.DateTimeFormat(undefined, {
  year: "numeric",
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

export function formatDateTime(value: string | null | undefined): string {
  if (!value) return "—";
  // SQLite returns UTC timestamps without an offset; JavaScript would read them as local time.
  const hasZone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(value);
  const date = new Date(hasZone ? value : `${value.replace(" ", "T")}Z`);
  return Number.isNaN(date.getTime()) ? value : dateTimeFormat.format(date);
}

export function shortHash(value: string | null | undefined, length = 12): string {
  return value ? value.slice(0, length) : "—";
}

export function formatLabel(value: string | null | undefined): string {
  if (!value) return "—";
  return value.toUpperCase();
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return "An unexpected error occurred.";
}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
