// Mirrors the FastAPI response/request schemas in backend/app/schemas/.

export type DocumentStatus = "uploaded" | "processing" | "processed" | "failed";
export type AccessLevel = "organization" | "department" | "restricted";
export type Role = "admin" | "analyst";

export interface UserResponse {
  id: string;
  username: string;
  display_name: string | null;
  role: Role;
  department: string | null;
  is_active: boolean;
  created_at: string | null;
  last_login_at: string | null;
}

export interface LoginResponse {
  access_token: string;
  token_type: "bearer";
  expires_at: string;
  user: UserResponse;
}

export interface CurrentUser {
  id: string | null;
  username: string;
  display_name: string | null;
  role: Role;
  department: string | null;
}

export interface CreateUserRequest {
  username: string;
  password: string;
  role: Role;
  department?: string | null;
  display_name?: string | null;
}

export interface UpdateUserRequest {
  role?: Role;
  department?: string | null;
  display_name?: string | null;
  is_active?: boolean;
  password?: string;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  sha256: string;
  file_size_bytes: number;
  total_pages: number | null;
  total_blocks: number | null;
  status: DocumentStatus;
  provenance_status: string;
  requires_reprocessing: boolean;
  document_format: string | null;
  mime_type: string | null;
  extractor_name: string | null;
  extractor_version: string | null;
  chunker_version: string | null;
  provenance_version: string | null;
  block_count: number;
  chunk_count: number;
  embedding_count: number;
  processing_error: string | null;
  access_level: AccessLevel;
  department: string | null;
  owner_user_id: string | null;
  owner_username: string | null;
  can_manage: boolean;
  created_at: string;
  updated_at: string;
}

export interface DocumentListResponse {
  total: number;
  documents: DocumentSummary[];
}

export interface BatchUploadResponse {
  uploaded: DocumentSummary[];
  failed: { filename: string; detail: string }[];
}

export interface SupportedFormat {
  extension: string;
  label: string;
  mime_type: string;
}

export interface DocumentProcessResponse {
  document_id: string;
  filename: string;
  status: DocumentStatus;
  total_pages: number | null;
  total_blocks: number;
  chunk_count: number;
  document_format: string | null;
  extractor_name: string | null;
  extractor_version: string | null;
  embedding_status: string;
  embedded_chunk_count: number;
  embedding_error: string | null;
  updated_at: string;
}

export type Locator = Record<string, unknown>;
export type Section = { heading_path?: string[] } & Record<string, unknown>;

export interface EvidenceBlock {
  block_id: string;
  block_index: number;
  unit: string;
  locator_schema_version: number;
  locator: Locator;
  section: Section | null;
  content_type: string;
  location_label: string | null;
  has_text: boolean;
  text_sha256: string;
  text: string;
}

export interface EvidenceChunk {
  chunk_id: string;
  chunk_index: number;
  source_block_id: string | null;
  block_index: number | null;
  char_start: number | null;
  char_end: number | null;
  page_number: number | null;
  locator: Locator | null;
  location_label: string | null;
  section: Section | null;
  content_type: string | null;
  token_count: number;
  text: string;
  provenance_verified: boolean;
}

export interface DocumentEvidence {
  document_id: string;
  filename: string;
  status: DocumentStatus;
  provenance_status: string;
  requires_reprocessing: boolean;
  document_format: string | null;
  sha256: string | null;
  blocks: EvidenceBlock[];
  chunks: EvidenceChunk[];
}

export type Availability = "current" | "document_reprocessed" | "document_deleted" | "access_restricted";

export interface EvidenceSnapshot {
  id: string;
  role: "citation" | "supporting" | "contradicting" | "qualifying";
  evidence_label: string;
  availability: Availability;
  redacted: boolean;
  document_id: string;
  document_filename: string | null;
  document_sha256: string | null;
  document_format: string | null;
  processing_signature: string | null;
  chunk_id: string | null;
  block_index: number | null;
  char_start: number | null;
  char_end: number | null;
  locator: Locator | null;
  location_label: string | null;
  section: Section | null;
  content_type: string | null;
  excerpt: string | null;
  quote: string | null;
  quote_status: string | null;
  created_at: string;
}

/** Token metadata from the model provider; never contains prompts or document text. */
export interface ProviderUsage {
  provider?: string;
  model?: string;
  request_id?: string;
  input_tokens?: number;
  output_tokens?: number;
  thinking_tokens?: number;
  stop_reason?: string;
  attempts?: number;
}

export interface AnalysisCoverage {
  exhaustive?: boolean;
  statement?: string;
  documents_in_scope?: number;
  documents_with_analyzed_passages?: number;
  documents_without_analyzed_passages?: string[];
  passages_analyzed?: number;
  queries?: { label: string; hits: number }[];
  provider_requests?: number;
  limits?: Record<string, number>;
  retrieval_mode?: string | null;
  model_coverage_notes?: string | null;
  excluded_legacy_document_ids?: string[];
  provider_usage?: ProviderUsage;
  /** Questions only: how many retrieved passages were sent to the model. */
  context?: {
    strategy: string;
    candidates: number;
    selected: number;
    selected_tokens: number;
    candidate_tokens: number;
    dropped: Record<string, number>;
  };
}

/** A model-supplied quote; `quote` is null when the reader can no longer see that source. */
export interface QuoteCheck {
  evidence_id: string;
  quote: string | null;
  status: string;
  verified: boolean;
  char_start?: number | null;
  char_end?: number | null;
}

export interface CalculationCheck {
  operation: string;
  status: string;
  verified: boolean;
  declared_result: string;
  computed_result: string | null;
  result_unit: string | null;
  detail: string;
  operands: { value_text: string; evidence_id: string; status: string; verified: boolean }[];
}

export type ClaimType =
  | "documented_fact"
  | "inference"
  | "derived_calculation"
  | "uncertainty"
  | "missing_evidence"
  | "unclassified";

/** Entries recorded before claim-level verification only carry the first five fields. */
export interface ClaimCheck {
  claim_text: string;
  supported: boolean;
  matched_evidence_ids: string[];
  unmatched_anchors: string[];
  warning: string | null;
  claim_type?: ClaimType;
  status?: string;
  evidence_ids?: string[];
  quotes_verified?: number;
  quotes_total?: number;
  relevance?: string;
  calculation?: CalculationCheck | null;
  detail?: string | null;
}

export interface VerificationSummary {
  method: string;
  evidence_ids_valid: boolean;
  rejected_evidence_ids: string[];
  quotes_verified: number;
  quotes_total: number;
  quotes_with_exact_offsets: number;
  claims_total: number;
  claims_by_type: Record<string, number>;
  factual_claims_supported: number;
  factual_claims_total: number;
  calculations_verified: number;
  calculations_total: number;
  inferences: number;
  unsupported_claims: number;
  semantic_entailment: string;
  claim_statuses: Record<string, number>;
}

export interface EntryVerification {
  quote_checks?: QuoteCheck[];
  claim_checks?: ClaimCheck[];
  rejected_evidence_ids?: string[];
  rejected_findings?: unknown[];
  limitations?: string;
  summary?: VerificationSummary;
}

export interface InvestigationEntry {
  id: string;
  kind: "question" | "analysis";
  question: string;
  answer: string | null;
  answer_status: string | null;
  uncertainty: string[];
  warnings: string[];
  verification_passed: boolean;
  verification: EntryVerification;
  coverage: AnalysisCoverage;
  retrieval_mode: string | null;
  llm_provider: string | null;
  llm_model: string | null;
  scope_document_ids: string[];
  citations: EvidenceSnapshot[];
  finding_ids: string[];
  created_at: string;
}

export type FindingSeverity = "info" | "low" | "medium" | "high" | "critical";
export type FindingStatus =
  | "confirmed_contradiction"
  | "potential_risk"
  | "inference"
  | "evidence_gap"
  | "contractual_exception"
  | "resolved_difference"
  | "informational";
export type ReviewStatus = "open" | "acknowledged" | "dismissed";

export type RelationshipValue = "yes" | "no" | "unclear" | "not_applicable";

/** Findings recorded before relationship assessment have an empty object. */
export interface FindingAssessment {
  relationship?: {
    statements_incompatible: RelationshipValue;
    same_subject: RelationshipValue;
    same_scope: RelationshipValue;
    effective_periods_overlap: RelationshipValue;
    both_operative: RelationshipValue;
    specific_exception_applies: RelationshipValue;
    superseded_or_amended: RelationshipValue;
    resolved_by_documents: RelationshipValue;
    rationale: string;
  } | null;
  proposed_status?: string;
  proposed_severity?: string;
  classification_notes?: string[];
}

export interface Finding {
  id: string;
  investigation_id: string;
  investigation_title: string | null;
  entry_id: string;
  title: string;
  category: string;
  severity: FindingSeverity;
  finding_status: FindingStatus;
  explanation: string;
  uncertainty: string;
  recommended_action: string;
  verification_passed: boolean;
  warnings: string[];
  review_status: ReviewStatus;
  review_note: string | null;
  supporting_evidence: EvidenceSnapshot[];
  contradicting_evidence: EvidenceSnapshot[];
  qualifying_evidence: EvidenceSnapshot[];
  assessment: FindingAssessment;
  created_at: string;
  updated_at: string;
}

export interface ScopeDocument {
  document_id: string;
  filename: string | null;
  availability: string;
}

export interface InvestigationSummary {
  id: string;
  title: string;
  description: string | null;
  created_by_user_id: string | null;
  scope_document_ids: string[];
  entry_count: number;
  finding_count: number;
  open_finding_count: number;
  created_at: string;
  updated_at: string;
}

export interface InvestigationList {
  total: number;
  investigations: InvestigationSummary[];
}

export interface InvestigationDetail {
  id: string;
  title: string;
  description: string | null;
  created_by_user_id: string | null;
  scope_documents: ScopeDocument[];
  entries: InvestigationEntry[];
  findings: Finding[];
  created_at: string;
  updated_at: string;
}

export interface FindingList {
  total: number;
  findings: Finding[];
}

export interface InvestigationReport {
  generated_at: string;
  generated_by: string;
  investigation: InvestigationDetail;
  finding_counts_by_severity: Record<string, number>;
  finding_counts_by_status: Record<string, number>;
  disclaimers: string[];
}

export interface ProviderStatus {
  configured: boolean;
  provider: string;
  model: string | null;
  endpoint_scope: "local" | "remote" | null;
  error: string | null;
}

export interface EmbeddingCoverage {
  searchable_documents: number;
  embedded_documents: number;
  chunks_total: number;
  chunks_embedded: number;
}

export interface LLMModelOption {
  id: string;
  display_name: string | null;
  lifecycle: string | null;
  max_input_tokens: number | null;
  max_output_tokens: number | null;
  structured_outputs: boolean | null;
  selected: boolean;
}

export interface LLMModelList {
  provider: string;
  configured_model: string | null;
  configured_model_available: boolean | null;
  models: LLMModelOption[];
}

export interface SystemStatus {
  app_name: string;
  app_version: string;
  database_ok: boolean;
  schema_revision: string | null;
  authentication: string;
  llm: ProviderStatus;
  embeddings: ProviderStatus;
  retrieval_mode: "hybrid" | "lexical_only" | string;
  embedding_coverage: EmbeddingCoverage | null;
  supported_formats: { extension: string; label: string }[];
  max_upload_bytes: number;
  investigation_limits: Record<string, number>;
  server_time: string;
}

export interface Overview {
  documents_total: number;
  documents_by_status: Record<string, number>;
  documents_by_format: Record<string, number>;
  documents_requiring_reprocessing: number;
  investigations_total: number;
  findings_total: number;
  open_findings_by_severity: Record<string, number>;
  recent_investigations: {
    id: string;
    title: string;
    updated_at: string;
    finding_count: number;
    open_finding_count: number;
  }[];
  recent_findings: {
    id: string;
    investigation_id: string;
    investigation_title: string;
    title: string;
    severity: FindingSeverity;
    finding_status: FindingStatus;
    review_status: ReviewStatus;
    created_at: string;
  }[];
}
