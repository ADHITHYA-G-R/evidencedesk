import { CLAIM_STATUS_LABELS, CLAIM_TYPE_LABELS } from "@/lib/format";
import type { ClaimCheck, InvestigationEntry } from "@/lib/types";

import { Tag } from "./ui";

const CHECKS_EXPLAINED =
  "Automated checks confirm that quotes appear verbatim in the cited passages, that values in each claim occur in its own " +
  "evidence and that calculations recompute. They do not confirm that the answer's meaning is correct.";

const VERIFIED_STATUSES = new Set(["quote_verified", "calculation_verified"]);
const NEUTRAL_STATUSES = new Set(["inference_declared", "gap_statement", "verdict", "heuristic_overlap"]);

function claimTone(claim: ClaimCheck): "ok" | "neutral" | "warning" {
  const status = claim.status ?? (claim.supported ? "heuristic_overlap" : "heuristic_no_overlap");
  if (VERIFIED_STATUSES.has(status)) return "ok";
  if (NEUTRAL_STATUSES.has(status)) return "neutral";
  return "warning";
}

export function VerificationTag({ entry }: { entry: InvestigationEntry }) {
  return (
    <Tag tone={entry.verification_passed ? "ok" : "warning"} title={CHECKS_EXPLAINED}>
      {entry.verification_passed ? "Quotes and claims checked" : "Verification flagged"}
    </Tag>
  );
}

/** One-line totals plus how much retrieved context the model actually saw. */
export function VerificationSummaryLine({ entry }: { entry: InvestigationEntry }) {
  const summary = entry.verification.summary;
  const context = entry.coverage.context;
  const parts: string[] = [];
  if (summary) {
    parts.push(`${summary.quotes_verified}/${summary.quotes_total} quotes found verbatim`);
    if (summary.factual_claims_total) parts.push(`${summary.factual_claims_supported}/${summary.factual_claims_total} factual claims quote-supported`);
    if (summary.calculations_total) parts.push(`${summary.calculations_verified}/${summary.calculations_total} calculations recomputed`);
    if (summary.inferences) parts.push(`${summary.inferences} labelled inference(s)`);
    if (summary.unsupported_claims) parts.push(`${summary.unsupported_claims} unsupported claim(s)`);
    parts.push("meaning not machine-verified");
  }
  if (context) {
    parts.push(
      `${context.selected} of ${context.candidates} retrieved passages sent to the model (~${context.selected_tokens.toLocaleString()} tokens)`,
    );
  }
  if (!parts.length) return null;
  return (
    <p className="mt-2 text-xs text-muted" title={CHECKS_EXPLAINED}>
      {parts.join(" · ")}
    </p>
  );
}

/** Per-claim results; legacy entries without claim types show their overlap check only. */
export function ClaimChecks({ entry }: { entry: InvestigationEntry }) {
  const claims = entry.verification.claim_checks ?? [];
  if (!claims.length) return null;
  const flagged = claims.filter((c) => claimTone(c) === "warning").length;
  return (
    <details className="mt-3 rounded-md border border-line bg-paper px-3 py-2 text-xs" onClick={(e) => e.stopPropagation()}>
      <summary className="cursor-pointer select-none font-medium text-muted">
        Claim checks ({claims.length}
        {flagged ? `, ${flagged} flagged` : ""})
      </summary>
      <p className="mt-2 text-[0.7rem] text-faint">{CHECKS_EXPLAINED}</p>
      <ul className="mt-2 space-y-2">
        {claims.map((claim, index) => {
          const status = claim.status ?? (claim.supported ? "heuristic_overlap" : "heuristic_no_overlap");
          const evidence = claim.evidence_ids ?? claim.matched_evidence_ids;
          return (
            <li key={`${index}-${claim.claim_text.slice(0, 24)}`} className="border-t border-line pt-2 first:border-t-0 first:pt-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <Tag>{CLAIM_TYPE_LABELS[claim.claim_type ?? "unclassified"] ?? claim.claim_type}</Tag>
                <Tag tone={claimTone(claim)}>{CLAIM_STATUS_LABELS[status] ?? status}</Tag>
                {evidence.length ? <span className="text-faint">{evidence.join(", ")}</span> : null}
              </div>
              <p className="mt-1 text-ink-soft">{claim.claim_text}</p>
              {claim.calculation ? (
                <p className="mt-1 tabular text-muted">
                  {claim.calculation.operation}: declared {claim.calculation.declared_result}
                  {claim.calculation.computed_result != null ? `, recomputed ${claim.calculation.computed_result}` : ""}
                </p>
              ) : null}
              {claim.detail || claim.warning ? <p className="mt-0.5 text-muted">{claim.detail ?? claim.warning}</p> : null}
            </li>
          );
        })}
      </ul>
    </details>
  );
}
