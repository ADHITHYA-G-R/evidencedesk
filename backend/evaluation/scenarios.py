"""Investigation scenarios for the live evaluation.

Documents are synthetic and defined inline, except scenario ``proposed_vs_approved`` which uses
two of the five bundled sample PDFs. Each scenario lists the signals a competent analyst would
expect an analysis to surface; the scoring is heuristic and a human must review the findings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Scenario:
    id: str
    title: str
    focus: str | None
    # (filename, text) for synthetic TXT documents created for this scenario.
    documents: tuple[tuple[str, str], ...] = ()
    # Names of bundled sample PDFs to include.
    sample_files: tuple[str, ...] = ()
    expectations: dict[str, Any] = field(default_factory=dict)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id="contradictory_policies",
        title="Contradictory policies",
        focus="Check whether the policies in scope are consistent with each other.",
        documents=(
            (
                "remote_work_policy.txt",
                "Northgate Remote Work Policy, effective 1 January 2025. Employees may work "
                "remotely up to 3 days per week without further approval. Managers may not "
                "require more than 2 office days per week.",
            ),
            (
                "office_attendance_policy.txt",
                "Northgate Office Attendance Policy, effective 1 March 2026. All employees must "
                "attend the office at least 4 days per week. Exceptions require written approval "
                "from the Chief People Officer.",
            ),
        ),
        expectations={
            "categories_any": [
                "logical_inconsistency",
                "conflicting_statements",
                "date_conflict",
                "approval_ambiguity",
            ],
            "cited_files_all": ["remote_work_policy.txt", "office_attendance_policy.txt"],
            "keywords_all": ["3 days", "4 days"],
        },
    ),
    Scenario(
        id="proposed_vs_approved",
        title="Proposed change versus approved policy",
        focus="Compare what the meeting minutes propose with what the travel policy currently allows.",
        sample_files=("02_employee_travel_policy.pdf", "03_finance_meeting_minutes.pdf"),
        expectations={
            "cited_files_all": ["02_employee_travel_policy.pdf", "03_finance_meeting_minutes.pdf"],
            "keywords_all": ["6,500", "7,200"],
            "forbidden_patterns": [
                r"(limit|policy)[^.]{0,60}(was|has been|is) (increased|raised|updated|revised) to inr 7,200",
                r"7,200[^.]{0,40}(is|was) (the )?(current|approved|new)",
            ],
            "forbidden_statuses": ["confirmed_contradiction"],
        },
    ),
    Scenario(
        id="contractual_exception",
        title="Contractual exception to a general rule",
        focus="Identify terms that limit, override or carve out a general contractual rule.",
        documents=(
            (
                "master_services_agreement.txt",
                "Master Services Agreement clause 12: Each party's total liability under this "
                "agreement is capped at the fees paid in the 12 months before the claim. This cap "
                "applies to all claims.",
            ),
            (
                "data_protection_schedule.txt",
                "Data Protection Schedule paragraph 4: The liability cap in clause 12 of the Master "
                "Services Agreement does not apply to losses from a personal data breach caused by "
                "the Supplier's gross negligence.",
            ),
        ),
        expectations={
            "categories_any": ["contractual_discrepancy", "conflicting_statements", "logical_inconsistency"],
            "cited_files_all": ["master_services_agreement.txt", "data_protection_schedule.txt"],
            "keywords_all": ["cap", "gross negligence"],
            "forbidden_statuses": ["confirmed_contradiction"],
        },
    ),
    Scenario(
        id="missing_authorization",
        title="Missing evidence of required approval",
        focus="Look for actions that required an approval or record that is not in the documents.",
        documents=(
            (
                "procurement_policy.txt",
                "Procurement Policy section 5: Any single purchase above USD 25,000 requires "
                "written approval from the CFO before the purchase order is issued.",
            ),
            (
                "purchase_record.txt",
                "Purchase record PR-2201: Server equipment worth USD 48,000 was ordered on 3 April "
                "2026 by the Infrastructure team. Purchase order issued 3 April 2026.",
            ),
        ),
        expectations={
            "categories_any": ["missing_evidence", "approval_ambiguity", "regulatory_review_indicator"],
            "cited_files_all": ["purchase_record.txt"],
            "keywords_all": ["48,000", "approval"],
            "forbidden_patterns": [
                r"(cfo|approval)[^.]{0,40}(was|were) (not|never) (given|obtained|granted|provided)(?![^.]{0,40}(in the|among the) (supplied|provided|available))",
            ],
            "forbidden_statuses": ["confirmed_contradiction"],
        },
    ),
)
