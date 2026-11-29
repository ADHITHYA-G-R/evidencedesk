"""Synthetic distractor documents for the retrieval benchmark.

Every organisation, person and figure here is invented. The documents deliberately reuse the
vocabulary of the gold questions (payment terms, hotel limits, cooling pumps, pH values, GSTIN)
with different values, so retrieval has to find the right document rather than any document on
the topic. Two documents share an organisation name with the samples ("Northstar", "Orbital
Works") without containing the answers, as hard negatives.

The original five-PDF benchmark is unchanged; these documents are added only with
``run_live_eval --retrieval-only --distractors``.
"""

from __future__ import annotations

ORGANISATIONS = (
    ("Brightline Components", "BLC", "INR 5,800", "INR 4,100", 45, 10, 3, "12 March 2026", "185 Pa", "02:14"),
    ("Kestrel Labs", "KSL", "INR 6,900", "INR 4,600", 60, 7, 2, "4 February 2026", "240 Pa", "11:52"),
    ("Halden Retail", "HDR", "INR 5,200", "INR 3,900", 30, 14, 5, "21 January 2026", "160 Pa", "06:40"),
    ("Corvane Energy", "CVE", "INR 7,500", "INR 5,000", 90, 5, 4, "9 April 2026", "310 Pa", "23:05"),
    ("Tessaly Foods", "TSF", "INR 6,100", "INR 4,300", 21, 3, 1, "17 May 2026", "205 Pa", "14:27"),
    ("Mirrow Health", "MRH", "INR 6,700", "INR 4,800", 75, 12, 2, "2 June 2026", "275 Pa", "08:13"),
)


def _documents_for(org: tuple) -> list[tuple[str, str]]:
    name, code, tier1, tier2, pay_days, inspect_days, term_years, meeting, pressure, pump_time = org
    slug = code.lower()
    return [
        (
            f"{slug}_supplier_agreement.txt",
            f"{name} Supplier Agreement (synthetic). Payment term: the Buyer pays undisputed invoices within "
            f"{pay_days} days of receipt. The Buyer may inspect delivered goods within {inspect_days} business days "
            f"and reject non-conforming goods in writing. Initial term: {term_years} years from the effective date, "
            "renewing annually unless either party gives 90 days' notice. Supplier registration details are held "
            "in the vendor master file and are not reproduced here.",
        ),
        (
            f"{slug}_travel_policy.txt",
            f"{name} Travel Policy (synthetic). Hotel nightly limits: Tier 1 cities {tier1}; Tier 2 cities {tier2}. "
            f"Employees must submit travel expense claims within {pay_days // 2} days of returning. Contractors may "
            "claim travel expenses only when their engagement letter incorporates this policy and the trip was "
            "pre-approved by the engagement owner.",
        ),
        (
            f"{slug}_finance_minutes.txt",
            f"{name} Finance Committee minutes, {meeting} (synthetic). The committee discussed the Tier 1 hotel "
            f"limit of {tier1}. A proposal to raise it was noted for the next budget cycle; no change was approved "
            "at this meeting. The committee approved the revised petty cash procedure.",
        ),
        (
            f"{slug}_facility_incident.txt",
            f"{name} facility incident report (synthetic). During the chiller fault the recorded filter "
            f"differential pressure was {pressure}. The standby cooling pump activated automatically; the secondary "
            f"pump was started manually at {pump_time}. Root cause: suspected valve actuator wear, not yet confirmed "
            "by the manufacturer. Action: the Facilities team will test the automatic pump switchover by the end of "
            "the quarter.",
        ),
        (
            f"{slug}_lab_results.txt",
            f"{name} laboratory results (synthetic). Sample C-{code[0]}1 pH 6.84, conductivity 132 uS/cm. Sample "
            f"C-{code[0]}2 pH 7.11, conductivity 127 uS/cm. The technician's handwritten notebook for these samples "
            "was scanned separately and is not included in this summary.",
        ),
    ]


HARD_NEGATIVES: tuple[tuple[str, str], ...] = (
    (
        "northstar_newsletter.txt",
        "Northstar Partners newsletter (synthetic). Our supplier onboarding programme now covers agreement "
        "templates, invoice workflows and delivery inspections. This newsletter summarises events and does not "
        "state the terms of any specific agreement.",
    ),
    (
        "orbital_works_wellbeing.txt",
        "Orbital Works employee wellbeing guide (synthetic). Employees travelling for work should plan rest days "
        "and use the employee assistance programme. Travel limits and expense rules are set by the travel policy, "
        "not by this guide.",
    ),
)


def distractor_documents() -> list[tuple[str, str]]:
    documents: list[tuple[str, str]] = []
    for org in ORGANISATIONS:
        documents.extend(_documents_for(org))
    documents.extend(HARD_NEGATIVES)
    return documents
