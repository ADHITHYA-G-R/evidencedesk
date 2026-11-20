# EvidenceDesk Synthetic Test Corpus

All documents in this package are fictional and were generated for software testing. They are not real contracts, policies, operational records, or legal advice.

## Files
1. `01_supplier_framework_agreement.pdf` - multi-page agreement with payment, inspection, termination, liability and pricing terms.
2. `02_employee_travel_policy.pdf` - policy with tables, eligibility rules, approval requirements and deadlines.
3. `03_finance_meeting_minutes.pdf` - meeting record containing a proposed but explicitly unapproved policy change; use with the travel policy to test cross-document reasoning.
4. `04_data_centre_incident_report.pdf` - incident timeline, metrics, preliminary root-cause assessment, actions and limitations.
5. `05_field_study_edge_cases.pdf` - symbols, table values, missing values, sparse page and explicit unavailable source material.
6. `gold_question_set.json` - 15 questions with expected answers, source filenames, page numbers and answerability labels.

## Suggested test sequence
- Single-document factual questions: Q01-Q05, Q08-Q11, Q14-Q15.
- Cross-document question: Q07.
- Proposal-versus-approved-policy distinction: Q06-Q07.
- Insufficient evidence / unanswerable: Q12-Q13.
- Table extraction and special characters: Q04, Q08, Q11.
- Page-level provenance: all answerable questions.

## Important evaluation note
The expected answers are reference targets, not a complete list of acceptable phrasings. Score factual correctness, citation correctness, and abstention separately. Do not reward an answer that guesses a missing value.
