# Scrutiny accuracy corrections — 2 January 2027

The current checkout was missing several region-evidence corrections described
in the earlier audit discussion. This change restores them against the newer
execution-text recovery and source-proof code, with additional counterexamples.
Decisions depend on saved requirements and source evidence, never account names,
case names, filenames or check IDs.

## Corrections and audit coverage

| Failure mode | Correction | Audited checks affected |
| --- | --- | --- |
| Page-wide typography mixed body and headings | Measure aligned body-line runs, retain paragraph bounds and gap ranges, preserve the measurement caution | D-204 |
| Combined upload label treated as proof of two instruments | Reconcile explicit readable Vakalatnama-only content; resolve missing Memo separately from dependent field checks | D-74, D-114, D-116, D-117 |
| Order opening appended to Synopsis | Reconcile a real court heading and matching established case identifier without changing physical/local page provenance | Cross-document order/cause-title evidence |
| Aggregate unreadability left an identified material failure unresolved | Decide from a scoped, inspected, confidently identified bad page; reject unrelated stamp/seal/margin concerns | D-81, D-247, D-249, D-250, D-251, D-252, D-262 |
| Blurred body blocked a clear footer inspection | Store and inspect separate signing regions; reject unsigned allegations when overlapping signature evidence conflicts | D-91, D-257 and signature checks generally |
| Readable annexure mark blocked by unreadable body | Positive mark proof uses its own region; an absence finding still requires readable page evidence | Annexure-mark checks |
| Multiple marks treated as complete execution proof | Require distinct regions and adequate party identification; duplicated regions cannot prove multiple executants | D-113 and identification checks |
| Printed-name/signature alternative expanded into both | Preserve the alternative and request a bounded recheck | D-171 |
| List of Dates labelled Synopsis omitted from comparisons | Include it in the same-annexure comparison packets | D-109 |
| Date-transcription dispute automatically prevented chronological comparison | Recheck ordering independently when supported candidate dates preserve that order | D-127 |
| Optional branches remained unresolved | Resolve complete-scope volume applicability and certified-copy exemption application presence independently of stricter endorsements | D-90, D-261 |
| Missing condonation application skipped basic filing timeliness | Remove that dependency; preserve review without authoritative Registry date evidence | D-334 |
| Defect allegation added an unstated legal requirement | Preserve review for unresolved address components or all-historical-forum scope; respect explicit saved AI notes | D-63, D-223 |

The table identifies corrected mechanisms, not verified new production verdicts.
Some improvements request a second model reading rather than force an outcome.
Unreadable source content and unresolved legal standards remain reviewable.
The clear/typed replacement route requires complete scope and remains uncertain
where a potential replacement is present but not paired to the affected page.
Stricter true-copy endorsement requirements remain separate.

## Validation

The audited application PDF was measured locally: visible body font 14.0 pt,
paragraph baseline gap 32.2 pt. The old 24.2 pt statistic mixed unrelated lines.
This measurement does not infer the authored line-spacing setting.

The new regression module has 35 passing cases covering genuine failures, wrong
scope, uninspected pages, failed renders, duplicate observations, weak confidence, incidental
quality concerns, replacement candidates, signing-region conflicts, combined
labels, document ownership, Registry dates, explicit Hub policies and final
report generation. It also covers application-presence and volume conditions.

The broader run finished with 871 passing tests and two failures. It includes scrutiny, visual evidence, cross-filing accuracy,
production audit regressions, the 020/021/022 cases, remaining accuracy controls,
security/freshness, annexure boundaries, impugned-order evidence and split repair.
The existing local D-268 JSON fallback AI note is 4,223 characters against a
4,000-character contract, causing two catalogue validation failures. That note
and its schema were not edited. Runtime Hub notes remain database sourced.

## Release boundary

Visual prompt version: `visual-v17-signing-regions`.
Decision policy: `scrutiny-accuracy-2027-01-02-region-evidence-v6`.
Older and unversioned reports are marked stale; historical results are retained.

No deployment, database edit, historical result replacement or fresh production
model run was performed. Deploy the agent through the normal release workflow,
rerun the audited source PDFs, then compare all new findings against the manual
audit before reporting accuracy or claiming every previously wrong row fixed.
