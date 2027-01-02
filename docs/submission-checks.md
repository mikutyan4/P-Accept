# Review submission checks

Run the check on the final anonymous review PDF before collecting references. It uses local rules and requires no accounts. Full evaluation includes the same check. Missing or uncertain evidence stays visible. No risk count or manual item changes the estimated probability. A short paper can be complete.

```sh
p-accept desk-check --venue ACL --year 2027 --paper-type short --candidate draft.pdf --out desk.json
p-accept desk-check --venue ICML --year 2027 --candidate draft.pdf --out check.pdf
p-accept evaluate --venue ICML --year 2027 --candidate draft.pdf
```

### Read the one-page card

Use `desk-check --out check.pdf` for a standalone card without model calls. The terminal also prints the complete JSON checklist. **Desk Reject** flags a possible rule violation and explains how to proceed. **Pass** means the automatic checks cleared. The venue still decides eligibility. **Review** calls for manual inspection, for example when the text is incomplete or the edition is unsupported. **Unreadable** means the file needs repair.

### When a review pauses

Start a normal evaluation with **Start Blind Evaluation** or `p-accept evaluate`. A clear screen continues automatically. No separate pass page or confirmation is needed.

A high-risk finding pauses the run before peer search or model calls. The app and the one-page warning highlight the specific issues in red. Fix the draft and try again, or choose **Continue anyway** to assess the current version. The full report keeps the findings and records the choice for this run.

An interactive terminal shows the reasons in red and asks whether to proceed. Type `yes` to continue. Enter leaves the run paused. For example, `--out review.pdf` saves the warning as `review.desk-warning.pdf`. With `--no-pdf` it saves Markdown. Existing scored reports stay intact.

In scripts or with `--strict-desk`, a warning stops the command with exit code 2 without asking for input. After reviewing the warning, rerun the same command with `--ignore-desk-warning` and remove `--strict-desk`. Redirected output and terminals with `NO_COLOR` set use plain text.

Review and manual items are advisory. An unreadable file must be repaired even if the author confirms the warning. The standalone `desk-check` command just lists findings, returning 0 even for risks and 2 for invalid or unreadable input.

| Finding | What to do |
|---|---|
| Risk | Inspect a possible violation, such as missing required content or exceeding an identified content budget. |
| Review | Check ambiguities such as heading variants, anonymity, template signals or extraction quality. |
| Manual | Check the submission portal, supplementary files and conditions the PDF cannot establish. |
| Pass | The specific pattern check cleared. This does not certify compliance. |

## Policy scope

Profiles cover research submissions for review. Use `--paper-type other` to avoid applying a main-track policy to a workshop, position paper, final copy or other track. An unrecognized year gets general screening. A supplied page budget is advisory outside a verified profile. A different peer venue never changes the target rules. Recheck official pages for changes after 27 December 2026.

For a PDF with a verified page limit, P-Accept pauses if the estimated main text is more than two pages short of the limit. This local readiness check is separate from the conference maximum. For example, ICML 2027 clears the length check at six through eight main pages and ACL short at two through four. A legitimately concise paper can continue after confirmation. A bibliography or appendix after References does not fill the gap. Text files and uncertain extraction need manual inspection.

### ACL 2027 via ARR

Long papers default to eight pages. Short papers use four and require `--paper-type short` on both commands. Check that the dedicated Limitations section follows the main content, precedes references and adds no methods or results. Ethical considerations are optional. The checker looks for the required heading, apparent empty content, position and mixed pages. It also checks A4, possible margin breaches, contact details, PDF author metadata, repository links and tracking services. Inspect the actual layout, citations, download privacy and supplementary files by hand. [ARR call](https://aclrollingreview.org/cfp) · [ACL layout](https://acl-org.github.io/ACLPUB/formatting.html)

Verify commitment eligibility, previous versions, revisions, overlapping submissions, preprint choice, AI assistance, contributor registration, profiles, author caps and complete Responsible NLP checklist answers. A paper cannot prove these conditions by itself. [ACL 2027 call](https://2027.aclweb.org/calls/main/) · [ARR checklist](https://aclrollingreview.org/authorchecklist)

Use the [official ACL review template and acl_natbib.bst](https://github.com/acl-org/acl-style-files). Both long and short papers are screened for the anonymous ACL title block, line numbers and two columns of 11-point Times text on A4. The reference check uses ACL’s full-name format, compares surnames and years with in-text citations and checks alphabetical order and hanging indents. Grouped citations can use different year orders. Verify full author names, DOIs and ACL Anthology links against the sources. Layout and name recognition are estimates, especially for figure-heavy pages and compound names.

| ACL long paper | One-page result |
|---|---|
| [Complete manuscript](../examples/example_report_ACL2027_Desk_submission.pdf) | [Pass](../examples/example_report_ACL2027_Desk.pdf) |
| [Same manuscript without Limitations](../examples/example_report_ACL2027_Desk_missing_limitations.pdf) | [Warning](../examples/example_report_ACL2027_Desk_warning.pdf) |

Both examples are AI-generated demonstrations with ten references. Only the dedicated Limitations section differs. Neither example was submitted to ACL.

### ICML 2027 main track

The main paper can use up to eight pages. Use the review LaTeX style and one submission PDF with references and appendices. The author instructions give a 50 MB submission limit. Check the live portal as well. Confirm the impact discussion, substantive AI use or explicit absence of such use, anonymous supporting code and supplementary manuscripts. [Author instructions](https://icml.cc/Conferences/2027/AuthorInstructions)

Compile with the [official review package](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The local screen compares US Letter dimensions, the anonymous title block and rules, review notice, line numbers and running headers against the [official example](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf). A majority of main pages must show the expected two-column geometry and 10-point Times body. A PDF cannot prove which style file produced it. Figure-heavy pages, unusual font names or flattened text can confuse these tests. Inspect the PDF and source before overriding a warning.

An unnumbered AI Disclosure Statement before References satisfies both official descriptions. The AI policy allows either side of References, so a later heading prompts review. The check also flags an absent or apparently empty Impact Statement and asks about payment or waiver, reviewer eligibility, caps, conflicts, dual submissions and registrations. [AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) · [ICML 2027 call](https://icml.cc/Conferences/2027/CallForPapers)

#### Citations and bibliography

The [example manuscript](../examples/example_report_ICML2027_Desk_submission.pdf) uses the official 2027 style with ten BibTeX entries on pages 7 and 8. The [one-page screen](../examples/example_report_ICML2027_Desk.pdf) shows the result. This AI-generated demonstration has no editorial decision.

Use the official `icml2027.bst` BibTeX style with natbib. The local `reference_format` check looks at visible PDF text and column positions. Obvious citation placeholders and a clearly numbered bibliography pause evaluation. A missing or numbered heading, unmatched author–year pairs, missing years, apparent ordering problems or inconsistent hanging indents prompt manual review. The report only includes counts and advice.

The [official citations and references example](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) shows the expected layout. Check names, dates, titles, page ranges and links by hand. The PDF cannot establish which BibTeX style was used, whether a source exists or whether it supports the claim. Complex surnames, same-year references, appendix citations and unusual line breaks can affect matching. ACL uses the separate conventions described above.

### Other editions

- [ICLR 2027](https://iclr.cc/Conferences/2027/AuthorGuidelines) has nine submission pages and a required [AI-use disclosure](https://iclr.cc/Conferences/2027/AIPolicyForAuthors).
- [CVPR 2027](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines) has eight content pages and a required LLM Usage Statement. Check the allowed extra material carefully.
- [NeurIPS 2026 main](https://neurips.cc/Conferences/2026/MainTrackHandbook) has nine content pages and a required paper checklist.
- Other profiles use common format and anonymity checks, plus manual prompts for NLP and architecture submissions. Verify exact year, track, layout and policy separately.

## Limits and evidence

PDF extraction may reorder columns, include running headers, skip scanned text or miss nonstandard headings. Page counts estimate the last page containing main text, including mixed pages. A heading match cannot prove substantive adequacy. Inspect the rendered file. The local result contains rule IDs, status and remediation guidance without copying author names or raw text. Manually check coauthor identities, citations, forms and external obligations.

The [controlled checks](../tests/test_submission_checks.py) use synthetic PDFs. The [experiment summary](../results/stage1_revision/README.md#checks-and-reproducibility) reports coverage by venue and explains the limits of these tests.
