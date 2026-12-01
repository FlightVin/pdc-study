# Report-writing instructions (owner, 2026-11-30 20:31 EST)

Purpose: the standard every version of report.md must meet. A critique sub-agent reviews each draft against this text,
repeatedly, until it finds no substantive problem. Source: owner instruction in original_prompt.md (2026-11-30, 20:31).

## Owner's critique instructions (verbatim)

> Rewrite the report substantially, not merely through superficial edits. The current report is overly dense, poorly organized, and often difficult to understand. It reads like compressed experimental notes rather than a coherent research report.
> Use clear, precise, professional academic writing. Develop a logical narrative that explains the research questions, experimental methods, findings, and their significance. Explain what each experiment establishes and why it matters, rather than listing statistics without context. Replace unnecessary tables with well-structured prose. Avoid cryptic shorthand, excessively compressed sentences, and long sequences of numerical results. Retain important quantitative evidence, methodological details, limitations, and scientific rigor, but present them selectively and intelligibly.
> Remove unnecessary references to internal notes (such as "note 09 §8.7"), revision dates (such as "new, 16 November"), administrative details, and redundant cross-references. The report should be self-contained and readable without constantly consulting other documents.
> Preserve all substantive findings, including negative results and uncertainty. Prioritize clarity, logical flow, and meaningful interpretation over exhaustiveness. Rewrite the report as a polished research synthesis, not an experiment log.

## Procedure
1. Draft report.md from verified results only (completed runs; every number traced to an artifact).
2. Give a fresh critique sub-agent the draft, this file, and the results artifacts. Ask it to list concrete problems
   against the instructions above, and to check numbers against the artifacts. It must not rewrite the report.
3. Revise. Repeat steps 2–3 with a new sub-agent each round until a round finds no substantive problem (at least two
   rounds). Verify any factual claim a critic makes against the artifacts before acting on it.
4. Detailed per-run tables that do not belong in the narrative move to an appendix file, so no result is lost.
5. The critique rounds are internal quality control. They are not an external review and do not certify the study.
