# T11 Template Distillation Artifact

## Reference

- Reference DOCX: `/Users/lihouyan/Documents/AI赋能自动控制原理/任务1实验报告参考模板.docx`
- SHA-256: `5d63984ba4a891092bee8defb00cb29f63a24350a4a6e5f82b1087b14aef6dfa`
- Render evidence: `results/report/t11_template_reference_render/`
- Section audit: `results/summary/t11_template_section_audit.log`
- Style evidence: `results/report/t11_template_style_evidence.json`

## Page System

- One section, A4 portrait.
- Page size: 8.27 × 11.69 in.
- Margins: left/right 1.25 in, top/bottom 1.00 in.
- No first-page header/footer, no odd/even header/footer requirement.
- T11 candidate must not add cover, TOC, page header, page footer, or page number.

## Content Slots

- Title slot: replace with locked report title and centered identity line.
- Section slots retained in order: `1 问题分析`, `2 实验过程`, `3 实验结果及分析`, `4 总结体会`, unnumbered `参考文献`, `5 附录`.
- Subsection slots expanded according to `docs/05_报告编写规范.md`.
- Template prompt text, red placeholder wording, and example repository URLs must be removed.
- Appendix slot must state that repository URL is not yet provided and P02 is waiting; no example URL or placeholder URL may appear.

## Typography Contract

- Report title: centered, SimHei, 16 pt.
- Identity line: centered, 10.5 pt.
- Level-1 headings: SimHei, 14 pt, bold.
- Level-2 headings: 10.5 pt, bold.
- Level-3 headings: 10.5 pt.
- Body: Chinese SimSun, western Times New Roman, 10.5 pt, 1.5 line spacing, first-line indent 2 Chinese characters.
- Figure captions below figures and centered; table captions above tables and centered.
- Tables use a three-line style and fit within page margins.

## Fidelity Gates

- Retained template file must remain byte-for-byte unchanged.
- Candidate DOCX must render to 18–24 pages.
- All F1–F8 and T1–T4 must appear.
- Every reported numeric claim must be traceable through `results/report/numeric_traceability.csv`.
- No template example repository link, no `待填写`, no fictional open-source claim.
