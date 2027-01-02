---
name: tcc-manuscript-style
description: >-
  Use when drafting, editing, restructuring, or auditing the AlphaBuild TCC monograph
  (docs/tcc/manuscrito/), integrating final experimental/T1-T6 results, adding training
  progression charts, multi-view anatomical plates, or Appendix D project catalogs, or checking
  ABNT/UFS-DEC LaTeX compliance and terminology consistency.
---

# TCC Manuscript Editing & Visual Style Standard (UFS/DEC — AlphaBuild)

Governs every edit, figure integration, appendix update, and final assembly of the TCC monograph
at `docs/tcc/manuscrito/` under the project's permanent editorial and scientific standard.

## Source of Truth (ABNT / UFS-DEC)

- **LaTeX class:** `docs/tcc/manuscrito/ufs-dec-abntex2.cls` (based on `abnTeX2`, compliant with
  ABNT NBR 14724, 6024, 6027, 6028, 10520, and 6023).
- **Mandatory layout invariants (never override):**
  - Paper A4 (`a4paper`, `oneside`), Times New Roman `12pt` (`newtxtext` + `newtxmath`), `1.5`
    body line spacing (`\OnehalfSpacing`), `1.25 cm` first-line indent, margins `3 cm` top/left
    and `2 cm` bottom/right.
  - Decimal comma via `siunitx` (`output-decimal-marker={,}`, `group-separator={\,}`).
  - **TETO RÍGIDO E OBRIGATÓRIO DE EXTENSÃO TEXTUAL (`<= 50` páginas):** o corpo textual do TCC
    (`Capítulo 1 — Introdução` até `Capítulo 5 — Considerações Finais`, inclusive figuras, tabelas
    e quadros inseridos no corpo) tem **LIMITE MÁXIMO ABSOLUTO DE 50 PÁGINAS**. Elementos
    pré-textuais (capa, folha de rosto, `Resumo` [1 p. exata], `Abstract` [1 p. exata], listas e
    sumário) e pós-textuais (`Referências` e `Apêndices A–D`) **NÃO entram nessa contagem**.
    **Bloquear e alertar a entrega se o PDF final compilado exceder 50 páginas textuais.**
- **Main entry files:** `docs/tcc/manuscrito/main.tex`, `capitulos/01..05_*.tex`,
  `pos_textual/apendices.tex`, `pre_textual/{resumo,abstract}.tex`, `referencias.bib`.

Detailed macros, table/quadro conventions, and storage paths are documented in
[abnt_ufs_dec_and_visual_standards.md](./references/abnt_ufs_dec_and_visual_standards.md).

## Non-Negotiable Manuscript Rules

### 1. Terminology & Scientific Sobriety
- **`AlphaBuild`** = the constructive 3D structural topology optimization algorithm (`Phys-UViT 3D`
  + `MCTS-DAG` + `v3.3` MDP). Never call the algorithm "AlphaBuilder".
- **`AlphaBuilder Studio`** (or **`AlphaBuilder`** for the desktop software) = the Tauri v2 +
  Rust + Three.js desktop visualization and co-design application.
- **No agent-chat labels in academic prose:** never write internal assistant labels ("Opção A",
  "Caminho 1", "Path A", "R1b") in thesis prose; describe the technical decision and its physical
  rationale directly.
- **Prior PIBIC project (OTAG):** treat strictly as historical inspiration from the author's
  earlier experience, never as an established scientific premise or proof.
- **Physical sign clarity:** explicitly note that **lower compliance $C$ means higher stiffness**
  ($\Delta C < 0$ favors AlphaBuild) and percentage comparisons against a baseline use the baseline
  as denominator: $\Delta C\% = (C_{\text{AB}} - C_{\text{BESO}}) / C_{\text{BESO}} \times 100\%$.

### 2. ABNT Float Order & Textual Callouts
Every figure, table, quadro, and code block MUST obey:
1. **Explicit callout in prose BEFORE the float** (`Figura~\ref{...}`, `Tabela~\ref{...}`,
   `Quadro~\ref{...}`, `Código~\ref{...}`). No orphan or unreferenced floats.
2. **Caption ABOVE** (`\caption{...}` — class configures `position=top` and en-dash separator).
3. **Visual / tabular content in the middle** (`\includegraphics`, `tabular`/`tabularx`, `lstlisting`).
4. **Source BELOW** (`\legend{Fonte: Elaborado pelo autor (2026)...}` or `\fonte{...}`).
- **Tables vs. Quadros (ABNT/IBGE):** numerical `table` uses `booktabs` (`\toprule`, `\midrule`,
  `\bottomrule`) with **open sides**; qualitative/textual `quadro` uses closed borders (`|...|` and
  `\hline`).

### 3. Hard `<= 50` Textual-Page Ceiling & Mandatory Offloading Discipline
Every integration or revision of `docs/tcc/manuscrito/` MUST enforce the **50-page maximum textual ceiling**:
1. **What counts (`<= 50` pages MAX):** strictly the physical PDF pages spanning `Capítulo 1 (Introdução)` through the last page of `Capítulo 5 (Considerações Finais)` — including all in-body prose, equations, tables, quadros, and figures.
2. **What does NOT count:** pre-textual pages (cover through TOC, with `Resumo` = 1 page and `Abstract` = 1 page) and post-textual pages (`Referências` + `Apêndices A–D`).
3. **Offloading rule for long technical material:** deep or multi-page technical analyses — expressly including the full **out-of-distribution (`OOD` / `T1–T6`) 4-way benchmark study** and long campaign reports — **MUST NOT inflate the 50-page textual body**. Keep them **OUTSIDE the main text** as linked supplementary PDFs registered in **`Apêndice A` (`Textos de Complemento Sugeridos`, slots `S1–S3` + optional `S4`)**, leaving ONLY a **brief mention at the very end of `Capítulo 4 — Resultados e Discussão`** (`Subseção 4.5.3`, target `<= 0,45` page, zero heavy tables/figures in the body) pointing directly to `Apêndice A` and `Apêndice D`. Similarly, full 16-scenario plates and extended project catalogs go in **`Apêndice D`** (post-textual, outside the 50-page limit), while only high-impact summaries and in-place replacement figures stay in the body.
4. **Blocking audit gate:** after EVERY final build of `docs/tcc/manuscrito/main.pdf`, run the automated `pdftotext` page-interval audit (documented in [abnt_ufs_dec_and_visual_standards.md](./references/abnt_ufs_dec_and_visual_standards.md)), explicitly report `[Pré-textual: pp. X–Y | Textual: pp. A–B = N páginas (limite <= 50) | Pós-textual: pp. C–D]` plus per-chapter counts (`Cap. 1..5`), and **STOP / BLOCK delivery if `N > 50`**.

### 4. Mandatory Body Structure for Results (`Capítulo 4`, Budgeted Inside `<= 50` Pages)
Once final results close, `Capítulo 4 — Resultados e Discussão` MUST integrate directly in the body — **respecting the hard `<= 50` textual-page cap** (target `Cap. 4 <= 10` pages via in-place replacements and offloading long historical/OOD material to `Apêndice A`) — the following ordered progression:
1. **Quantitative & Training/Progression Evidence:**
   - Verified tables (`S1–S6`, `G1–G4`, frozen blind `T1–T6` regime summary, FEM parity, warmup,
     lineage, bootstrap `IC 95%`, `cc6`/`cb3d`, and FEM call efficiency). Migrate verbose historical
     generation logs (`v5.3`/`v5.4`) to `Apêndice A (C4)`.
   - Mandatory training/progression figures: consolidated lineage/training evolution (`Gen 0 ->
     champion` vs. BESO 3D Pareto) and `Compliance × Volume` Pareto frontier map — **replacing**
     interim `Gen 9/10` figures (`fig_r2_evolution`, `fig_r4_s1_s6`, `fig_r4_ood`) **in place**
     rather than stacking redundant floats.
2. **In-Body Concise Canonical Anatomical Atlas of Primary Scenarios:**
   - Multi-view plates strictly ordered **3D Isometric shaded mesh FIRST (leftmost)** followed by
     the three orthographic views (**Lateral `XY`**, **Front `YZ (-X)`**, **Mid-span `Corte A–A'`**).
   - A/B vertical pairing: **TOP row = AlphaBuild**, **BOTTOM row = BESO 3D Pareto** under equal
     voxel scale and camera framing.
   - Keep only the sharpest representative plates (and, if space permits within `<= 50` p., one
     native `AlphaBuilder Studio` 4K A/B capture using official evaluation JSON metrics) inside
     `Capítulo 4`, routing the full 16-scenario atlas and Studio 4K showcase to **`Apêndice D`**.
3. **Critical Engineering Discussion (`Seção 4.5`, subseções `4.5.1` e `4.5.2`):**
   - Separate strict stiffness dominance from lean-mass Pareto operation, dissect defeats honestly,
     update literature comparison, computational breakeven, and empirical verdict on H1 and H2.
4. **Brief Closing Mention of Out-of-Distribution (`T1–T6`) Limits & Motivation for `AlphaBuild Zero` (`Subseção 4.5.3`, at the VERY END of `Capítulo 4`, target `<= 0,45` page):**
   - Placed strictly at the **end of `Resultados e Discussão`** (right before `Capítulo 5`) as a
     **brief mention** (2–3 crisp paragraphs, **no heavy OOD tables or figures in the textual
     body**), pointing explicitly to the linked supplementary PDFs in **`Apêndice A` (`S1`/`S3` +
     optional `S4`)** for full 4-way tables (`AlphaBuild` × `BESO 3D Pareto` × `SIMP+H` ×
     `EA-HC-64`/`UGH-13%`), figures, provenance, and `T5` diagnosis, and to **`Apêndice D`** for
     the complete 4-view plates of `T1–T6`.
   - Separate explicitly the **development target regime** (`S1–S6` and `G1–G4`) from the **severe
     OOD boundary** (`T1–T6`), framing OOD drops soberly as the **natural consequence of the
     initial biased curriculum** and direct scientific motivation for **`AlphaBuild Zero`** — never
     as a "surprise" or "method failure", while reporting every negative delta and disconnection
     transparently.

### 5. Mandatory Post-Textual Appendices (`Apêndice A` Supplementary PDFs & `Apêndice D` Atlas)
Preserve existing Appendices A (`Textos de Complemento Sugeridos`), B (`Hiperparâmetros e Cenários`),
and C (`Trechos de Código`) intact without renumbering, and maintain both post-textual pillars
(strictly **outside** the 50-page textual limit):
- **`Apêndice A` — Complementos `C1–C5` + Estudos Técnicos Suplementares (`S1–S3`):** register all
  long technical studies that would otherwise exceed 50 textual pages as linked standalone PDFs
  (Google Drive + exact repository path), starting with `S1` (OOD 4-way limits & `AlphaBuild Zero`
  study, `docs/alphabuilder_estudo_limites_ood_motivacao_zero.pdf`, 9 p.), `S2` (Gen 16 `best`
  technical study, 19 p.), and `S3` (`T1–T6` final campaign report, 8 p.).
- **`Apêndice D — Atlas Anatômico Completo e Catálogo de Projetos Estruturais Selecionados`**
  (`\label{ap:atlas_projetos}`):
  - Contains full-resolution A4 300-DPI plates for **ALL evaluated scenarios (`S1–S6`, `G1–G4`,
    `T1–T6`)** AND **additional highlighted structural designs** (standalone or A/B vs. BESO 3D
    Pareto), matching the technical-study anatomical standard (`Iso 3D -> XY / YZ (-X) / Corte A–A'`
    and/or native Studio 4K A/B plates + official metrics table + critical reading + provenance).
  - **Objective selection criteria for "projetos mais interessantes":**
    1. *Strict stiffness dominance:* $C_{\text{AB}} < C_{\text{BESO}}$ at matched or lower volume.
    2. *Morphological originality:* low volumetric overlap (`IoU < 0.25`) paired with winning score
       and `cc6 = 1`, `cb3d = 0`.
    3. *Non-canonical geometric stress tests:* keepout windows (`G3`, `T3`), inclined/multi-load 3D
       (`G1`, `T2`, `T6`), bridges (`G2`, `T5`), and unseen resolutions (`G4 48×24×12`, `T4 56×28×8`).
    4. *Diagnostic & negative autopsies:* instructive defeats or boundary phenomena (e.g., hanging
       chord vs. synchronized dual-chord, `G2` low-hollowness arch, `T5` premature `p_conn` veto).
    5. *Co-design / Studio showcase clarity:* standout 4K renders from `AlphaBuilder Studio`.

### 6. Pre-Blind, Frozen `T1–T6` & Final-Model Re-Evaluation Discipline
- **Before `blind_t1_t6_verdict.json` exists:** NEVER fabricate numbers, NEVER remove
  `\begin{pendenterevisao}` guards, and NEVER proclaim final victory. Keep provisional figures and
  templates clearly tagged (`PRÉ-CEGO` / `[[PENDENTE_POS_T1_T6:...]]`).
- **Original single-shot `T1–T6` record is immutable:** never overwrite, erase, or reclassify the
  historical single-shot blind evaluation of `v57_gen16_best` (`SHA-256 6c94db726271...`,
  `blind_t1_t6_verdict.json` + `blind_t1_t6_freeze_manifest.json`).
- **Mandatory re-evaluation of `T1–T6` if a DIFFERENT final manuscript model is selected:**
  - If the final model promoted for the TCC manuscript is **not** `v57_gen16_best` (as occurred
    with the promoted final manuscript champion **`v5.8c soup_C1_50`**, `SHA-256 e734e224...`,
    WiSE-FT 50/50 on `4,035` bit-exact Phase-1-invariant P2 adapters, `9/10` dev wins, `G2 = +0.8285
    > 0.8192`, `Combo = +0.6576`), we **MUST re-run the exact same frozen `T1–T6` suite**
    (`SHA-256 2f5fad4fc64c...`) on that final model using `scripts/run_t1_t6_final_model_eval.py`
    (wrapping official `scripts/evaluate_blind_suite_t1_t6.py --mode run-blind`, unchanged `v4.5`,
    `160` sims, `forbid_p1_remove=False`) into a **separate output directory** (e.g.,
    `blind_t1_t6_finalmodel/`), recording the final model's `SHA-256` and all artifact hashes.
  - **Honest scientific disclosure (non-negotiable):** report explicitly — both in the brief
    closing mention (`Subseção 4.5.3`) and in the linked supplementary PDF (`Apêndice A`) — that
    this run is a **post-opening re-evaluation of the same `T1–T6` suite on the final manuscript
    model** (since `T1–T6` was already opened once on `v57_gen16_best`, it is NOT a new virgin
    blind suite; the original `v57_gen16_best` verdict remains preserved unchanged).
  - If `v57_gen16_best` remains the final manuscript champion, **do not re-run `T1–T6`**.
- Follow [post_t1_t6_integration_checklist.md](./references/post_t1_t6_integration_checklist.md)
  end-to-end: audit `SHA-256` manifests, regenerate all 300-DPI figures/plates from final SQLite
  DBs + JSONs, update `Capítulo 4` (including the brief closing `Subseção 4.5.3` pointing to
  `Apêndice A`/`D`), `Capítulo 5`, `Resumo`/`Abstract` (still 1 page each!), `Apêndice B` (add
  `T1–T6` coordinates), `Apêndice D`, and `Apêndice A` Drive complements (`C1–C5` + `S1–S3`/`S4`).

### 7. Safe Editing, Humanizer & Visual/Page-Budget Audit Workflow
1. **Protect author versions:** never destructively overwrite `docs/tcc/manuscrito/` without clean
   Git commit history/diff review; draft structural changes via templates/patches first when data
   is pending.
2. **Prose polish:** apply `humanizer` principles across modified sections (eliminate AI tells,
   forced triads, dramatic closers, and inflated claims) while keeping exact numbers and citations.
3. **Compile, enforce `<= 50` hard gate & visually inspect:** compile `docs/tcc/manuscrito/main.tex`
   (`pdflatex` + `bibtex` + `pdflatex` ×2), confirm zero undefined refs/citations (`??`), confirm
   `Resumo` = 1 page, `Abstract` = 1 page, run the mandatory `pdftotext` page-interval audit
   printing explicit `Pré-textual`, `Textual (Cap. 1..5)` and `Pós-textual` ranges — **BLOCKING
   delivery if `textual_pages > 50`** — and visually inspect rendered PNGs (`pdftoppm` + `read_file`)
   before declaring ready.
