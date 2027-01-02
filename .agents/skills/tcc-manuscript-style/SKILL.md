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
  - Textual body editorial budget: **~50 textual pages** (`Introdução` through `Considerações
    Finais`); pre-textual (`Resumo` and `Abstract` strictly 1 page each) and post-textual
    (`Referências` + `Apêndices A–D`) sit outside this count.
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

### 3. Mandatory Body Structure for Results (`Capítulo 4`)
Once final results (`T1–T6`) close, `Capítulo 4 — Resultados e Discussão` MUST integrate directly
in the body — never relegated solely to external reports — the following ordered progression:
1. **Quantitative & Training/Progression Evidence:**
   - Verified tables (`S1–S6`, `G1–G4`, frozen blind `T1–T6`, FEM parity, warmup, lineage,
     bootstrap `IC 95%`, `cc6`/`cb3d`, FEM call efficiency, and post-champion audits).
   - Mandatory training/progression figures: lineage evolution (`Gen 0 -> champion` vs. BESO 3D
     Pareto), per-epoch training/validation dynamics & calibration, paired scores/bootstrap forest
     plot, `Compliance × Volume` Pareto frontier map, and Phase-2 step trajectories.
2. **In-Body Canonical Anatomical Atlas of Primary Scenarios:**
   - Multi-view plates strictly ordered **3D Isometric shaded mesh FIRST (leftmost)** followed by
     the three orthographic views (**Lateral `XY`**, **Front `YZ (-X)`**, **Mid-span `Corte A–A'`**).
   - A/B vertical pairing: **TOP row = AlphaBuild**, **BOTTOM row = BESO 3D Pareto** under equal
     voxel scale and camera framing.
   - Complement with real native `AlphaBuilder Studio` 4K/UI captures using exclusively official
     evaluation JSON metrics.
   - To respect the ~50-page textual budget, **replace** interim Gen 9/10 figures (`fig_r4_s1_s6`,
     `fig_r4_ood`, `fig_r2_evolution`) in place rather than stacking redundant versions.
3. **Out-of-Distribution (OOD) Limits & Motivation for `AlphaBuild Zero` (`Seção 4.5`):**
   - Separate explicitly the **development target regime** (compatible with training: `S1–S6` and `G1–G4`) from **severe OOD boundary tests** (`T1–T6`).
   - Frame OOD drops soberly as the **natural consequence of the initial biased curriculum** (warmup SIMP, Euler--Bernoulli scaffold, narrow load/BC distribution) and as **direct scientific motivation for `AlphaBuild Zero`** (bias-free curriculum learning across broad geometries/loads) — never as a "surprise" or "method failure", while reporting every negative delta and disconnection transparently.
   - Present a **fair 4-way same-physics comparison** (`AlphaBuild` vs. `BESO 3D Pareto` vs. `SIMP 3D` [continuous, naive `>0.5`, and fair volume-matched `bin_topv` with CG1 load halo] vs. equal-budget weak discrete baseline `EA-HC-64` [`(1+1)-ES` legal contiguous-patch hill-climber, 64 FEM calls] + `UGH-13%`) under identical mesh, BCs, 3D forces, `domain_mask`, CG1 load halo, FEM solver, and `R_v3.3`, demonstrating genuine learned structural physics above trivial/stochastic discrete search even OOD.
4. **Critical Engineering Discussion (`Seção 4.6`):**
   - Separate strict stiffness dominance from lean-mass Pareto operation, dissect defeats honestly,
     update literature comparison, computational breakeven, and empirical verdict on H1 and H2.

### 4. Mandatory Appendix of Projects (`Apêndice D`)
Preserve existing Appendices A (`Textos de Complemento Sugeridos`), B (`Hiperparâmetros e Cenários`),
and C (`Trechos de Código`) intact without renumbering, and add **`Apêndice D — Atlas Anatômico
Completo e Catálogo de Projetos Estruturais Selecionados`** (`\label{ap:atlas_projetos}`):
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
     chord vs. synchronized dual-chord, `G2` low-hollowness arch).
  5. *Co-design / Studio showcase clarity:* standout 4K renders from `AlphaBuilder Studio`.

### 5. Pre-Blind, Frozen `T1–T6` & Post-Blind Dev Discipline
- **Before `blind_t1_t6_verdict.json` exists:** NEVER fabricate numbers, NEVER remove
  `\begin{pendenterevisao}` guards, and NEVER proclaim final victory. Keep provisional figures and
  templates clearly tagged (`PRÉ-CEGO` / `[[PENDENTE_POS_T1_T6:...]]`).
- **After `T1–T6` executes:** keep the frozen blind record (`blind_t1_t6_verdict.json` +
  `blind_t1_t6_freeze_manifest.json`) immutable — never silently re-run or overwrite it with later
  dev checkpoints. Any subsequent focused dev run (e.g., `v5.8-MBB` targeting `G2_bridge_mbb` in
  the development regime) must be clearly documented as post-blind development refinement with its
  own provenance hash and explicit slot markers (`[[PENDENTE_V58_MBB:...]]`) until verified. Follow
  [post_t1_t6_integration_checklist.md](./references/post_t1_t6_integration_checklist.md)
  end-to-end: audit `SHA-256` manifests, regenerate all 300-DPI figures/plates from final SQLite
  DBs + JSONs, update `Capítulo 4` (including the 4-way OOD limits section), `Capítulo 5`,
  `Resumo`/`Abstract` (still 1 page each!), `Apêndice B` (add `T1–T6` coordinates), `Apêndice D`,
  and `Apêndice A` Drive complements.

### 6. Safe Editing, Humanizer & Visual Audit Workflow
1. **Protect author versions:** never destructively overwrite `docs/tcc/manuscrito/` without clean
   Git commit history/diff review; draft structural changes via templates/patches first when data
   is pending.
2. **Prose polish:** apply `humanizer` principles across modified sections (eliminate AI tells,
   forced triads, dramatic closers, and inflated claims) while keeping exact numbers and citations.
3. **Compile & measure:** compile `docs/tcc/manuscrito/main.tex` (`pdflatex` + `bibtex` + `pdflatex`
   ×2), confirm zero undefined refs/citations (`??`), confirm `Resumo` = 1 page, `Abstract` = 1
   page, textual body ≈ 50 pages, and visually inspect rendered PNGs (`pdftoppm` + `read_file`)
   before declaring ready.
