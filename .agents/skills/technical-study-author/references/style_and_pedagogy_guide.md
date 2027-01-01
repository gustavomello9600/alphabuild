# Style, Pedagogy & LaTeX Verification Guide

Reference manual for `technical-study-author`. Read selectively when drafting explanations for
domain specialists, formatting complex LaTeX tables, or running visual PDF inspections.

---

## 1. Domain-Bridging Pedagogy (Explaining Outside-Domain Terms)

When writing for a technical specialist (e.g., civil, mechanical, or electrical engineer) who knows
their own physical domain deeply but does not use ML frameworks or Python libraries daily:

1. **Lead with physical intuition, not jargon:**
   - Weak: *"Treinamos em AMP/DDP com SmoothL1 e KL sobre tensors BSR de PyAMG."*
   - Strong: *"Para acelerar o treino em duas placas gráficas dividindo cada lote de amostras (paralelismo de dados `DDP`), usamos precisão mista automática (`AMP`): contas pesadas rodam em 16 bits e o cálculo do erro permanece protegido em 32 bits (`float32`)."*
2. **Introduce every external concept on first use using a 3-beat rhythm:**
   - **What it is** in plain Portuguese/English -> **why we need it here** -> **technical name/acronym**.
3. **Never drop unexplained benchmark identifiers:**
   - Always clarify project stages (`Stage 3`, `Stage 5C`, `Gen 0`), checkpoints (`ep19`, `ep30`),
     metrics (`MAE`, `Dice`, `BCE`, `KL`, `SmoothL1`/Huber, Pearson `r`), hardware names
     (`Tesla T4`, `A100`, `H100`, `CUDA` vs. `TPU/XLA`), and scenario tags (`S1..S6`, `G1..G4`)
     the first time they appear.
4. **Keep repository symbols discreet:**
   - Cite file or function names in parentheses only where they help the reader cross-check the
     implementation, never turning paragraphs into code inventories.

---

## 2. Silent Causal Construction (Replacing "Eureka" Staging)

Instead of labeling a paragraph *"Momento Eureka"* or ending with *"Essa é a grande descoberta"*:

1. **Open with the concrete tension or unanswered question** left by the previous subsection.
2. **Show the first-principles formula or controlled test** with exact verified numbers.
3. **Place the supporting chart/table immediately next to the claim** and walk through what the
   reader sees directly in the axes or panels.
4. **State the logical consequence plainly** so the next section opens as its direct continuation.

---

## 3. Empirical vs. Modeled Transparency

- Audit every number against live files (scripts, SQLite databases, JSON histories, model
  instantiations) before drafting. Cross-check figures against prose so numbers printed inside PNG
  titles/legends never contradict the text.
- Whenever projecting future iterations or scaling laws, insert one discreet monochrome `notaclas`
  note explicitly separating **empirical measured baselines** from **modeled projections** and
  state falsifiable promote/hold/stop criteria.

---

## 4. Common LaTeX Pitfalls & Clean Fixes

| Pitfall | Symptom | Fix |
| :--- | :--- | :--- |
| Nested `$...$` inside `\text{...}` inside `$...$` inside `\resizebox` | `! Missing $ inserted` at `\end{tabular}}` | Write math directly without `\text{ ($...$)}`, e.g., `\,(z_c{=}2.99)` |
| Straight quotes `"` with `babel[brazilian]` | Babel shorthand eats following space (`"termo"palavra`) | Always use LaTeX quotes `` ``termo'' `` outside `\texttt` and `verbatim` |
| Long `\texttt{snake_case_flag}` in running prose | `Overfull \hbox` clipping past right margin | Add spaces around `=`, break into words, or place long CLI flags in `verbatim` |
| Long `\subsection{...}` titles in TOC | `Overfull \hbox` in `.toc` | Provide short TOC label: `\subsection[Short TOC Title]{Full Heading}` |
| Long `\section{...}` titles in `fancyhdr` | Left and right running headers collide | Place concise `\sectionmark{Parte X — Resumo}` right after `\section{...}` |
| Justified headings with long `\texttt{...}` | Ugly stretched whitespace (`badness 10000`) | Keep `\raggedright` inside `\titleformat{\section}` and `\subsection` |
| Colored `tcolorbox` or `breakable` short notes | Visual clutter or 1-line orphaned box splits | Use only non-breakable monochrome `notaclas` with white background and gray bar |
| Suite ranges inside `\texttt{S1--S6}` in XeLaTeX | Monospace font disables TeX ligatures and prints literal `--` | Write ranges in normal serif (`S1--S6`, `G1--G4`, `T1--T6`, `Corte A--A'`) so TeX renders proper en-dashes |
| Long repository paths in `\texttt{...}` | Severe `Overfull \hbox` past right margin | Use `\path{dir/file_name.ext}` (auto-breaks cleanly at `/` and `_`) |
| Numbered `\subsection` at end of document pushing 1 TOC line to page 2 | Orphan TOC entry at top of page 2 | Use `\subsection*{Rastreabilidade e reprodutibilidade dos artefatos}` (starred) |
| Orphan closing table on last page | Bare table alone on final page | Use `\usepackage{float}` + `\begin{table}[H]` followed by the compact traceability subsection |

---

## 5. Mandatory Visual & Anatomical Plate Checklist (300 DPI)

Before compiling any campaign or experimental study, verify the visual package against this checklist:

1. **Training & progression evidence (mandatory):**
   - Lineage plot (`Gen 0 -> champion`) with horizontal baseline references (`BESO 3D Pareto`), hollowness progression, and deficit-closure tracks.
   - Per-epoch training/validation dynamics (`train_loss`, `comb_val`, `val_sp_mae`) and internal checkpoint selection evidence (e.g., `P1–P4` proxy).
   - Paired scenario bars + diverging deltas (`±0.005` tie band), bootstrap `IC 95%` distributions/forest plot, `Compliance vs. Volume` Pareto map over exact `R_v3.3` isolines, and Phase-2 step trajectories + FEM budget.
2. **Canonical anatomical atlas (Isometric FIRST -> 3 Orthographic Views):**
   - **Column order (left -> right):** `(1) 3D Isometric shaded voxel mesh` -> `(2) Lateral XY` -> `(3) Front YZ (-X)` -> `(4) Mid-span Corte A–A'`.
   - **Row order for A/B plates:** **TOP = AlphaBuild** (blue/cyan); **BOTTOM = BESO 3D Pareto** (graphite/slate), identical scale and camera.
   - **Quality gates:** 300 DPI minimum, A4-compatible (`2480×3508` px standalone or full-width LaTeX plate), positive margins on all four sides, explicit rendering of keepout boxes (`G3`, `T3`) and non-canonical domain dimensions (`48×24×12`, `56×28×8`), and verified `cc6 = 1` / `cb3d = 0` sanity metrics.
   - **Native AlphaBuilder Studio prints:** when included, capture from the real compiled native binary and pair exclusively with official evaluation JSON metrics (never propagate unverified UI footer ratios).
3. **Visual inspection:** inspect **every PNG** with `read_file` before compiling LaTeX.

---

## 6. Visual PDF Inspection Checklist (`pdftoppm` + `read_file`)

After compiling with `tectonic -X compile <file>.tex` (or `xelatex` + `bibtex`):
1. Confirm compiler exit code `0`, zero undefined references/citations (`??`), and zero `Overfull \hbox` on body text or tables.
2. Render pages via `pdftoppm -png -r 120 <file>.pdf <scratch>/page`.
3. Inspect representative pages using `read_file`:
   - **Page 1 & TOC:** title alignment, metadata line, dot leaders, zero clipped TOC entries.
   - **Running headers across Parts:** clear breathing room between left title and right `\sectionmark`.
   - **Tables & equations:** zero overflow past margins, crisp `booktabs` horizontal rules, readable resized fonts.
   - **Figures & captions:** legible text inside charts, consistent numbering, clean spacing around floats.
   - **TikZ diagrams & notes:** clean monochrome lines, zero overlapping arrows or labels.
   - **Bibliography / final page:** cleanly formatted entries, zero broken URLs or `??` markers.
