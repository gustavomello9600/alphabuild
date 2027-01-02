---
name: technical-study-author
description: >-
  Use when authoring, updating, or auditing in-depth technical study reports, experimental
  campaign analyses, architecture/physics walkthroughs, or causal empirical diagnoses in paired
  Markdown and classic black-and-white LaTeX/PDF formats with 300-DPI training/progression charts,
  multi-view 3D+orthographic anatomical atlases, and full artifact traceability.
---

# Technical Study Author

Produce cohesive, first-principles technical study documents simultaneously in paired Markdown
(`.md`) and classic LaTeX (`.tex` -> `.pdf`) formats, grounded in verified code/data, training
progression evidence, and canonical multi-view anatomical plates.

## Core Principles

1. **Continuous Logical Structure (No Boilerplate Scaffolding):**
   Use the LaTeX `article` class organized into numbered logical Parts (`Parte I`, `Parte II`, ...)
   agreed upfront. Do not add formal thesis cover pages, dramatic prologues, or forced chapter page
   breaks. Include a dedicated visual atlas/appendix section whenever presenting multi-scenario
   structural results or notable designs.
2. **Silent Guidance to Insights:**
   Never announce insights with explicit labels (`Momento Eureka`, `Eureka`, `descoberta
   surpreendente`, `insight surpreendente`) or dramatic one-line closers. Build causal chains
   (`concrete question -> first principles -> derivation/experiment -> visual evidence ->
   inevitable consequence`) so the reader reaches realizations on their own.
3. **Classic, Restrained Black-and-White Typesetting:**
   Base every `.tex` file on [classic_study_preamble.tex](./resources/classic_study_preamble.tex):
   black text and headings with `\raggedright`, concise neutral-gray running headers via
   `\sectionmark`, clean `booktabs` tables, monochrome/graphite TikZ diagrams, and zero colored
   callout boxes (use at most one discreet white-background, thin-gray-left-border `notaclas`
   note when genuinely separating measured facts from modeled projections or marking pre-blind
   status). Reserve color strictly for charts, heatmaps, and 3D/orthographic field visualizations
   where color encodes real data.
4. **Domain-Bridging Explanations for Non-ML / Non-Software Specialists:**
   Anchor explanations in the reader's native domain (for example, structural/civil engineering:
   equilibrium, stiffness, moment of inertia, strain energy, boundary conditions, finite elements).
   On the first appearance of any external acronym, ML concept, or software library (`PyTorch`,
   `UFL`, `CG1`/`DG0`, `epoch`, `checkpoint`, `logits`, `softmax`, `RoPE`, `OOD`, `MAE`, `Dice`,
   `SQLite`, `Replay Buffer`, `AWR`), present: (1) intuitive physical or practical meaning in plain
   language, (2) why it is needed here, and only then (3) the technical term or acronym. Keep file
   paths and code symbols discreet (parenthetical cross-references only).
5. **Empirical Rigor, Physical Honesty & Pre-Blind Discipline:**
   Audit parameter counts, database row counts, training logs, evaluation JSONs, and BibTeX keys
   directly from live source files before drafting. Distinguish empirical measurements from
   modeled projections and explicitly flag pre-blind vs. frozen-blind (`T1–T6`) status. State
   physical sign conventions unambiguously (e.g., **lower compliance $C$ = stiffer structure**;
   percentage deltas relative to baseline B: $(A - B)/B \times 100\%$). Never invent numbers or
   proclaim final victory before the blind verdict executes.

## Mandatory Visual & Data Standards (Permanent Project Standard)

Every experimental or campaign technical study MUST satisfy the following visual contract (see
[style_and_pedagogy_guide.md](./references/style_and_pedagogy_guide.md) for layout specifications):

### A. Training & Progression Evidence Charts (Mandatory)
- **Lineage evolution chart:** generation-by-generation progression (`Gen 0 -> current/champion`)
  with reference horizontal baselines (e.g., BESO 3D Pareto on `S1–S6`, `G1–G4`, `Combo`),
  inertia-barrier / hollowness progression, and resolution of chronic deficits.
- **Per-epoch training & selection dynamics:** `train_loss`, combined validation loss, `val_sp_mae`
  (or head metrics), epoch selection rationale (including overfitting/early-epoch superiority and
  internal proxy `P1–P4` screening).
- **Paired quantitative & statistical inference:** scenario-by-scenario paired bars + diverging
  delta chart (with explicit tie band, e.g., `±0.005`), paired bootstrap distributions (`10,000`
  resamples, `IC 95%`, `P(Δ > 0)`, `W/T/L`), Pareto trade-off map (`Compliance` vs. `Volume` over
  exact `R_v3.3` isolines), and Phase-2 step trajectories + FEM call budget.

### B. Canonical Multi-View Anatomical Atlas (Isometric FIRST -> Orthographic Triad)
All structural geometry plates MUST adhere to this exact visual grammar:
- **View order (left -> right):**
  1. **3D Isometric shaded voxel mesh FIRST** (real geometry extracted directly from SQLite/NPZ or
     native AlphaBuilder Studio 4K export, with supports, load vectors, and keepout boxes faithfully
     rendered).
  2. **Lateral view `XY`**.
  3. **Front view `YZ (-X)`** (looking from the load toward the supports).
  4. **Mid-span cross-section `Corte A–A'`** (at the occupied span midpoint, exposing internal
     hollowness and flanges/web).
- **A/B vertical pairing:** when comparing against a baseline, place the **candidate (`AlphaBuild`)
  on the TOP row** and the **reference baseline (`BESO 3D Pareto`) on the BOTTOM row**, aligned
  column-by-column under identical voxel scale and camera projection.
- **Resolution & print readiness:** minimum **300 DPI**, A4-compatible plates (`2480×3508` px for
  standalone sheets; `0.94–0.98\textwidth` full-width plates inside LaTeX), positive geometry
  margins on all four edges, zero overlapping titles/legends, and explicit annotations for
  keepout windows (`G3`, `T3`) and non-canonical resolutions (`G4 48×24×12`, `T4 56×28×8`).
- **Per-plate scientific card & honest reading:** display verified official metrics (`R`, `C`, `V`,
  `hol`, `cc6`, `cb3d`, `IoU`), explicitly distinguishing **strict stiffness dominance**
  ($C_{\text{AB}} < C_{\text{BESO}}$ at matched/lower $V$) from **lean-mass Pareto trade-offs**
  and honest defeats.
- **Visual appendix / overview gallery:** include a single-page overview gallery (e.g., `5×2`
  isometric grid) plus full detail plates for all evaluated scenarios and selected notable designs
  (standalone or A/B) in the atlas/appendix.

### C. Out-of-Distribution (OOD) Boundary & Fair Multi-Baseline Framing
Whenever a study evaluates out-of-distribution generalization or blind stress suites (`T1–T6`):
- **Regime separation (never conflate):** distinguish explicitly between the **development/in-curriculum target regime** (`S1–S6`, `G1–G4`) and **severe OOD boundary tests** (`T1–T6`: unseen multi-load 3D, double keepout, asymmetric multi-support, unseen resolutions).
- **Sober causal framing (zero melodrama):** frame OOD degradation honestly as the **natural consequence of initial curriculum and distribution boundaries** (pretrained warmup bias, analytical scaffolds, narrow load/BC coverage) and as **direct empirical motivation for bias-free curriculum learning (`AlphaBuild Zero`)** — never as a "surprise" or "fundamental failure of the method", while never hiding any negative score, disconnection, or defeat.
- **Same-physics 4-way baseline context:** benchmark under identical 3D mesh, BCs, forces, `domain_mask`, FEM solver (`fast_amg`), and `R_v3.3` against: (1) `AlphaBuild`, (2) `BESO 3D Pareto`, (3) `SIMP 3D` (reporting continuous, naive `>0.5`, AND fair volume-matched `bin_topv`), and (4) a **scientifically fair equal-budget weak discrete baseline** (`EA-HC-64`: `(1+1)-ES` Legal Contiguous-Patch Hill-Climber with 64 exact FEM calls matching/exceeding AlphaBuild's 16-scenario mean of 62.0 calls, iso-volume SWAP + ADD + REM mutations, exact CG1 load-halo protection, legal masks, and disconnect-safe filter, alongside `UGH-13%` equal-mass geodesic hull) to separate genuine learned structural physics from curriculum coverage limits.

### D. Terminology & Traceability
- Always distinguish **`AlphaBuild`** (the constructive optimization algorithm) from
  **`AlphaBuilder Studio`** (the Tauri v2 + Rust + Three.js desktop visualization/co-design app).
- Close every study with an unnumbered `\subsection*{Rastreabilidade e reprodutibilidade dos artefatos}`
  (using `\path{...}` to prevent margin overflow and keeping the TOC clean on page 1) listing the
  exact evaluation JSON/DB sources, compact versioned data snapshots (`.json`/`.npz`), figure
  generation script, commit SHA, and SHA-256 checksums.

## Step-by-Step Workflow

1. **Align Outline Before Writing (for broad or multi-part studies):**
   Confirm the ordered Part structure, pre-blind vs. final scope, and output paths before drafting.
2. **Audit Ground-Truth Data & Generate 300-DPI Figures:**
   Extract metrics, step trajectories, `cc6`/`cb3d`, `IoU`/`Dice`, and real binary 3D voxel grids
   directly from SQLite/JSON/NPZ files into compact reproducible snapshots. Run the reproducible
   figure script (300 DPI) covering all training/progression charts AND the isometric->orthographic
   anatomical atlas. Inspect **every generated PNG** with `read_file` to catch any text overlap,
   clipped geometry, or legend collision before touching LaTeX.
3. **Draft Paired `.md` and `.tex` Files:**
   Consult [style_and_pedagogy_guide.md](./references/style_and_pedagogy_guide.md) for
   domain-bridging patterns and LaTeX wrapping rules. Start `.tex` from
   [classic_study_preamble.tex](./resources/classic_study_preamble.tex), place `\sectionmark{...}`
   right after each major Part `\section{...}`, wrap wide tables in `\resizebox{\textwidth}{!}`,
   use normal serif text for suite ranges (`S1--S6`, `G1--G4`, `T1--T6` — never `\texttt{S1--S6}`),
   use `\path{...}` for long file paths, and place long CLI commands inside `verbatim` blocks.
4. **Run Automated Hygiene Audit & Humanizer Pass:**
   Run the bundled validator before compiling:
   ```bash
   python ./scripts/audit_study_doc.py <study.md> <study.tex> --figures-dir <figures_dir>
   ```
   Resolve every reported issue until exit code is `0`, and remove AI prose tells (forced triads,
   not-X-but-Y contrasts, dramatic one-line closers) while preserving exact numbers and LaTeX.
5. **Compile PDF (Multi-Pass) & Perform Visual Page Inspection:**
   Compile with `xelatex` (3 passes from clean state, or `tectonic -X compile`) until exit code
   `0`, **zero `Overfull \hbox`**, **zero undefined references (`??`)**, and **zero `Rerun`
   warnings**. Remove LaTeX build intermediates (`.aux`, `.log`, `.out`, `.toc`). Render pages via
   `pdftoppm -png -r 140 <study.pdf> <scratch_dir>/page` and inspect Page 1/TOC, Page 2, equations,
   tables, charts, anatomical plates, and the final page with `read_file`. Fix any orphan table,
   TOC spill, or clipped line and recompile.
6. **Deliver Cleanly:**
   Provide clickable `file:///` links to `.md`, `.tex`, `.pdf`, figure script, compact snapshots,
   verified page/figure/table counts, exact PDF `SHA-256`, and commit SHA.
