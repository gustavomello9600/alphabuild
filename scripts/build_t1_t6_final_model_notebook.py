#!/usr/bin/env python3
"""Generate ready-to-run Kaggle notebook for post-opening T1-T6 re-evaluation on the final model."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NB = REPO_ROOT / "notebooks" / "alphabuilder-t1-t6-final-model-eval.ipynb"


def _md(lines: list[str]) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}


def _code(lines: list[str]) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in lines],
    }


def build_notebook() -> dict:
    cells = [
        _md([
            "# AlphaBuild — Reavaliação Oficial da Suíte Congelada `T1–T6` no Modelo Final do Manuscrito",
            "",
            "**Quando executar este caderno:** **SOMENTE** se o modelo final escolhido para o manuscrito TCC for **diferente** de `v57_gen16_best` (ex.: candidato promovido `v5.8c P2-only` / WiSE-FT `soup_C1_50` ou `armC1_ep3p0` que vença `G2_bridge_mbb` mantendo `10/10` conexões e `Combo >= 0,6510`). Se `v57_gen16_best` permanecer o campeão final, **não é necessário executar**.",
            "",
            "**Integridade científica e preservação histórica (`.agents/skills/tcc-manuscript-style/SKILL.md`):**",
            "- Usa exatamente o protocolo oficial congelado `scripts/evaluate_blind_suite_t1_t6.py --mode run-blind` (`v4.5` puro, `160` sims, `forbid_p1_remove=False`, `seed=2026`, suíte `SHA-256 = 2f5fad4fc64c...`);",
            "- Grava em diretório isolado (`/kaggle/working/blind_t1_t6_finalmodel`) — **jamais sobrescreve nem reclassifica** o disparo único histórico sobre `v57_gen16_best` (`SHA-256 = 6c94db726271...`);",
            "- Registra explicitamente `is_virgin_blind_suite = false` (`post_opening_final_model_reevaluation`), hashes `SHA-256` completos e confronto lado a lado com `v57_gen16_best` + 4 paradigmas (`BESO 3D`, `SIMP+H`, `EA-HC-64`, `UGH-13%`);",
            "- Reaproveita `beso3d_blind_t1_t6.json` apenas se validado pelo mesmo `blind_suite_sha256` (senão recalcula o BESO 3D em `T1–T6` automaticamente).",
        ]),
        _code([
            "# 1. Verificar GPU e sincronizar o repositório na branch feat/stage6-v44-gate-a",
            "import os, pathlib, subprocess, sys",
            "",
            "subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=True)",
            "REPO_DIR = pathlib.Path('/kaggle/working/alphabuild')",
            "BRANCH   = 'feat/stage6-v44-gate-a'",
            "REPO_URL = 'https://github.com/gustavomello9600/alphabuild.git'",
            "",
            "if not (REPO_DIR / '.git').exists():",
            "    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, REPO_URL, str(REPO_DIR)], check=True)",
            "else:",
            "    subprocess.run(['git', 'fetch', 'origin', BRANCH], cwd=str(REPO_DIR), check=True)",
            "    subprocess.run(['git', 'checkout', BRANCH], cwd=str(REPO_DIR), check=True)",
            "    subprocess.run(['git', 'pull', '--ff-only'], cwd=str(REPO_DIR), check=True)",
            "",
            "os.chdir(str(REPO_DIR))",
            "subprocess.run(['git', 'log', '-1', '--oneline'], check=True)",
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyamg', 'scipy', 'einops', 'monai', 'timm', 'tqdm', 'pytest'], check=True)",
            "subprocess.run([sys.executable, '-m', 'pytest', 'tests/unit/test_t1_t6_final_model_runner.py', '-v'], check=True)",
        ]),
        _code([
            "# 2. Configurar modelo final e auditar artefatos montados em /kaggle/input",
            "import pathlib",
            "",
            "# Preencha CHECKPOINT_PATH explicitamente OU deixe None para auto-seleção via v58c_p2only_final_verdict.json (aceita soups/soup_C1_50.pt e epochs)",
            "MODEL_LABEL          = None  # None -> auto-gera ex. 'v58c_final_soup_C1_50' a partir do veredito (ou defina string explícita)",
            "CHECKPOINT_PATH      = None  # ex.: '/kaggle/input/alphabuilder-v5-8c-p2-only-gen17/v58c_p2only_work/soups/soup_C1_50.pt'",
            "VERDICT_FILENAME     = 'v58c_p2only_final_verdict.json'  # auto-buscado sob /kaggle/input,/kaggle/working",
            "OUT_DIR              = '/kaggle/working/blind_t1_t6_finalmodel'",
            "DRY_RUN              = False  # Mude para True para validar hashes/guardas sem gastar GPU",
            "",
            "for root in [pathlib.Path('/kaggle/input'), pathlib.Path('/kaggle/working')]:",
            "    if not root.exists():",
            "        continue",
            "    for pat in ['v58c_p2only_final_verdict.json', 'v58b_mbb_final_verdict.json', 'beso3d_blind_t1_t6.json', 'blind_t1_t6_verdict.json', '*.pt']:",
            "        for hit in sorted(root.rglob(pat))[:40]:",
            "            print(f'[FOUND] {hit} ({hit.stat().st_size/1e6:.2f} MB)')",
        ]),
        _code([
            "# 3. Executar reavaliação oficial da suíte T1–T6 congelada no modelo final (out-dir isolado)",
            "import subprocess, sys",
            "",
            "cmd = [",
            "    sys.executable, 'scripts/run_t1_t6_final_model_eval.py',",
            "    '--out-dir', OUT_DIR,",
            "    '--search-roots', '/kaggle/input,/kaggle/working',",
            "    '--device', 'cuda',",
            "    '--num-simulations', '160',",
            "    '--max-phase1-steps', '80',",
            "    '--max-phase2-steps', '96',",
            "    '--beso-workers', '2',",
            "    '--seed', '2026',",
            "]",
            "if MODEL_LABEL:",
            "    cmd += ['--model-label', str(MODEL_LABEL)]",
            "elif CHECKPOINT_PATH:",
            "    cmd += ['--model-label', f'v58c_final_{pathlib.Path(CHECKPOINT_PATH).stem}']",
            "if CHECKPOINT_PATH:",
            "    cmd += ['--checkpoint', str(CHECKPOINT_PATH)]",
            "else:",
            "    cmd += ['--from-v58b-verdict', str(VERDICT_FILENAME)]",
            "if DRY_RUN:",
            "    cmd.append('--dry-run')",
            "",
            "print('Running:', ' '.join(cmd), flush=True)",
            "subprocess.run(cmd, check=True)",
        ]),
        _code([
            "# 4. Inspecionar registro transparente de reavaliação pós-abertura e listar artefatos",
            "import json, pathlib",
            "",
            "out = pathlib.Path(OUT_DIR)",
            "rec = out / 'final_model_t1_t6_reeval_record.json'",
            "if rec.exists():",
            "    print(json.dumps(json.loads(rec.read_text()), indent=2, ensure_ascii=False))",
            "else:",
            "    print('Registro não encontrado em:', rec)",
            "print('\\nArquivos gerados em', out)",
            "for p in sorted(out.glob('*')):",
            "    print(f'  {p.name:42s} {p.stat().st_size/1e6:7.2f} MB')",
        ]),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_NB} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
