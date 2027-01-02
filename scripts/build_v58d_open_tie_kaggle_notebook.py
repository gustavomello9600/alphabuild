#!/usr/bin/env python3
"""Generate contingency Kaggle notebook `notebooks/alphabuilder-v5-8d-open-tie-gen17.ipynb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NB = REPO_ROOT / "notebooks" / "alphabuilder-v5-8d-open-tie-gen17.ipynb"


def md_cell(text: str) -> Dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(code: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook() -> Dict:
    cells: List[Dict] = [
        md_cell(
            "# AlphaBuild Stage 6 `v5.8d` — On-Distribution Pure-P1 Open-Tie Collection + P2-Only Adapters (`G2_bridge_mbb`)\n\n"
            "**Quando executar:** contingência caso `v5.8c` (zero-coleta) fique abaixo do BESO 3D Pareto em `G2_bridge_mbb` (`0,819189`) devido ao *domain shift* na entrada da Fase 2 (passo 27 com tirante aberto na `v4.5` vs. arco já semi-fechado na coleta `v5.8`).\n\n"
            "**Diferencial científico da `v5.8d`:**\n"
            "1. Executa o **mesmo runner** `scripts/run_v58c_p2_only_kaggle.py`, ativando `--collect-open-tie-mbb 6` (2×3 episódios em 2×T4, ~1h15): **Fase 1 100% pura on-policy** (sem `--v51-bp-p1-guide`, sem `--forbid-p1-remove`, idêntica à `v4.5` → entra na Fase 2 no arco aberto real do passo 27) + **torneio tied-arch apenas na Fase 2** (`--v58-mbb-tie-tournament`, com inicialização preguiçosa do blueprint de Euler–Bernoulli somente ao entrar na Fase 2);\n"
            "2. Treina **Arm C1 (`p2_adapters_exact`, 4.035 params, Fase 1 100% bit-exata)** e **Arm C2 (`p2_adapters_and_value`, 12.613 params)** excluindo da política P1 apenas `selfplay_v58_mbb.db` (índice exato por nome, preservando a P1 pura do `open_tie`) + WiSE-FT Soups + screening G2 + avaliação oficial `S1–S6 || G1–G4`.\n"
            "3. **100% BESO-free no treino; inferência `v4.5` inalterada; `T1–T6` intocada.**"
        ),
        code_cell(
            "# 1. Verificar GPUs T4, clonar branch feat/stage6-v44-gate-a e rodar testes unitários\n"
            "import os, pathlib, subprocess, sys\n\n"
            "subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=True)\n"
            "REPO_DIR = pathlib.Path('/kaggle/working/alphabuild')\n"
            "BRANCH   = 'feat/stage6-v44-gate-a'\n"
            "REPO_URL = 'https://github.com/gustavomello9600/alphabuild.git'\n\n"
            "if not (REPO_DIR / '.git').exists():\n"
            "    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, REPO_URL, str(REPO_DIR)], check=True)\n"
            "else:\n"
            "    subprocess.run(['git', 'fetch', 'origin', BRANCH], cwd=str(REPO_DIR), check=True)\n"
            "    subprocess.run(['git', 'checkout', BRANCH], cwd=str(REPO_DIR), check=True)\n"
            "    subprocess.run(['git', 'pull', '--ff-only'], cwd=str(REPO_DIR), check=True)\n\n"
            "os.chdir(str(REPO_DIR))\n"
            "subprocess.run(['git', 'log', '-1', '--oneline'], check=True)\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyamg', 'scipy', 'einops', 'monai', 'timm', 'tqdm', 'pytest'], check=True)\n"
            "subprocess.run([sys.executable, '-m', 'pytest', 'tests/unit/test_v58_mbb.py', '-v'], check=True)"
        ),
        code_cell(
            "# 2. Auditar artefatos montados em /kaggle/input\n"
            "import pathlib\n\n"
            "required = ['v57_gen16_best.pt', 'selfplay_v58_mbb.db', 'warmup_v3_3_kaggle.db']\n"
            "optional = ['selfplay_v56_gen14.db', 'selfplay_v57_gen15.db', 'selfplay_v57_gen16.db', 'split_v3_3.json']\n"
            "found = {}\n"
            "for root in [pathlib.Path('/kaggle/input'), pathlib.Path('/kaggle/working')]:\n"
            "    if not root.exists():\n"
            "        continue\n"
            "    for pat in required + optional:\n"
            "        if pat in found:\n"
            "            continue\n"
            "        hits = sorted(root.rglob(pat))\n"
            "        if hits:\n"
            "            found[pat] = hits[0]\n"
            "            print(f'[FOUND] {pat:24s} -> {hits[0]} ({hits[0].stat().st_size/1e6:.1f} MB)')\n"
            "missing = [p for p in required if p not in found]\n"
            "assert not missing, f'Missing required inputs: {missing}'"
        ),
        code_cell(
            "# 3. Executar pipeline v5.8d (--collect-open-tie-mbb 6 + Arm C1 P2-exact + Arm C2 + Soups + G2 Screen + Full Dev Eval)\n"
            "import subprocess, sys\n\n"
            "cmd = [\n"
            "    sys.executable, 'scripts/run_v58c_p2_only_kaggle.py',\n"
            "    '--work-dir', '/kaggle/working/v58d_opentie_work',\n"
            "    '--search-roots', '/kaggle/input,/kaggle/working',\n"
            "    '--collect-open-tie-mbb', '6',\n"
            "    '--epochs', '3',\n"
            "    '--batch-size', '24',\n"
            "    '--min-epoch-samples', '6000',\n"
            "    '--max-full-eval-cands', '2',\n"
            "    '--seed', '5847',\n"
            "]\n"
            "print('Running:', ' '.join(cmd), flush=True)\n"
            "subprocess.run(cmd, check=True)"
        ),
        code_cell(
            "# 4. Exibir veredito final v5.8d e artefatos gerados\n"
            "import json, pathlib\n\n"
            "v_path = pathlib.Path('/kaggle/working/v58d_opentie_work/v58c_eval/v58c_p2only_final_verdict.json')\n"
            "if v_path.exists():\n"
            "    print(json.dumps(json.loads(v_path.read_text()), indent=2))\n"
            "else:\n"
            "    print('Verdict JSON não encontrado ainda:', v_path)"
        ),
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
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(build_notebook(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
