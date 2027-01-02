#!/usr/bin/env python3
"""Generate self-contained Kaggle 2xT4 notebook `notebooks/alphabuilder-v5-8b-mbb-gen17.ipynb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NB = REPO_ROOT / "notebooks" / "alphabuilder-v5-8b-mbb-gen17.ipynb"


def md_cell(text: str) -> Dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code_cell(code: str) -> Dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in code.splitlines()]}


def build_notebook() -> Dict:
    cells: List[Dict] = [
        md_cell(
            "# AlphaBuild Stage 6 `v5.8b-MBB` — Anchored Surgical Retry (`G2_bridge_mbb`)\n\n"
            "**Objetivo:** superar diretamente o **BESO 3D Pareto** na ponte `G2_bridge_mbb` (`> 0,819189`) "
            "reaproveitando integralmente os 8/8 episódios tied-arch (`+0,888`, `hollow 44,7%`) já coletados em "
            "`selfplay_v58_mbb.db` (zero recoleta, ~1h25–1h35 total em Kaggle 2×T4).\n\n"
            "**Correções cirúrgicas sobre o diagnóstico de `v5.8` v3:**\n"
            "1. Elimina o pico multiplicativo de `15×` na Fase 1 (`--bc-policy-p2-only` + teto `<= 4.0` + clamp `blueprint_weights <= 2.5`);\n"
            "2. Preserva a conexão limpa de 27 passos da Fase 1 da `Gen 16 best` mascarando apenas a Fase 1 de `selfplay_v58_mbb.db` (`--p1-policy-exclude-db-indices 3`), mantendo 100% da Fase 2 tied-arch, `Value`, `log_C` e `fem_probes`;\n"
            "3. Restaura `--sp-hollow-exempt-bcs BRIDGE_MBB` e ancora os pesos em `v57_gen16_best.pt` via **L2-SP** (`--anchor-l2-lambda`);\n"
            "4. Executa **2 braços rápidos** (2 épocas, half-epoch saves `0.5, 1.0, 1.5, 2.0`): **Arm A** (modelo completo `lr=2e-6`, `L2-SP=3e-3`) e **Arm B** (`--freeze-encoder`, só decoder+heads `lr=4e-6`, `L2-SP=1e-3`) + **WiSE-FT Model Soups** com `Gen 16 best`;\n"
            "5. Screening puro `v4.5` em `G2` nos candidatos + avaliação completa `S1–S6 || G1–G4` no campeão. **100% BESO-free no treino; inferência `v4.5` inalterada; `T1–T6` intocada.**"
        ),
        code_cell(
            "# 1. Verificar GPUs 2xT4 e clonar/atualizar o repositório na branch feat/stage6-v44-gate-a\n"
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
            "# 2. Auditar artefatos montados em /kaggle/input (garantir selfplay_v58_mbb.db do output v3 + dataset v58-mbb-inputs + warmup)\n"
            "import pathlib\n\n"
            "for root in [pathlib.Path('/kaggle/input'), pathlib.Path('/kaggle/working')]:\n"
            "    if not root.exists():\n"
            "        continue\n"
            "    for pat in ['v57_gen16_best.pt', 'selfplay_v56_gen14.db', 'selfplay_v57_gen15.db', 'selfplay_v57_gen16.db', 'selfplay_v58_mbb.db', 'warmup_v3_3_kaggle.db', 'split_v3_3.json']:\n"
            "        hits = sorted(root.rglob(pat))\n"
            "        if hits:\n"
            "            print(f'[FOUND] {pat:24s} -> {hits[0]} ({hits[0].stat().st_size/1e6:.1f} MB)')"
        ),
        code_cell(
            "# 3. Executar pipeline completo v5.8b-MBB (Arm A L2-SP + Arm B Frozen-Enc + WiSE-FT Soups + G2 Screen + Full Dev Eval)\n"
            "import subprocess, sys\n\n"
            "cmd = [\n"
            "    sys.executable, 'scripts/run_v58b_mbb_kaggle.py',\n"
            "    '--work-dir', '/kaggle/working/v58b_mbb_work',\n"
            "    '--search-roots', '/kaggle/input,/kaggle/working',\n"
            "    '--epochs', '2',\n"
            "    '--batch-size', '24',\n"
            "    '--min-epoch-samples', '8000',\n"
            "    '--arm-a-lr', '2.0e-6',\n"
            "    '--arm-a-anchor-l2', '3.0e-3',\n"
            "    '--arm-b-lr', '4.0e-6',\n"
            "    '--arm-b-anchor-l2', '1.0e-3',\n"
            "    '--max-full-eval-cands', '2',\n"
            "    '--seed', '5827',\n"
            "]\n"
            "print('Running:', ' '.join(cmd), flush=True)\n"
            "subprocess.run(cmd, check=True)"
        ),
        code_cell(
            "# 4. Exibir veredito final v5.8b-MBB e artefatos salvos\n"
            "import json, pathlib\n\n"
            "v_path = pathlib.Path('/kaggle/working/v58b_mbb_work/v58b_eval/v58b_mbb_final_verdict.json')\n"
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
