#!/usr/bin/env python3
"""Generate self-contained Kaggle 2xT4 notebook `notebooks/alphabuilder-v5-8c-p2-only-gen17.ipynb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_NB = REPO_ROOT / "notebooks" / "alphabuilder-v5-8c-p2-only-gen17.ipynb"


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
            "# AlphaBuild Stage 6 `v5.8c` — Phase-1 Bit-Exact Invariant P2-Only Adapters (`G2_bridge_mbb`)\n\n"
            "**Objetivo:** superar diretamente o **BESO 3D Pareto** na ponte `G2_bridge_mbb` (`> 0,819189`) "
            "mantendo **10/10 conexões** e sem regredir `S1–S6`/`G1`/`G3`/`G4`, após `v5.8b` comprovar que "
            "qualquer perturbação em pesos compartilhados com a Fase 1 (`Arm A` e `Arm B`) desestabiliza a "
            "conexão de 27 passos da `Gen 16 best`.\n\n"
            "**Arquitetura da contingência `v5.8c` (zero recoleta, ~45–75 min em Kaggle 2×T4):**\n"
            "1. **Arm C1 (`p2_adapters_exact` — risco ZERO na Fase 1):** congela TODOS os 4.912.683 pesos compartilhados e treina **APENAS** `sed_enc_adapter.*` (`1.440`) + `sed_dec_adapter.*` (`1.440`) + `op_head.*` (`1.155`) = **4.035 parâmetros (`0,082%`)**, exclusivamente em passos reais de Fase 2 (`--phase-filter REFINEMENT`, `include_probes=False`, `--sed-input-prob 1.0`). Sob inferência `v4.5` inalterada (`sed_map=None`, `factored_policy=False`, `allow_stop_action=False` na Fase 1), **a Fase 1 é matematicamente 100% bit a bit idêntica à `v57_gen16_best`**.\n"
            "2. **Arm C2 (`p2_adapters_and_value` — braço exploratório):** além dos 4.035 parâmetros P2-exatos (`lr=2e-4`), destrava apenas a cauda escalar `factored_value_head.{log_compliance_head,value_head}` (`8.578` params a `lr=2e-6`, mantendo `encoder`, `blocks`, `decoder`, `policy_head`, `trunk`, `attn_score` e `conn_head` 100% congelados) com destilação pareada (`lambda_pair=3.5`) sobre `fem_probes` tied-arch `+0,888`.\n"
            "3. **Anchor L2-SP corrigido (`group_lr * lambda`):** decaimento proximal desacoplado escalado pelo `lr` vivo de cada grupo + WiSE-FT Model Soups com `v57_gen16_best` + screening puro `v4.5` em `G2` + avaliação oficial `S1–S6 || G1–G4`. **100% BESO-free no treino; inferência `v4.5` inalterada; `T1–T6` intocada.**"
        ),
        code_cell(
            "# 1. Verificar GPUs T4, clonar branch feat/stage6-v44-gate-a e rodar testes unitários v5.8c/L2-SP/P1-invariância\n"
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
            "# 2. Auditar artefatos montados em /kaggle/input (garantir selfplay_v58_mbb.db do output v5.8 + v58-mbb-inputs + warmup)\n"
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
            "# 3. Executar pipeline v5.8c (Arm C1 P2-exact 4035 params + Arm C2 P2-adapters+value + WiSE-FT Soups + G2 Screen + Full Dev Eval)\n"
            "import subprocess, sys\n\n"
            "cmd = [\n"
            "    sys.executable, 'scripts/run_v58c_p2_only_kaggle.py',\n"
            "    '--work-dir', '/kaggle/working/v58c_p2only_work',\n"
            "    '--search-roots', '/kaggle/input,/kaggle/working',\n"
            "    '--epochs', '3',\n"
            "    '--batch-size', '24',\n"
            "    '--min-epoch-samples', '6000',\n"
            "    '--max-full-eval-cands', '2',\n"
            "    '--seed', '5837',\n"
            "]\n"
            "print('Running:', ' '.join(cmd), flush=True)\n"
            "subprocess.run(cmd, check=True)"
        ),
        code_cell(
            "# 4. Exibir veredito final v5.8c e artefatos gerados\n"
            "import json, pathlib\n\n"
            "v_path = pathlib.Path('/kaggle/working/v58c_p2only_work/v58c_eval/v58c_p2only_final_verdict.json')\n"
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
