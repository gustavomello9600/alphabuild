#!/usr/bin/env python3
"""Generate the Google Colab notebook for AlphaBuild v5.6 Gen 14-15 continuation."""
import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            "# AlphaBuild v5.6 Path A — Continuação no Google Colab (Gen 14–15)\n\n"
            "**Base:** commit `4bcccdf` (`--forbid-p1-remove` só no treino, eval duplo `best_ep`+`last`, "
            "inferência `v4.5` pura 100% BESO-free).\n"
            "**Estratégia:** rodar SQLite e checkpoints em `/content/work/` (NVMe local) e sincronizar "
            "automaticamente para o Google Drive (`MyDrive/alphabuild_colab/outputs/`) ao final de cada etapa."
        ),
        code_cell(
            "# 1. Montar Google Drive e verificar GPU\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "!nvidia-smi\n"
            "!lscpu | grep 'Model name\\|CPU(s):' | head -n 4"
        ),
        code_cell(
            "# 2. Configurar diretórios e clonar/atualizar repositório\n"
            "import os, shutil, pathlib\n\n"
            "DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/alphabuild_colab')\n"
            "WORK_ROOT  = pathlib.Path('/content/work')\n"
            "REPO_DIR   = pathlib.Path('/content/alphabuild')\n"
            "BRANCH     = 'feat/stage6-v44-gate-a'\n"
            "REPO_URL   = 'https://github.com/gustavomello9600/alphabuild.git'\n\n"
            "for p in [WORK_ROOT, WORK_ROOT/'checkpoints', WORK_ROOT/'replay', WORK_ROOT/'gen14', WORK_ROOT/'eval_gen13_best']:\n"
            "    p.mkdir(parents=True, exist_ok=True)\n\n"
            "if not (REPO_DIR/'.git').exists():\n"
            "    !git clone -b {BRANCH} {REPO_URL} {REPO_DIR}\n"
            "else:\n"
            "    %cd {REPO_DIR}\n"
            "    !git fetch origin && git checkout {BRANCH} && git pull --ff-only\n"
            "%cd {REPO_DIR}\n"
            "!git log -1 --oneline"
        ),
        code_cell(
            "# 3. Restaurar checkpoints e replay do Drive para disco local (/content/work)\n"
            "def copy_if_exists(src, dst):\n"
            "    src, dst = pathlib.Path(src), pathlib.Path(dst)\n"
            "    if src.exists():\n"
            "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "        shutil.copy2(src, dst)\n"
            "        print(f'[OK] {src.name} -> {dst} ({dst.stat().st_size/1024/1024:.2f} MB)')\n"
            "    else:\n"
            "        print(f'[MISSING] {src}')\n\n"
            "copy_if_exists(DRIVE_ROOT/'checkpoints/v56_gen13_best.pt', WORK_ROOT/'checkpoints/v56_gen13_best.pt')\n"
            "copy_if_exists(DRIVE_ROOT/'checkpoints/v56_gen13_last.pt', WORK_ROOT/'checkpoints/v56_gen13_last.pt')\n"
            "copy_if_exists(DRIVE_ROOT/'replay/selfplay_v56_gen13.db', WORK_ROOT/'replay/selfplay_v56_gen13.db')"
        ),
        code_cell(
            "# 4. Helper de backup atômico para o Google Drive\n"
            "import subprocess\n\n"
            "def sync_to_drive(local_dir: pathlib.Path, drive_subdir: str):\n"
            "    dst = DRIVE_ROOT / 'outputs' / drive_subdir\n"
            "    dst.mkdir(parents=True, exist_ok=True)\n"
            "    cmd = ['rsync', '-av', '--update', str(local_dir) + '/', str(dst) + '/']\n"
            "    print('[SYNC]', ' '.join(cmd))\n"
            "    subprocess.run(cmd, check=True)\n"
            "    print(f'[SYNC OK] -> {dst}')\n"
        ),
        md_cell(
            "## Etapa A (~35–45 min) — Avaliar `v56_gen13_best.pt` (época 1)\n"
            "Confirma se a época 1 (`comb_val_loss=0.6349`, `val_mae=0.0304`) recupera `S5/S6` frente ao `last` (época 6)."
        ),
        code_cell(
            "# Executar avaliação v4.5 pura em S1-S6 e OOD (ajuste o comando conforme o ambiente FEM instalado)\n"
            "!python3 -m scripts.eval_benchmark \\\n"
            "    --checkpoint /content/work/checkpoints/v56_gen13_best.pt \\\n"
            "    --out-dir /content/work/eval_gen13_best \\\n"
            "    --suite extended_and_ood \\\n"
            "    --num-simulations 160\n\n"
            "sync_to_drive(WORK_ROOT/'eval_gen13_best', 'eval_gen13_best')"
        ),
        md_cell(
            "## Etapa B (~2,5–3h) — Coleta da Gen 14 com `--forbid-p1-remove`\n"
            "Previne desconexão precoce de `bridge_mbb` (`G2`) na Fase 1 (apenas no treino; `v4.5` intacta)."
        ),
        code_cell(
            "# Coleta de 36 episódios da Gen 14 com --forbid-p1-remove e backup após conclusão\n"
            "!python3 scripts/run_selfplay_pipeline.py \\\n"
            "    --checkpoint /content/work/checkpoints/v56_gen13_best.pt \\\n"
            "    --episodes 36 \\\n"
            "    --forbid-p1-remove \\\n"
            "    --out-db /content/work/gen14/selfplay_v56_gen14.db \\\n"
            "    --stats-json /content/work/gen14/gen14_collection_audit.json\n\n"
            "sync_to_drive(WORK_ROOT/'gen14', 'gen14')"
        ),
        md_cell(
            "## Etapa C (~45–60 min) — Treino Gen 14 (LR menor + Early Stopping)\n"
            "- `lr = 9e-6` (metade do `1.8e-5` da Gen 13 para evitar overfitting após época 1);\n"
            "- `early_stopping_patience = 2`;\n"
            "- Salvar `best` e `last` e sincronizar imediatamente no Drive."
        ),
        code_cell(
            "# Placeholder configurável para o trainer v5.6 (single-GPU L4/T4 ou DDP se multi-GPU)\n"
            "print('Treino Gen 14: usar replay combinado selfplay_v56_gen13.db + selfplay_v56_gen14.db')\n"
            "print('Hiperparâmetros alvo: lr=9e-6, max_epochs=5, early_stopping_patience=2')\n"
            "# sync_to_drive(WORK_ROOT/'gen14', 'gen14')"
        ),
        md_cell(
            "## Etapa D (~45–60 min) — Avaliação dupla (`best` e `last`) vs. BESO 3D Pareto\n"
            "Meta BESO 3D Pareto: **`0,6235` (S1–S6) / `0,6128` (OOD) / `0,6182` (Combo)**."
        ),
        code_cell(
            "print('Avaliar v56_gen14_best.pt e v56_gen14_last.pt em S1-S6 e OOD (inferência v4.5 pura)')\n"
            "print('Sincronizar JSONs/DBs/checkpoints para MyDrive/alphabuild_colab/outputs/gen14/')"
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out_path = Path("notebooks/alphabuilder_v56_colab_gen14_gen15.ipynb")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
