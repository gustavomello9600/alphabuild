#!/usr/bin/env python3
"""Generate the fully executable Google Colab notebook for AlphaBuild v5.6 Gen 14-15."""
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
            "# AlphaBuild v5.6 Path A — Execução Completa no Google Colab (Gen 14)\n\n"
            "**Base:** commit `4bcccdf` (`--forbid-p1-remove` só no treino, inferência `v4.5` pura 100% BESO-free).\n"
            "**Estratégia:** SQLite e checkpoints rodam em `/content/work/` (NVMe local) com sincronização "
            "automática para `MyDrive/alphabuild_colab/outputs/` ao final de cada etapa."
        ),
        code_cell(
            "# 1. Montar Google Drive e checar GPU/CPU\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "!nvidia-smi\n"
            "!lscpu | grep 'Model name\\|CPU(s):' | head -n 4"
        ),
        code_cell(
            "# 2. Clonar/atualizar repo e instalar dependências específicas do Colab\n"
            "import pathlib, shutil, subprocess, sys\n\n"
            "DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/alphabuild_colab')\n"
            "WORK_ROOT  = pathlib.Path('/content/work')\n"
            "REPO_DIR   = pathlib.Path('/content/alphabuild')\n"
            "BRANCH     = 'feat/stage6-v44-gate-a'\n"
            "REPO_URL   = 'https://github.com/gustavomello9600/alphabuild.git'\n\n"
            "for p in [\n"
            "    WORK_ROOT / 'checkpoints',\n"
            "    WORK_ROOT / 'replay',\n"
            "    WORK_ROOT / 'eval_gen13_best',\n"
            "    WORK_ROOT / 'gen14',\n"
            "    WORK_ROOT / 'gen14_train',\n"
            "    WORK_ROOT / 'eval_gen14_best',\n"
            "    WORK_ROOT / 'eval_gen14_last',\n"
            "]:\n"
            "    p.mkdir(parents=True, exist_ok=True)\n\n"
            "if not (REPO_DIR / '.git').exists():\n"
            "    !git clone -b {BRANCH} {REPO_URL} {REPO_DIR}\n"
            "else:\n"
            "    %cd {REPO_DIR}\n"
            "    !git fetch origin && git checkout {BRANCH} && git pull --ff-only\n"
            "%cd {REPO_DIR}\n"
            "!git log -1 --oneline\n"
            "!pip install -q pyamg scipy einops monai timm"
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
            "copy_if_exists(DRIVE_ROOT / 'checkpoints/v56_gen13_best.pt', WORK_ROOT / 'checkpoints/v56_gen13_best.pt')\n"
            "copy_if_exists(DRIVE_ROOT / 'checkpoints/v56_gen13_last.pt', WORK_ROOT / 'checkpoints/v56_gen13_last.pt')\n"
            "copy_if_exists(DRIVE_ROOT / 'replay/selfplay_v56_gen13.db', WORK_ROOT / 'replay/selfplay_v56_gen13.db')\n"
            "copy_if_exists(DRIVE_ROOT / 'replay/warmup_v3_3_kaggle.db', WORK_ROOT / 'replay/warmup_v3_3_kaggle.db')\n"
            "copy_if_exists(DRIVE_ROOT / 'replay/split_v3_3.json', WORK_ROOT / 'replay/split_v3_3.json')"
        ),
        code_cell(
            "# 4. Helpers reais: sync para o Drive e avaliação dupla v4.5 (S1-S6 + OOD)\n"
            "import json, torch\n\n"
            "def sync_to_drive(local_dir: pathlib.Path, drive_subdir: str):\n"
            "    dst = DRIVE_ROOT / 'outputs' / drive_subdir\n"
            "    dst.mkdir(parents=True, exist_ok=True)\n"
            "    cmd = ['rsync', '-av', '--update', str(local_dir) + '/', str(dst) + '/']\n"
            "    print('[SYNC]', ' '.join(cmd))\n"
            "    subprocess.run(cmd, check=True)\n"
            "    print(f'[SYNC OK] -> {dst}')\n\n"
            "def run_eval_pair(ckpt_path: pathlib.Path, tag: str, out_dir: pathlib.Path):\n"
            "    out_dir.mkdir(parents=True, exist_ok=True)\n"
            "    for suite, suffix in [('canonical', 'ext'), ('ood', 'ood')]:\n"
            "        cmd = [\n"
            "            sys.executable, 'scripts/evaluate_inference_scenarios.py',\n"
            "            '--checkpoint', str(ckpt_path),\n"
            "            '--prefix', f'{tag}_{suffix}',\n"
            "            '--checkpoint-version', f'{tag}-{suffix}',\n"
            "            '--db-path', str(out_dir / f'eval_{tag}_{suffix}.db'),\n"
            "            '--json-out', str(out_dir / f'eval_{tag}_{suffix}.json'),\n"
            "            '--device', 'cuda',\n"
            "            '--num-simulations', '160',\n"
            "            '--max-phase1-steps', '80',\n"
            "            '--max-phase2-steps', '96',\n"
            "            '--suite', suite,\n"
            "            '--fem-backend', 'fast_amg',\n"
            "            '--p2-stepped-batch',\n"
            "            '--v45-mcts',\n"
            "        ]\n"
            "        print(f'[EVAL {tag} {suite}]', ' '.join(cmd))\n"
            "        subprocess.run(cmd, check=True)\n"
            "    sync_to_drive(out_dir, out_dir.name)\n"
            "    print(f'[EVAL DONE] {tag}')\n"
        ),
        md_cell(
            "## Etapa A (~35–45 min) — Avaliar `v56_gen13_best.pt` (época 1)\n"
            "Usa o entrypoint real `scripts/evaluate_inference_scenarios.py` em `canonical` (S1–S6) e `ood` (G1–G4)."
        ),
        code_cell(
            "run_eval_pair(\n"
            "    WORK_ROOT / 'checkpoints/v56_gen13_best.pt',\n"
            "    'v56_gen13_best',\n"
            "    WORK_ROOT / 'eval_gen13_best',\n"
            ")"
        ),
        md_cell(
            "## Etapa B (~2,5–3h) — Coleta da Gen 14 com `--forbid-p1-remove`\n"
            "Impede ações `REMOVE` precoces na Fase 1 para destravar `bridge_mbb` (`G2`) — apenas no treino."
        ),
        code_cell(
            "cmd_collect = [\n"
            "    sys.executable, 'scripts/run_selfplay_pipeline.py',\n"
            "    '--_worker-shard',\n"
            "    '--checkpoint', str(WORK_ROOT / 'checkpoints/v56_gen13_best.pt'),\n"
            "    '--generation', '14',\n"
            "    '--episodes', '36',\n"
            "    '--shard-db', str(WORK_ROOT / 'gen14/selfplay_v56_gen14.db'),\n"
            "    '--shard-stats', str(WORK_ROOT / 'gen14/gen14_shard_stats.json'),\n"
            "    '--v45-mcts',\n"
            "    '--v50-train-tournament',\n"
            "    '--v51-bp-p1-guide',\n"
            "    '--v51-bp-source', 'neural_or_physics',\n"
            "    '--v55-sync-p1-chords',\n"
            "    '--v55-close-truss-tournament',\n"
            "    '--v56-arrival-sync',\n"
            "    '--forbid-p1-remove',\n"
            "    '--balanced-family-quota',\n"
            "    '--balanced-family-mode', 'v56',\n"
            "    '--num-simulations', '96',\n"
            "    '--max-phase1-steps', '100',\n"
            "    '--max-phase2-steps', '96',\n"
            "    '--resume-shard',\n"
            "]\n"
            "print('[COLLECT GEN14]', ' '.join(cmd_collect))\n"
            "subprocess.run(cmd_collect, check=True)\n"
            "sync_to_drive(WORK_ROOT / 'gen14', 'gen14')"
        ),
        md_cell(
            "## Etapa C (~45–60 min) — Treino da Gen 14 (`scripts/train_selfplay_step.py`)\n"
            "Detecção automática single-GPU (Colab L4/T4) ou DDP, com `lr=9e-6` e `epochs=5` "
            "(o trainer atual roda loop fixo em `--epochs` e salva `best_model.pt` automaticamente; `--resume` é suportado). "
            "**Requer `warmup_v3_3_kaggle.db` no Drive em `MyDrive/alphabuild_colab/replay/`.**"
        ),
        code_cell(
            "n_gpus = torch.cuda.device_count()\n"
            "launcher = (\n"
            "    ['torchrun', '--standalone', f'--nproc_per_node={n_gpus}', 'scripts/train_selfplay_step.py']\n"
            "    if n_gpus > 1\n"
            "    else [sys.executable, 'scripts/train_selfplay_step.py']\n"
            ")\n"
            "sp_dbs = f\"{WORK_ROOT / 'replay/selfplay_v56_gen13.db'},{WORK_ROOT / 'gen14/selfplay_v56_gen14.db'}\"\n"
            "train_out = WORK_ROOT / 'gen14_train'\n"
            "wu_db = WORK_ROOT / 'replay/warmup_v3_3_kaggle.db'\n"
            "assert wu_db.exists(), f'Falta {wu_db} (subir warmup_v3_3_kaggle.db para MyDrive/alphabuild_colab/replay/)'\n"
            "split_json = WORK_ROOT / 'replay/split_v3_3.json'\n"
            "cmd_train = launcher + [\n"
            "    '--init-checkpoint', str(WORK_ROOT / 'checkpoints/v56_gen13_best.pt'),\n"
            "    '--selfplay-dbs', sp_dbs,\n"
            "    '--warmup-db', str(wu_db),\n"
            "    '--out-dir', str(train_out),\n"
            "    '--epochs', '5',\n"
            "    '--batch-size', '24',\n"
            "    '--lr', '9e-6',\n"
            "    '--selfplay-fraction', '1.0',\n"
            "    '--lambda-policy', '1.0',\n"
            "    '--lambda-value', '2.5',\n"
            "    '--lambda-bp', '0.55',\n"
            "    '--lambda-log-c', '0.50',\n"
            "    '--lambda-op', '0.35',\n"
            "    '--huber-beta', '0.05',\n"
            "    '--lambda-pair', '2.0',\n"
            "    '--pair-batch-size', '16',\n"
            "    '--sed-input-prob', '0.50',\n"
            "    '--allow-p1-remove',\n"
            "    '--enable-sp-blueprint',\n"
            "    '--sp-require-multisup',\n"
            "    '--bp-empty-aux-prob', '0.50',\n"
            "    '--lambda-bp-empty', '0.80',\n"
            "    '--eval-bp-empty',\n"
            "    '--resume',\n"
            "    '--seed', '1400',\n"
            "]\n"
            "if split_json.exists():\n"
            "    cmd_train.extend(['--split-json', str(split_json)])\n"
            "print('[TRAIN GEN14]', ' '.join(cmd_train))\n"
            "subprocess.run(cmd_train, check=True)\n"
            "shutil.copy2(train_out / 'best_model.pt', WORK_ROOT / 'checkpoints/v56_gen14_best.pt')\n"
            "shutil.copy2(train_out / 'last_model.pt', WORK_ROOT / 'checkpoints/v56_gen14_last.pt')\n"
            "sync_to_drive(train_out, 'gen14_train')\n"
            "sync_to_drive(WORK_ROOT / 'checkpoints', 'checkpoints_local')"
        ),
        md_cell(
            "## Etapa D (~60–80 min) — Avaliação dupla da Gen 14 (`best` e `last`) vs. BESO 3D Pareto\n"
            "Meta BESO 3D Pareto: **`0,6235` (S1–S6) / `0,6128` (OOD) / `0,6182` (Combo)**."
        ),
        code_cell(
            "run_eval_pair(WORK_ROOT / 'checkpoints/v56_gen14_best.pt', 'v56_gen14_best', WORK_ROOT / 'eval_gen14_best')\n"
            "run_eval_pair(WORK_ROOT / 'checkpoints/v56_gen14_last.pt', 'v56_gen14_last', WORK_ROOT / 'eval_gen14_last')"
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
