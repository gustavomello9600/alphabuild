#!/usr/bin/env python3
"""
Mixed Replay-Buffer DDP Fine-Tuning Step for AlphaBuilder v4.0 Stage 6 Self-Play.

Combines:
- Accumulated Self-Play `game_steps` + counterfactual `fem_probes` (policy w/ advantage gate,
  real FEM `value_target`, `log10(C)`, connectivity, optional `domain_mask` & `sed_map`)
- Warmup anchor subset (`warmup_v3_3_kaggle.db` + `split_v3_3.json`) preserving Blueprint geometry
- `BucketedResolutionBatchSampler` + `D4 x Z2 = 16x` symmetries for Tier-3 multi-resolution
- Dual validation tracking (`val_selfplay` + `val_warmup`) to verify OOD calibration without forgetting
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphabuilder.src.neural.dataset import TopologyDatasetV31, make_symmetry_collate_fn
from alphabuilder.src.neural.model import build_model
from alphabuilder.src.neural.phys_uvit import PhysUViT3D
from alphabuilder.src.logic.selfplay.v57_training import stratified_train_val_game_split
from alphabuilder.src.neural.selfplay_dataset import (
    BucketedResolutionBatchSampler,
    CounterfactualPairDataset,
    MixedReplayDataset,
    SelfPlayDataset,
    collect_game_ids_from_dbs,
)
from alphabuilder.src.neural.trainer import (
    blueprint_loss,
    compute_blueprint_dice,
    compute_connectivity_accuracy,
    compute_log_c_mae,
    compute_policy_top1_accuracy,
    compute_total_loss,
    counterfactual_pairwise_loss,
)


def _setup_distributed() -> Tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if world_size > 1 and local_rank >= 0:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world_size
    return False, 0, 0, 1


def _detect_device(local_rank: int, is_distributed: bool, requested: str = "auto") -> torch.device:
    if requested != "auto":
        if requested == "cuda" and is_distributed:
            return torch.device("cuda", local_rank)
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank) if is_distributed else torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _make_pbar(iterable, desc: str, enabled: bool):
    is_tty = bool(getattr(sys.stderr, "isatty", lambda: False)())
    return tqdm(
        iterable,
        desc=desc,
        leave=False,
        disable=not enabled,
        mininterval=2.0 if is_tty else 45.0,
        maxinterval=90.0,
        ncols=100,
        dynamic_ncols=False,
        ascii=True,
    )


def _reduce_sums(values: List[float], device: torch.device, is_distributed: bool) -> List[float]:
    if not is_distributed:
        return values
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _normalize_eval_batch(batch: dict) -> dict:
    _, D, H, W = batch["state"].shape[1:]
    B = batch["state"].shape[0]
    if "domain_mask" not in batch:
        batch["domain_mask"] = torch.ones((B, 1, D, H, W), dtype=torch.float32)
    if "sed_target" not in batch:
        batch["sed_target"] = torch.zeros((B, 1, D, H, W), dtype=torch.float32)
    if "sed_mask" not in batch:
        batch["sed_mask"] = torch.zeros((B,), dtype=torch.float32)
    if "op_target" not in batch:
        batch["op_target"] = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float32).expand(B, -1).clone()
    if "op_mask" not in batch:
        batch["op_mask"] = torch.zeros((B,), dtype=torch.float32)
    if "policy_weight" not in batch:
        batch["policy_weight"] = torch.ones((B,), dtype=torch.float32)
    return batch


def _build_swa_checkpoint(
    epoch_ckpt_paths: List[Path],
    out_path: Path,
    last_k: int,
    base_cfg: dict,
) -> Optional[Path]:
    """
    Build unweighted Stochastic Weight Averaging (`swa_model.pt`) across the last `last_k`
    saved epoch checkpoints. `PhysUViT3D` uses GroupNorm/LayerNorm (zero BatchNorm), so
    exact parameter averaging requires no BN stat recalibration.
    """
    valid_paths = [p for p in epoch_ckpt_paths if p.exists() and zipfile.is_zipfile(p)]
    if last_k <= 1 or len(valid_paths) < 2:
        return None
    chosen = valid_paths[-int(last_k) :]
    acc: Dict[str, torch.Tensor] = {}
    epochs_used: List[int] = []
    n = len(chosen)
    for idx, p in enumerate(chosen):
        payload = torch.load(p, map_location="cpu", weights_only=False)
        sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
        epochs_used.append(int(payload.get("epoch", idx)) if isinstance(payload, dict) else idx)
        for k, v in sd.items():
            if not torch.is_tensor(v):
                continue
            if idx == 0:
                acc[k] = v.detach().clone().to(dtype=torch.float64 if v.is_floating_point() else v.dtype)
            elif v.is_floating_point():
                acc[k].add_(v.detach().to(dtype=torch.float64))
    avg_sd: Dict[str, torch.Tensor] = {}
    first_payload = torch.load(chosen[0], map_location="cpu", weights_only=False)
    first_sd = first_payload["model_state_dict"] if isinstance(first_payload, dict) and "model_state_dict" in first_payload else first_payload
    for k, v in acc.items():
        if v.is_floating_point():
            avg_sd[k] = (v / float(n)).to(dtype=first_sd[k].dtype)
        else:
            avg_sd[k] = v
    swa_payload = {
        "epoch": int(epochs_used[-1]),
        "swa_epochs": epochs_used,
        "model_state_dict": avg_sd,
        "metrics": {"swa_num_checkpoints": n, "swa_epochs": epochs_used},
        "val_loss": float("nan"),
        "config": dict(base_cfg),
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(swa_payload, tmp_path)
    os.replace(tmp_path, out_path)
    return out_path


def _build_sed_input_batch(
    t_sed: torch.Tensor,
    sed_mask: torch.Tensor,
    sed_input_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build gated (B, 2, D, H, W) SED input tensor and anti-leakage sed_mask."""
    use_sed_in = (sed_mask > 0.5) & (torch.rand_like(sed_mask) < float(sed_input_prob))
    sed_norm = PhysUViT3D.normalize_sed_log_tensor(t_sed)
    gate = use_sed_in.to(dtype=sed_norm.dtype).view(t_sed.shape[0], 1, 1, 1, 1).expand_as(sed_norm)
    sed_in_batch = torch.cat([gate, sed_norm * gate], dim=1)
    # Prevent target leakage: disable sed_head supervision on samples that receive SED as input
    eff_sed_mask = sed_mask * (1.0 - use_sed_in.to(dtype=sed_mask.dtype))
    return sed_in_batch, eff_sed_mask


def _run_pair_eval(
    model: nn.Module,
    pair_loader: DataLoader,
    device: torch.device,
    is_distributed: bool,
    use_amp: bool,
) -> Dict[str, float]:
    """Evaluate held-out counterfactual pairwise delta-value MAE and ranking accuracy."""
    model.eval()
    sum_loss = 0.0
    sum_dmae = 0.0
    sum_racc = 0.0
    cnt_r = 0.0
    sum_sib_acc = 0.0
    cnt_sib = 0.0
    n_pairs = 0.0
    with torch.no_grad():
        for pb in pair_loader:
            sa = pb["state_a"].to(device, non_blocking=True)
            sb = pb["state_b"].to(device, non_blocking=True)
            dm = pb["domain_mask"].to(device, non_blocking=True)
            va_t = pb["val_a"].to(device, non_blocking=True)
            vb_t = pb["val_b"].to(device, non_blocking=True)
            lca_t = pb["log_c_a"].to(device, non_blocking=True)
            lcb_t = pb["log_c_b"].to(device, non_blocking=True)
            lcm = pb["log_c_mask"].to(device, non_blocking=True)
            is_sib = pb["is_sibling"].to(device, non_blocking=True)
            bs = int(sa.shape[0])
            s_both = torch.cat([sa, sb], dim=0)
            dm_both = torch.cat([dm, dm], dim=0)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, p_val, aux = model(s_both, domain_mask=dm_both, return_aux=True, compute_sed=False)
                pva, pvb = p_val[:bs], p_val[bs:]
                plca = aux["log_compliance"][:bs]
                plcb = aux["log_compliance"][bs:]
                _, pm = counterfactual_pairwise_loss(
                    pva, pvb, va_t, vb_t, plca, plcb, lca_t, lcb_t, log_c_mask=lcm
                )
            sum_loss += pm["pair_loss"] * bs
            sum_dmae += pm["pair_delta_mae"] * bs
            sum_racc += pm["pair_rank_acc"] * pm["pair_rank_count"]
            cnt_r += pm["pair_rank_count"]
            n_pairs += float(bs)
            sib_m = (is_sib > 0.5) & ((va_t.reshape(-1) - vb_t.reshape(-1)).abs() >= 0.0005)
            if sib_m.any():
                dp = pva.float().reshape(-1)[sib_m] - pvb.float().reshape(-1)[sib_m]
                dt = va_t.float().reshape(-1)[sib_m] - vb_t.float().reshape(-1)[sib_m]
                sum_sib_acc += float(((dp > 0.0) == (dt > 0.0)).float().sum().item())
                cnt_sib += float(sib_m.sum().item())
    red = _reduce_sums([sum_loss, sum_dmae, sum_racc, cnt_r, sum_sib_acc, cnt_sib, n_pairs], device, is_distributed)
    sum_loss, sum_dmae, sum_racc, cnt_r, sum_sib_acc, cnt_sib, n_pairs = red
    denom = max(n_pairs, 1.0)
    return {
        "pair_loss": sum_loss / denom,
        "pair_delta_mae": sum_dmae / denom,
        "pair_rank_acc": (sum_racc / cnt_r) if cnt_r > 0 else 0.0,
        "pair_sibling_rank_acc": (sum_sib_acc / cnt_sib) if cnt_sib > 0 else 0.0,
        "pair_count": n_pairs,
        "sibling_count": cnt_sib,
    }


FREEZE_MODES = ("none", "encoder", "p2_adapters_exact", "p2_adapters_and_value")
P2_EXACT_ADAPTER_PREFIXES = ("sed_enc_adapter.", "sed_dec_adapter.", "op_head.")
P2_VALUE_TAIL_PREFIXES = (
    "factored_value_head.log_compliance_head.",
    "factored_value_head.value_head.",
)
ENCODER_FREEZE_PREFIXES = ("encoder.", "load_encoder.", "phys_mlp.", "blocks.", "final_norm.")


def apply_freeze_policy(model: nn.Module, freeze_mode: str) -> Tuple[int, int, List[str]]:
    """
    Apply surgical module freezing policy to `PhysUViT3D`.

    Modes:
      - `none`: all parameters trainable.
      - `encoder`: freeze encoder + load_encoder + phys_mlp + Transformer blocks + final_norm.
      - `p2_adapters_exact`: freeze ALL 4.91M Phase-1-shared weights; train ONLY
        `sed_enc_adapter.*`, `sed_dec_adapter.*`, and `op_head.*` (4,035 params).
        Mathematically guarantees 100% BIT-EXACT Phase-1 invariance under pure v4.5 inference
        because `sed_input=None` and `factored_policy=False`/`allow_stop_action=False` in Phase 1.
      - `p2_adapters_and_value`: same 3 Phase-2-exact modules PLUS ONLY the scalar tail
        (`factored_value_head.log_compliance_head.*`, `factored_value_head.value_head.*`;
        keeps `trunk`, `attn_score`, `conn_head`, `encoder`, `blocks`, `decoder`, `policy_head` frozen).
    """
    if freeze_mode not in FREEZE_MODES:
        raise ValueError(f"Unknown freeze_mode '{freeze_mode}'; expected one of {FREEZE_MODES}")
    raw_m = model.module if hasattr(model, "module") else model
    trainable_names: List[str] = []
    n_frozen = 0
    n_trainable = 0

    for pname, p in raw_m.named_parameters():
        if freeze_mode == "none":
            req = True
        elif freeze_mode == "encoder":
            req = not pname.startswith(ENCODER_FREEZE_PREFIXES)
        elif freeze_mode == "p2_adapters_exact":
            req = pname.startswith(P2_EXACT_ADAPTER_PREFIXES)
        else:  # p2_adapters_and_value
            req = pname.startswith(P2_EXACT_ADAPTER_PREFIXES) or pname.startswith(P2_VALUE_TAIL_PREFIXES)
        p.requires_grad_(req)
        if req:
            n_trainable += p.numel()
            trainable_names.append(pname)
        else:
            n_frozen += p.numel()
    return n_frozen, n_trainable, trainable_names


def apply_decoupled_anchor_l2(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    anchor_params: Optional[Dict[str, torch.Tensor]],
    anchor_l2_lambda: float,
) -> float:
    """
    Decoupled AdamW-style proximal L2-SP pull toward `anchor_params` (outside autograd):
        p <- p + min(0.05, group_lr * anchor_l2_lambda) * (p_ref - p)

    Scaling by each parameter group's live scheduled `lr` matches exact decoupled weight decay
    centered at `theta_0` (fixing the unscaled raw-lambda decay bug in commit 71a6486, where
    raw alpha=3e-3/step decayed updates by exp(-3.3)=3.6% over 1100 steps).
    100% DDP-safe with `find_unused_parameters=True`.
    """
    if not (anchor_params and anchor_l2_lambda > 0.0):
        return 0.0
    raw_m = model.module if hasattr(model, "module") else model
    param_to_lr: Dict[int, float] = {}
    for grp in optimizer.param_groups:
        glr = float(grp.get("lr", 0.0))
        for gp in grp["params"]:
            param_to_lr[id(gp)] = glr
    fallback_lr = float(optimizer.param_groups[0].get("lr", 0.0)) if optimizer.param_groups else 0.0
    max_pull = 0.0
    with torch.no_grad():
        for pname, p in raw_m.named_parameters():
            if not p.requires_grad:
                continue
            ref = anchor_params.get(pname)
            if ref is None:
                continue
            glr = param_to_lr.get(id(p), fallback_lr)
            pull = min(0.05, glr * float(anchor_l2_lambda))
            if pull <= 0.0:
                continue
            if pull > max_pull:
                max_pull = pull
            p.data.add_(ref.to(device=p.device, dtype=p.dtype) - p.data, alpha=pull)
    return max_pull


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    is_distributed: bool,
    is_main: bool,
    use_amp: bool,
    lambda_policy: float,
    lambda_value: float,
    lambda_bp: float,
    lambda_log_c: float,
    lambda_conn: float,
    lambda_sed: float,
    lambda_op: float,
    grad_clip_norm: float,
    tag: str,
    sed_input_prob: float = 0.0,
    huber_beta: float = 0.2,
    pair_loader: Optional[DataLoader] = None,
    lambda_pair: float = 0.0,
    bp_empty_aux_prob: float = 0.0,
    lambda_bp_empty: float = 0.50,
    eval_bp_empty: bool = False,
    anchor_params: Optional[Dict[str, torch.Tensor]] = None,
    anchor_l2_lambda: float = 0.0,
    half_epoch_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    want_sed = lambda_sed > 0.0

    sum_loss = 0.0
    sum_pol = 0.0
    sum_val = 0.0
    sum_bp = 0.0
    sum_bp0 = 0.0
    cnt_bp0_loss = 0.0
    sum_lc = 0.0
    sum_conn = 0.0
    sum_sed = 0.0
    sum_mae = 0.0
    sum_top1 = 0.0
    cnt_top1 = 0.0
    sum_dice = 0.0
    cnt_dice = 0.0
    sum_bp0_dice = 0.0
    cnt_bp0_dice = 0.0
    sum_lc_mae = 0.0
    cnt_lc = 0.0
    sum_conn_acc = 0.0
    cnt_conn = 0.0
    n_samples = 0.0
    sum_pair_loss = 0.0
    sum_pair_racc = 0.0
    cnt_pair_r = 0.0
    n_pair_samples = 0.0

    bp0_pct = int(round(min(max(float(bp_empty_aux_prob), 0.0), 1.0) * 100.0))
    use_pairs = bool(is_train and pair_loader is not None and lambda_pair > 0.0 and len(pair_loader) > 0)
    pair_iter = iter(pair_loader) if use_pairs and pair_loader is not None else None
    n_main_batches = len(loader) if (use_pairs or half_epoch_cb is not None) else 0
    half_batch_idx = max(0, (n_main_batches // 2) - 1) if (is_train and half_epoch_cb is not None and n_main_batches >= 2) else -1
    half_saved = False
    n_pair_batches = len(pair_loader) if (use_pairs and pair_loader is not None) else 0
    pair_done = 0

    def _apply_decoupled_anchor_l2() -> None:
        if is_train and optimizer is not None and anchor_params and anchor_l2_lambda > 0.0:
            apply_decoupled_anchor_l2(model, optimizer, anchor_params, anchor_l2_lambda)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_idx, batch in enumerate(_make_pbar(loader, desc=tag, enabled=is_main)):
            batch = _normalize_eval_batch(batch)
            state = batch["state"].to(device, non_blocking=True)
            dm = batch["domain_mask"].to(device, non_blocking=True)
            t_pol = batch["policy"].to(device, non_blocking=True)
            t_val = batch["value"].to(device, non_blocking=True)
            legal_mask = batch["legal_mask"].to(device, non_blocking=True)
            pol_mask = batch["policy_mask"].to(device, non_blocking=True)
            t_bp = batch["blueprint"].to(device, non_blocking=True)
            bp_mask = batch["blueprint_mask"].to(device, non_blocking=True)
            t_lc = batch["log_compliance"].to(device, non_blocking=True)
            lc_mask = batch["compliance_mask"].to(device, non_blocking=True)
            t_conn = batch["conn_target"].to(device, non_blocking=True)
            conn_mask = batch["conn_mask"].to(device, non_blocking=True)
            t_sed = batch["sed_target"].to(device, non_blocking=True)
            sed_mask = batch["sed_mask"].to(device, non_blocking=True)
            t_op = batch["op_target"].to(device, non_blocking=True)
            op_mask = batch["op_mask"].to(device, non_blocking=True)
            pol_w = batch["policy_weight"].to(device, non_blocking=True) if is_train else None

            bs = float(state.shape[0])
            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            sed_in_batch: Optional[torch.Tensor] = None
            eff_sed_mask = sed_mask
            if sed_input_prob > 0.0:
                sed_in_batch, eff_sed_mask = _build_sed_input_batch(
                    t_sed, sed_mask, 1.0 if (not is_train) else sed_input_prob
                )

            with torch.amp.autocast("cuda", enabled=use_amp):
                fwd_kwargs = dict(domain_mask=dm, return_aux=True, compute_sed=want_sed)
                if sed_in_batch is not None:
                    fwd_kwargs["sed_input"] = sed_in_batch
                pred_pol, pred_val, aux = model(state, **fwd_kwargs)
                loss, m = compute_total_loss(
                    pred_policy=pred_pol,
                    pred_value=pred_val,
                    target_policy=t_pol,
                    target_value=t_val,
                    legal_mask=legal_mask,
                    policy_mask=pol_mask,
                    pred_blueprint=aux["blueprint"] if lambda_bp > 0.0 else None,
                    target_blueprint=t_bp,
                    blueprint_mask=bp_mask,
                    pred_log_c=aux["log_compliance"],
                    target_log_c=t_lc,
                    compliance_mask=lc_mask,
                    pred_conn_logit=aux["conn_logit"],
                    target_conn=t_conn,
                    conn_mask=conn_mask,
                    pred_sed_u=aux.get("sed_u") if want_sed else None,
                    target_sed=t_sed,
                    sed_mask=eff_sed_mask,
                    pred_op_logits=aux.get("op_logits"),
                    target_op=t_op,
                    op_mask=op_mask,
                    policy_weights=pol_w,
                    blueprint_weights=(torch.clamp(pol_w, max=2.5) if pol_w is not None else None),
                    lambda_policy=lambda_policy,
                    lambda_value=lambda_value,
                    lambda_bp=lambda_bp,
                    lambda_log_c=lambda_log_c,
                    lambda_conn=lambda_conn,
                    lambda_sed=lambda_sed,
                    lambda_op=lambda_op,
                    huber_beta=huber_beta,
                )

            if is_train and optimizer is not None:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    if grad_clip_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                _apply_decoupled_anchor_l2()

            sum_loss += m["loss"] * bs
            sum_pol += m["policy_loss"] * bs
            sum_val += m["value_loss"] * bs
            sum_bp += m["blueprint_loss"] * bs
            sum_lc += m["log_c_loss"] * bs
            sum_conn += m["conn_loss"] * bs
            sum_sed += m.get("sed_loss", 0.0) * bs
            sum_mae += float((pred_val.float() - t_val.float()).abs().sum().item())
            n_samples += bs

            # Option 2 (v5.2): DDP-lockstep empty-domain (step=0) Blueprint auxiliary step
            if (
                is_train
                and optimizer is not None
                and lambda_bp_empty > 0.0
                and bp0_pct > 0
                and (((batch_idx + 1) * bp0_pct) // 100 > (batch_idx * bp0_pct) // 100)
            ):
                state_empty = state.clone()
                state_empty[:, 0] = 0.0
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _, _, pred_bp0 = model(state_empty, domain_mask=dm, return_blueprint=True)
                    bp0_w = torch.clamp(pol_w, max=2.5) if pol_w is not None else None
                    bp0_t = blueprint_loss(pred_bp0, t_bp, blueprint_mask=bp_mask, sample_weights=bp0_w)
                    bp0_scaled = float(lambda_bp_empty) * bp0_t
                    # L2-SP anchor is intentionally applied only in the main loss backward.
                    # Adding a direct parameter graph here (auxiliary backward) makes DDP mark the same
                    # parameters ready twice and raises "Expected to mark a variable ready only once".
                if scaler is not None and use_amp:
                    scaler.scale(bp0_scaled).backward()
                    if grad_clip_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    bp0_scaled.backward()
                    if grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()
                valid_bp0_cnt = float((bp_mask > 0.5).sum().item())
                if valid_bp0_cnt > 0:
                    sum_bp0 += float(bp0_t.detach().item()) * valid_bp0_cnt
                    cnt_bp0_loss += valid_bp0_cnt

            if use_pairs and pair_iter is not None and optimizer is not None:
                while pair_done < n_pair_batches and (pair_done + 1) * max(1, n_main_batches) <= (batch_idx + 1) * n_pair_batches:
                    pb = next(pair_iter)
                    pair_done += 1
                    sa = pb["state_a"].to(device, non_blocking=True)
                    sb = pb["state_b"].to(device, non_blocking=True)
                    pdm = pb["domain_mask"].to(device, non_blocking=True)
                    va_t = pb["val_a"].to(device, non_blocking=True)
                    vb_t = pb["val_b"].to(device, non_blocking=True)
                    lca_t = pb["log_c_a"].to(device, non_blocking=True)
                    lcb_t = pb["log_c_b"].to(device, non_blocking=True)
                    lcm = pb["log_c_mask"].to(device, non_blocking=True)
                    pbs = int(sa.shape[0])
                    optimizer.zero_grad(set_to_none=True)
                    s_both = torch.cat([sa, sb], dim=0)
                    dm_both = torch.cat([pdm, pdm], dim=0)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, pv_both, p_aux = model(s_both, domain_mask=dm_both, return_aux=True, compute_sed=False)
                        p_loss_t, pm = counterfactual_pairwise_loss(
                            pv_both[:pbs],
                            pv_both[pbs:],
                            va_t,
                            vb_t,
                            p_aux["log_compliance"][:pbs],
                            p_aux["log_compliance"][pbs:],
                            lca_t,
                            lcb_t,
                            log_c_mask=lcm,
                        )
                        p_scaled = float(lambda_pair) * p_loss_t
                    if scaler is not None and use_amp:
                        scaler.scale(p_scaled).backward()
                        if grad_clip_norm > 0.0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        p_scaled.backward()
                        if grad_clip_norm > 0.0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                        optimizer.step()
                    sum_pair_loss += pm["pair_loss"] * pbs
                    sum_pair_racc += pm["pair_rank_acc"] * pm["pair_rank_count"]
                    cnt_pair_r += pm["pair_rank_count"]
                    n_pair_samples += float(pbs)

            if is_train and (not half_saved) and half_batch_idx >= 0 and batch_idx >= half_batch_idx and half_epoch_cb is not None:
                half_saved = True
                half_epoch_cb(batch_idx + 1, n_main_batches)

            if not is_train:
                top1 = compute_policy_top1_accuracy(pred_pol, t_pol, legal_mask=legal_mask, policy_mask=pol_mask)
                if top1 is not None:
                    cnt = float((pol_mask > 0.5).sum().item())
                    sum_top1 += top1 * max(1.0, cnt)
                    cnt_top1 += max(1.0, cnt)

                if aux.get("blueprint") is not None:
                    dice = compute_blueprint_dice(aux["blueprint"], t_bp, blueprint_mask=bp_mask)
                    if dice is not None:
                        cnt = float((bp_mask > 0.5).sum().item())
                        sum_dice += dice * max(1.0, cnt)
                        cnt_dice += max(1.0, cnt)

                if eval_bp_empty and float((bp_mask > 0.5).sum().item()) > 0:
                    raw_eval_m = model.module if hasattr(model, "module") else model
                    state_empty = state.clone()
                    state_empty[:, 0] = 0.0
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, _, pred_bp0 = raw_eval_m(state_empty, domain_mask=dm, return_blueprint=True)
                    dice0 = compute_blueprint_dice(pred_bp0, t_bp, blueprint_mask=bp_mask)
                    if dice0 is not None:
                        cnt0 = float((bp_mask > 0.5).sum().item())
                        sum_bp0_dice += dice0 * max(1.0, cnt0)
                        cnt_bp0_dice += max(1.0, cnt0)

                lc_mae = compute_log_c_mae(aux["log_compliance"], t_lc, compliance_mask=lc_mask)
                if lc_mae is not None:
                    cnt = float((lc_mask > 0.5).sum().item())
                    sum_lc_mae += lc_mae * max(1.0, cnt)
                    cnt_lc += max(1.0, cnt)

                c_acc = compute_connectivity_accuracy(aux["conn_logit"], t_conn, conn_mask=conn_mask)
                if c_acc is not None:
                    cnt = float((conn_mask > 0.5).sum().item())
                    sum_conn_acc += c_acc * max(1.0, cnt)
                    cnt_conn += max(1.0, cnt)

    red = _reduce_sums(
        [
            sum_loss, sum_pol, sum_val, sum_bp, sum_bp0, cnt_bp0_loss, sum_lc, sum_conn, sum_sed,
            sum_mae, sum_top1, cnt_top1, sum_dice, cnt_dice, sum_bp0_dice, cnt_bp0_dice,
            sum_lc_mae, cnt_lc, sum_conn_acc, cnt_conn, n_samples,
            sum_pair_loss, sum_pair_racc, cnt_pair_r, n_pair_samples,
        ],
        device,
        is_distributed,
    )
    (
        sum_loss, sum_pol, sum_val, sum_bp, sum_bp0, cnt_bp0_loss, sum_lc, sum_conn, sum_sed,
        sum_mae, sum_top1, cnt_top1, sum_dice, cnt_dice, sum_bp0_dice, cnt_bp0_dice,
        sum_lc_mae, cnt_lc, sum_conn_acc, cnt_conn, tot_n,
        sum_pair_loss, sum_pair_racc, cnt_pair_r, tot_pair_n,
    ) = red
    denom = max(tot_n, 1.0)
    out = {
        "loss": sum_loss / denom,
        "policy_loss": sum_pol / denom,
        "value_loss": sum_val / denom,
        "blueprint_loss": sum_bp / denom,
        "log_c_loss": sum_lc / denom,
        "conn_loss": sum_conn / denom,
        "sed_loss": sum_sed / denom,
        "value_mae": sum_mae / denom,
    }
    if cnt_bp0_loss > 0:
        out["bp0_loss"] = sum_bp0 / cnt_bp0_loss
    if tot_pair_n > 0:
        out["pair_loss"] = sum_pair_loss / tot_pair_n
        out["pair_rank_acc"] = (sum_pair_racc / cnt_pair_r) if cnt_pair_r > 0 else 0.0
    if cnt_top1 > 0:
        out["policy_top1_acc"] = sum_top1 / cnt_top1
    if cnt_dice > 0:
        out["blueprint_dice"] = sum_dice / cnt_dice
    if cnt_bp0_dice > 0:
        out["bp0_dice"] = sum_bp0_dice / cnt_bp0_dice
    if cnt_lc > 0:
        out["log_c_mae"] = sum_lc_mae / cnt_lc
    if cnt_conn > 0:
        out["conn_acc"] = sum_conn_acc / cnt_conn
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Self-Play Mixed Replay Fine-Tuning Step.")
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--selfplay-dbs", type=str, required=True, help="Comma-separated self-play SQLite DBs")
    parser.add_argument("--warmup-db", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--selfplay-fraction", type=float, default=0.60)
    parser.add_argument("--min-epoch-samples", type=int, default=12000)
    parser.add_argument("--lambda-policy", type=float, default=1.0)
    parser.add_argument("--lambda-value", type=float, default=2.0)
    parser.add_argument("--lambda-bp", type=float, default=0.25)
    parser.add_argument("--lambda-log-c", type=float, default=0.35)
    parser.add_argument("--lambda-conn", type=float, default=0.25)
    parser.add_argument("--lambda-sed", type=float, default=0.15)
    parser.add_argument("--lambda-op", type=float, default=0.20)
    parser.add_argument("--huber-beta", type=float, default=0.20)
    parser.add_argument("--lambda-pair", type=float, default=0.0)
    parser.add_argument("--pair-batch-size", type=int, default=16)
    parser.add_argument("--sed-input-prob", type=float, default=0.0)
    parser.add_argument("--allow-p1-remove", action="store_true", default=False, help="Keep valid_remove=1 in Phase-1 legal_mask so softmax actively suppresses P1 REMOVE logits when target_remove=0 (required on --forbid-p1-remove data!)")
    parser.add_argument(
        "--wu-bp-strategies",
        type=str,
        default="",
        help="Comma-separated warmup strategies allowed for blueprint_mask (e.g. 'FULL_DOMAIN' to exclude BEZIER).",
    )
    parser.add_argument("--enable-sp-blueprint", action="store_true", default=False)
    parser.add_argument("--sp-bp-top-quantile", type=float, default=0.50)
    parser.add_argument("--sp-bp-min-reward", type=float, default=0.25)
    parser.add_argument("--sp-bp-max-volume", type=float, default=0.22)
    parser.add_argument("--sp-bp-min-hollow", type=float, default=0.0, help="Min final hollow_ratio_xy required for self-play blueprint_head targets (v5.5)")
    parser.add_argument("--sp-policy-min-hollow", type=float, default=0.0, help="Min final hollow_ratio_xy required to keep Phase-2 policy targets (v5.5; Value/FEM probes preserved)")
    parser.add_argument("--sp-p1-policy-min-hollow", type=float, default=0.0, help="Min final hollow_ratio_xy required to keep Phase-1 GROWTH policy targets (v5.6; Value/FEM probes preserved)")
    parser.add_argument("--sp-hollow-exempt-bcs", type=str, default="", help="Comma-separated bc_types exempt from hollowness masking (e.g. 'BRIDGE_MBB' so solid bridges are never zeroed out)")
    parser.add_argument("--sp-require-multisup", action="store_true", default=False, help="Exclude legacy multi-support games (BRIDGE_MBB/DUAL_PAD) that failed to connect all supports from policy/BP supervision (v5.6)")
    parser.add_argument("--bp-empty-aux-prob", type=float, default=0.0)
    parser.add_argument("--lambda-bp-empty", type=float, default=0.50)
    parser.add_argument("--bp-head-lr-mult", type=float, default=1.0)
    parser.add_argument("--eval-bp-empty", action="store_true", default=False)
    # Stage 6 v5.7 training upgrades (all off by default for 100% backward compatibility)
    parser.add_argument("--awr-beta", type=float, default=0.0, help="Family-normalized AWR temperature (>0 enables return-weighted policy/BP, e.g. 0.15)")
    parser.add_argument("--awr-clip-min", type=float, default=0.25)
    parser.add_argument("--awr-clip-max", type=float, default=4.0)
    parser.add_argument("--episode-len-norm", action="store_true", default=False, help="Normalize policy gradient weight by 1/n_pol_steps per episode (fixes 96-step heavy-episode bias)")
    parser.add_argument("--db-recency-weights", type=str, default="", help="Optional comma-separated recency multipliers aligned with --selfplay-dbs (e.g. '0.6,1.0,1.5')")
    parser.add_argument("--multisup-p1-weight", type=float, default=1.0, help="Phase-1 GROWTH policy/op loss weight multiplier for multi-support BCs (BRIDGE_MBB, DUAL_PAD_CLAMP) (v5.7b)")
    parser.add_argument("--bc-policy-weights", type=str, default="", help="Optional comma-separated BC_TYPE:WEIGHT policy/op multipliers (e.g. 'BRIDGE_MBB:3.0') applied to Phase 2 (and Phase 1 unless --bc-policy-p2-only)")
    parser.add_argument("--bc-policy-p2-only", action="store_true", default=False, help="Apply --bc-policy-weights strictly to Phase-2 REFINEMENT (prevents Phase-1 gradient explosion, v5.8b)")
    parser.add_argument("--p1-policy-exclude-db-indices", type=str, default="", help="Optional comma-separated 0-based DB indices whose Phase-1 GROWTH policy targets are masked (keeps Phase 2, Value, Probes & BP intact, v5.8b)")
    parser.add_argument("--anchor-l2-lambda", type=float, default=0.0, help="Decoupled AdamW-style L2-SP anchor penalty (effective per-step pull = group_lr * lambda; e.g. 50.0 at lr=2e-6 -> 1e-4/step)")
    parser.add_argument("--freeze-encoder", action="store_true", default=False, help="Legacy alias for --freeze-mode encoder")
    parser.add_argument(
        "--freeze-mode",
        type=str,
        default="none",
        choices=list(FREEZE_MODES),
        help="Surgical freeze policy: none | encoder | p2_adapters_exact (4,035 P2-only params, bit-exact P1!) | p2_adapters_and_value (12,613 params)",
    )
    parser.add_argument(
        "--value-head-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for trainable factored_value_head tail parameters (useful in p2_adapters_and_value, e.g. 0.01)",
    )
    parser.add_argument(
        "--phase-filter",
        type=str,
        default="",
        choices=["", "GROWTH", "REFINEMENT"],
        help="Optional phase filter for SelfPlayDataset ('REFINEMENT' trains strictly on Phase-2 steps)",
    )
    parser.add_argument(
        "--no-include-probes",
        action="store_true",
        default=False,
        help="Exclude fem_probes from SelfPlayDataset (auto-enabled in p2_adapters_exact since probes have policy_mask=0 and op_mask=0)",
    )
    parser.add_argument("--save-half-epoch", action="store_true", default=False, help="Save mid-epoch checkpoint epoch_{N}_half.pt at 50%% of batches per epoch (v5.8b)")
    parser.add_argument("--strict-stop-filter", action="store_true", default=False, help="Block STOP op_target supervision on overweight/MAX_PHASE2_STEPS/low-hollow trajectories (v5.7)")
    parser.add_argument("--stop-max-volume", type=float, default=0.140)
    parser.add_argument("--stop-min-hollow", type=float, default=0.20)
    parser.add_argument("--stop-max-p2-steps", type=int, default=92)
    parser.add_argument("--stop-min-score", type=float, default=0.45)
    parser.add_argument("--td-lookahead-alpha", type=float, default=0.0, help="Optional Phase-2 multi-step value lookahead blend weight (0.0=disabled, e.g. 0.25)")
    parser.add_argument("--td-lookahead-horizon", type=int, default=4)
    parser.add_argument("--td-lookahead-gamma", type=float, default=0.97)
    parser.add_argument("--res-balance-alpha", type=float, default=0.0, help="Temperature upsampling for rare 3D resolution buckets (0.0=disabled, e.g. 0.40)")
    parser.add_argument("--res-max-repeat", type=int, default=6)
    parser.add_argument("--stratified-val-split", action="store_true", default=False, help="Stratify train/val game split by (bc_type, resolution) protecting rare buckets (v5.7)")
    parser.add_argument("--early-stopping-patience", type=int, default=0, help="Stop training after N epochs without improvement (0=disabled)")
    parser.add_argument("--early-stopping-metric", type=str, default="combined_val_loss", choices=["combined_val_loss", "val_mae"])
    parser.add_argument("--save-epoch-checkpoints", action="store_true", default=False, help="Save epoch_N.pt per epoch in out-dir for SWA/audit")
    parser.add_argument("--swa-last-k", type=int, default=0, help="Average the last K epoch checkpoints into swa_model.pt at end of training (0=disabled)")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume training from out-dir/last_model.pt + train_metrics.json if present")
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    is_distributed, rank, local_rank, world_size = _setup_distributed()
    is_main = rank == 0
    device = _detect_device(local_rank, is_distributed, args.device)
    use_amp = bool(device.type == "cuda")

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sp_paths = [Path(p.strip()) for p in args.selfplay_dbs.split(",") if p.strip()]
    all_games = collect_game_ids_from_dbs(sp_paths)
    if not all_games:
        raise RuntimeError(f"No self-play games found across {sp_paths}")

    if args.stratified_val_split:
        train_games, val_games = stratified_train_val_game_split(sp_paths, val_frac=0.15, seed=args.seed)
    else:
        rng = random.Random(args.seed)
        shuffled_games = list(all_games)
        rng.shuffle(shuffled_games)
        if len(shuffled_games) >= 4:
            n_val_g = max(1, int(round(0.15 * len(shuffled_games))))
            val_games = shuffled_games[:n_val_g]
            train_games = shuffled_games[n_val_g:]
        else:
            train_games = shuffled_games
            val_games = []

    db_rec_weights = (
        [float(x.strip()) for x in args.db_recency_weights.split(",") if x.strip()]
        if args.db_recency_weights.strip()
        else None
    )

    wu_bp_strats = [s.strip() for s in args.wu_bp_strategies.split(",") if s.strip()] or None
    wu_bp_muted = bool(wu_bp_strats and any(s.upper() == "NONE" for s in wu_bp_strats))
    hollow_exempt = [s.strip().upper() for s in args.sp_hollow_exempt_bcs.split(",") if s.strip()]
    bc_pol_weights: Dict[str, float] = {}
    for item in args.bc_policy_weights.split(","):
        item_s = item.strip()
        if not item_s:
            continue
        if ":" not in item_s:
            raise ValueError(f"Invalid --bc-policy-weights item '{item_s}' (expected BC_TYPE:WEIGHT)")
        k_bc, v_bc = item_s.split(":", 1)
        bc_pol_weights[k_bc.strip().upper()] = float(v_bc.strip())

    resolved_freeze_mode = "encoder" if (args.freeze_encoder and args.freeze_mode == "none") else args.freeze_mode
    resolved_phase_filter = args.phase_filter.strip() or None
    include_sp_probes = not bool(args.no_include_probes)
    if resolved_freeze_mode == "p2_adapters_exact":
        # Guard: in p2_adapters_exact ONLY sed_enc_adapter, sed_dec_adapter, and op_head are trainable.
        # Disable losses whose outputs don't flow through those modules AND exclude zero-policy fem_probes
        # so 100% of batches carry active Phase-2 policy + op_head + SED gradients!
        if is_main:
            print(
                "  [P2-ADAPTERS-EXACT] Bit-exact Phase-1 invariance active: forcing lambda_value/log_c/conn/bp/bp_empty/pair/sed = 0.0, "
                "include_probes = False, and sed_input_prob >= 1.0 (only policy + op losses train sed_enc_adapter, sed_dec_adapter, op_head).",
                flush=True,
            )
        args.lambda_value = 0.0
        args.lambda_log_c = 0.0
        args.lambda_conn = 0.0
        args.lambda_bp = 0.0
        args.lambda_bp_empty = 0.0
        args.lambda_pair = 0.0
        args.lambda_sed = 0.0
        include_sp_probes = False
        if args.sed_input_prob <= 0.0:
            args.sed_input_prob = 1.0
    elif resolved_freeze_mode == "p2_adapters_and_value":
        if is_main:
            print(
                "  [P2-ADAPTERS+VALUE] Keeping encoder/Transformer/decoder/policy_head/conn_head/trunk FROZEN; "
                "disabling bp/bp_empty/conn/sed losses.",
                flush=True,
            )
        args.lambda_bp = 0.0
        args.lambda_bp_empty = 0.0
        args.lambda_conn = 0.0
        args.lambda_sed = 0.0
        if args.sed_input_prob <= 0.0:
            args.sed_input_prob = 1.0

    sp_train = SelfPlayDataset(
        sp_paths,
        allowed_game_ids=train_games,
        augment=True,
        include_probes=include_sp_probes,
        phase_filter=resolved_phase_filter,
        zero_growth_remove=not args.allow_p1_remove,
        enable_selfplay_blueprint=args.enable_sp_blueprint,
        bp_top_quantile=args.sp_bp_top_quantile,
        bp_min_reward=args.sp_bp_min_reward,
        bp_max_volume=args.sp_bp_max_volume,
        bp_min_hollow=args.sp_bp_min_hollow,
        policy_min_hollow=args.sp_policy_min_hollow,
        p1_policy_min_hollow=args.sp_p1_policy_min_hollow,
        hollow_exempt_bcs=hollow_exempt,
        require_multisup_connected=args.sp_require_multisup,
        awr_beta=args.awr_beta,
        awr_clip_min=args.awr_clip_min,
        awr_clip_max=args.awr_clip_max,
        episode_len_norm=args.episode_len_norm,
        db_recency_weights=db_rec_weights,
        multisup_p1_weight=args.multisup_p1_weight,
        bc_policy_weights=bc_pol_weights or None,
        bc_p2_only=args.bc_policy_p2_only,
        p1_policy_exclude_db_indices=[
            int(x.strip()) for x in args.p1_policy_exclude_db_indices.split(",") if x.strip()
        ],
        strict_stop_filter=args.strict_stop_filter,
        stop_max_volume=args.stop_max_volume,
        stop_min_hollow=args.stop_min_hollow,
        stop_max_p2_steps=args.stop_max_p2_steps,
        stop_min_score=args.stop_min_score,
        td_lookahead_alpha=args.td_lookahead_alpha,
        td_lookahead_horizon=args.td_lookahead_horizon,
        td_lookahead_gamma=args.td_lookahead_gamma,
    )
    sp_val = (
        SelfPlayDataset(
            sp_paths,
            allowed_game_ids=val_games,
            augment=False,
            include_probes=include_sp_probes,
            phase_filter=resolved_phase_filter,
            zero_growth_remove=not args.allow_p1_remove,
            enable_selfplay_blueprint=args.enable_sp_blueprint,
            bp_top_quantile=1.0,
            bp_min_reward=args.sp_bp_min_reward,
            bp_max_volume=args.sp_bp_max_volume,
            bp_min_hollow=args.sp_bp_min_hollow,
            policy_min_hollow=0.0,
            p1_policy_min_hollow=0.0,
            hollow_exempt_bcs=hollow_exempt,
            require_multisup_connected=args.sp_require_multisup,
        )
        if val_games
        else None
    )

    wu_train = TopologyDatasetV31(
        args.warmup_db,
        augment=True,
        preload_to_ram=True,
        split_json=args.split_json,
        split="train" if args.split_json else None,
        bp_allowed_strategies=wu_bp_strats,
    )
    wu_val_full = (
        TopologyDatasetV31(
            args.warmup_db,
            augment=False,
            preload_to_ram=True,
            split_json=args.split_json,
            split="val",
            bp_allowed_strategies=wu_bp_strats,
        )
        if args.split_json
        else None
    )
    if wu_val_full is not None and len(wu_val_full) > 4096:
        val_rng = np.random.default_rng(args.seed)
        sub_idx = np.sort(val_rng.choice(len(wu_val_full), size=4096, replace=False)).tolist()
        wu_val = Subset(wu_val_full, sub_idx)
    else:
        wu_val = wu_val_full

    if args.num_workers >= 0:
        n_workers = args.num_workers
    elif device.type == "cuda":
        n_workers = 2
    else:
        n_workers = 0

    pair_train_ds = (
        CounterfactualPairDataset(sp_paths, allowed_game_ids=train_games, augment=True)
        if args.lambda_pair > 0.0
        else None
    )
    pair_val_ds = (
        CounterfactualPairDataset(sp_paths, allowed_game_ids=val_games, augment=False)
        if (args.lambda_pair > 0.0 and val_games)
        else None
    )

    if is_main:
        print("=" * 64)
        print(f"Stage 6 Self-Play Retraining | init={args.init_checkpoint.name} | device={device} (ranks={world_size})")
        print(f"  Self-Play games: {len(all_games)} (train={len(train_games)}, val={len(val_games)})")
        print(f"  Self-Play samples: train={len(sp_train):,}, val={len(sp_val) if sp_val else 0:,} ({sp_train.get_memory_usage_mb():.1f} MB)")
        if pair_train_ds is not None:
            print(f"  Counterfactual pairs: train={len(pair_train_ds):,}, val={len(pair_val_ds) if pair_val_ds else 0:,} | lambda_pair={args.lambda_pair} | huber_beta={args.huber_beta}")
        print(f"  Warmup anchor: train={len(wu_train):,}, val_sub={len(wu_val) if wu_val else 0:,}")
        print(f"  Mix={args.selfplay_fraction:.0%}/{1-args.selfplay_fraction:.0%} | lr={args.lr:.2e} | epochs={args.epochs} | lambda_sed={args.lambda_sed} | sed_in_prob={args.sed_input_prob}")
        if wu_bp_strats or args.enable_sp_blueprint or args.bp_empty_aux_prob > 0.0:
            print(
                f"  Blueprint Option-2: wu_bp={wu_bp_strats or 'ALL'} | sp_bp={args.enable_sp_blueprint} "
                f"(eligible={sp_train.bp_eligible_games_count}, min_hol={args.sp_bp_min_hollow:.2f}, by_bc={sp_train.bp_eligible_by_bc}) | "
                f"p2_pol_min_hol={args.sp_policy_min_hollow:.2f} (masked={sp_train.p2_policy_masked_games_count}) | "
                f"p1_pol_min_hol={args.sp_p1_policy_min_hollow:.2f} (masked={sp_train.p1_policy_masked_games_count}) | "
                f"req_multisup={args.sp_require_multisup} (rej={sp_train.multisup_rejected_games_count}) | "
                f"multisup_p1_w={args.multisup_p1_weight:.2f} | "
                f"bp0_aux_prob={args.bp_empty_aux_prob} (lambda={args.lambda_bp_empty}) | bp_lr_mult={args.bp_head_lr_mult}"
            )
        print("=" * 64)

    resume_history: List[dict] = []
    start_epoch = 0
    resume_ckpt_path: Optional[Path] = None
    if args.resume:
        cand_metrics = args.out_dir / "train_metrics.json"
        cand_last = args.out_dir / "last_model.pt"
        if cand_metrics.exists() and cand_last.exists() and zipfile.is_zipfile(cand_last):
            try:
                loaded_hist = json.loads(cand_metrics.read_text(encoding="utf-8"))
                if isinstance(loaded_hist, list) and len(loaded_hist) > 0:
                    resume_history = loaded_hist
                    start_epoch = len(resume_history)
                    resume_ckpt_path = cand_last
            except Exception:
                resume_history = []
                start_epoch = 0
                resume_ckpt_path = None
    if start_epoch >= args.epochs:
        if is_main:
            print(f"[RESUME] Training already complete ({start_epoch}/{args.epochs} epochs in {args.out_dir}) -> skipping.", flush=True)
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()
        return

    load_ckpt_path = resume_ckpt_path if resume_ckpt_path is not None else args.init_checkpoint
    if is_main and resume_ckpt_path is not None:
        print(f"[RESUME] Continuing from epoch {start_epoch}/{args.epochs} using {resume_ckpt_path}", flush=True)
    ckpt = torch.load(load_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    arch = str(cfg.get("architecture", "phys_uvit"))
    model = build_model(
        architecture=arch,
        in_channels=int(cfg.get("in_channels", 7)),
        out_channels=int(cfg.get("out_channels", 2)),
        feature_size=int(cfg.get("feature_size", 32)),
        use_swin=bool(cfg.get("use_swin", False)),
        embed_dim=int(cfg.get("embed_dim", 192)),
        transformer_depth=int(cfg.get("transformer_depth", 5)),
        num_heads=int(cfg.get("num_heads", 6)),
    )
    raw_sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    clean_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}
    incompat = model.load_state_dict(clean_sd, strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {incompat.unexpected_keys}")
    disallowed_missing = [
        k
        for k in incompat.missing_keys
        if not k.startswith(("op_head.", "sed_enc_adapter.", "sed_dec_adapter."))
    ]
    if disallowed_missing:
        raise RuntimeError(f"Missing checkpoint keys: {disallowed_missing}")
    if args.lambda_sed > 0.0 and hasattr(model, "sed_head"):
        for p in model.sed_head.parameters():
            p.requires_grad_(True)
    if resolved_freeze_mode != "none":
        n_frozen, n_tr, tr_names = apply_freeze_policy(model, resolved_freeze_mode)
        if is_main:
            print(
                f"  [FREEZE-MODE={resolved_freeze_mode}] frozen={n_frozen:,} params | "
                f"trainable={n_tr:,} params ({len(tr_names)} tensors)",
                flush=True,
            )
    model = model.to(device)

    anchor_params: Optional[Dict[str, torch.Tensor]] = None
    if float(args.anchor_l2_lambda) > 0.0:
        anchor_params = {
            pname: p.detach().float().clone()
            for pname, p in model.named_parameters()
            if p.requires_grad
        }
        if is_main:
            eff_pull = min(0.05, float(args.lr) * float(args.anchor_l2_lambda))
            print(
                f"  [ANCHOR L2-SP (decoupled lr*lambda)] lambda={args.anchor_l2_lambda:.3g} | "
                f"init_eff_pull={eff_pull:.2e}/step | tensors={len(anchor_params)}",
                flush=True,
            )

    if is_distributed:
        dev_ids = [local_rank] if device.type == "cuda" else None
        out_dev = local_rank if device.type == "cuda" else None
        model = DDP(model, device_ids=dev_ids, output_device=out_dev, find_unused_parameters=True)

    bp_params = []
    val_params = []
    base_params = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        clean_n = pname[7:] if pname.startswith("module.") else pname
        if float(args.bp_head_lr_mult) != 1.0 and "blueprint_head." in clean_n:
            bp_params.append(p)
        elif float(args.value_head_lr_mult) != 1.0 and clean_n.startswith("factored_value_head."):
            val_params.append(p)
        else:
            base_params.append(p)
    param_groups = []
    if base_params:
        param_groups.append({"params": base_params, "lr": args.lr})
    if bp_params:
        param_groups.append({"params": bp_params, "lr": args.lr * float(args.bp_head_lr_mult)})
    if val_params:
        param_groups.append({"params": val_params, "lr": args.lr * float(args.value_head_lr_mult)})
    if not param_groups:
        raise RuntimeError(f"No trainable parameters selected under freeze_mode={resolved_freeze_mode}")
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    min_group_lr = min(float(g["lr"]) for g in optimizer.param_groups)
    if args.epochs > 1:
        warmup_sch = LinearLR(optimizer, start_factor=0.2, total_iters=1)
        cos_sch = CosineAnnealingLR(optimizer, T_max=args.epochs - 1, eta_min=min_group_lr * 0.1)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_sch, cos_sch], milestones=[1])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=1, eta_min=min_group_lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    train_ds = MixedReplayDataset(
        selfplay_ds=sp_train,
        warmup_ds=wu_train,
        selfplay_fraction=args.selfplay_fraction,
        min_epoch_samples=args.min_epoch_samples,
        seed=args.seed,
    )
    train_sampler = BucketedResolutionBatchSampler(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
        res_balance_alpha=args.res_balance_alpha,
        max_bucket_repeat=args.res_max_repeat,
    )
    collate_fn = make_symmetry_collate_fn(enable_rot90=True)

    val_sp_loader = None
    if sp_val is not None and len(sp_val) > 0:
        val_sp_sampler = BucketedResolutionBatchSampler(
            sp_val, batch_size=args.batch_size, shuffle=False, rank=rank, world_size=world_size, seed=args.seed
        )
        val_sp_loader = DataLoader(sp_val, batch_sampler=val_sp_sampler, num_workers=n_workers, pin_memory=(device.type == "cuda"))

    val_wu_loader = None
    if wu_val is not None and len(wu_val) > 0:
        val_wu_sampler = BucketedResolutionBatchSampler(
            wu_val, batch_size=args.batch_size, shuffle=False, rank=rank, world_size=world_size, seed=args.seed
        )
        val_wu_loader = DataLoader(wu_val, batch_sampler=val_wu_sampler, num_workers=n_workers, pin_memory=(device.type == "cuda"))

    val_pair_loader = None
    if pair_val_ds is not None and len(pair_val_ds) > 0:
        val_pair_sampler = BucketedResolutionBatchSampler(
            pair_val_ds, batch_size=args.pair_batch_size, shuffle=False, rank=rank, world_size=world_size, seed=args.seed
        )
        val_pair_loader = DataLoader(pair_val_ds, batch_sampler=val_pair_sampler, num_workers=n_workers, pin_memory=(device.type == "cuda"))

    pair_train_sampler = (
        BucketedResolutionBatchSampler(
            pair_train_ds,
            batch_size=args.pair_batch_size,
            shuffle=True,
            drop_last=False,
            rank=rank,
            world_size=world_size,
            seed=args.seed + 313,
        )
        if (pair_train_ds is not None and len(pair_train_ds) > 0)
        else None
    )

    best_score = float("inf")
    es_best = float("inf")
    es_bad_epochs = 0
    history: List[dict] = list(resume_history)
    saved_epoch_paths: List[Path] = []
    if history:
        cand_best = args.out_dir / "best_model.pt"
        if cand_best.exists() and zipfile.is_zipfile(cand_best):
            best_score = min(float(r.get("combined_val_loss", float("inf"))) for r in history)
        for r in history:
            ep_p = args.out_dir / f"epoch_{int(r.get('epoch', 0))}.pt"
            if ep_p.exists() and zipfile.is_zipfile(ep_p):
                saved_epoch_paths.append(ep_p)
        for _ in range(start_epoch):
            scheduler.step()
    baseline_val_pair = None
    if val_pair_loader is not None and start_epoch == 0:
        baseline_val_pair = _run_pair_eval(model, val_pair_loader, device, is_distributed, use_amp)
        if is_main:
            print(
                f"[BASELINE Ep 0] ValPair: loss={baseline_val_pair['pair_loss']:.4f} "
                f"rank_acc={baseline_val_pair['pair_rank_acc']*100:.1f}% "
                f"(sib={baseline_val_pair['pair_sibling_rank_acc']*100:.1f}%, n_sib={int(baseline_val_pair['sibling_count'])}) "
                f"delta_mae={baseline_val_pair['pair_delta_mae']:.4f}",
                flush=True,
            )

    def _save(path: Path, ep_idx: int, metrics: dict) -> None:
        raw_m = model.module if hasattr(model, "module") else model
        payload = {
            "epoch": ep_idx,
            "model_state_dict": raw_m.state_dict(),
            "metrics": metrics,
            "val_loss": float(metrics.get("combined_val_loss", metrics.get("loss", float("inf")))),
            "config": {
                **cfg,
                "architecture": arch,
                "lambda_bp": args.lambda_bp,
                "lambda_log_c": args.lambda_log_c,
                "lambda_conn": args.lambda_conn,
                "lambda_sed": args.lambda_sed,
                "lambda_op": args.lambda_op,
                "lambda_pair": args.lambda_pair,
                "huber_beta": args.huber_beta,
                "sed_input_prob": args.sed_input_prob,
                "wu_bp_strategies": wu_bp_strats,
                "enable_sp_blueprint": args.enable_sp_blueprint,
                "bp_empty_aux_prob": args.bp_empty_aux_prob,
                "lambda_bp_empty": args.lambda_bp_empty,
            },
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    try:
        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)
            train_loader = DataLoader(
                train_ds,
                batch_sampler=train_sampler,
                collate_fn=collate_fn,
                num_workers=n_workers,
                pin_memory=(device.type == "cuda"),
            )
            pair_train_loader = None
            if pair_train_ds is not None and pair_train_sampler is not None:
                pair_train_sampler.set_epoch(epoch)
                pair_train_loader = DataLoader(
                    pair_train_ds,
                    batch_sampler=pair_train_sampler,
                    num_workers=n_workers,
                    pin_memory=(device.type == "cuda"),
                )
            def _half_cb(b_done: int, b_tot: int, ep_idx: int = epoch) -> None:
                if is_main:
                    hp = args.out_dir / f"epoch_{ep_idx + 1}_half.pt"
                    _save(hp, ep_idx, {"epoch_half": ep_idx + 0.5, "batch": b_done, "total_batches": b_tot})
                    print(f"  [HALF-EPOCH SAVE] {hp.name} ({b_done}/{b_tot} batches)", flush=True)

            tr_m = _run_epoch(
                model, train_loader, optimizer, scaler, device, is_distributed, is_main, use_amp,
                args.lambda_policy, args.lambda_value, args.lambda_bp, args.lambda_log_c, args.lambda_conn, args.lambda_sed, args.lambda_op,
                1.0, f"SP-Train {epoch+1}/{args.epochs}",
                sed_input_prob=args.sed_input_prob,
                huber_beta=args.huber_beta,
                pair_loader=pair_train_loader,
                lambda_pair=args.lambda_pair,
                bp_empty_aux_prob=args.bp_empty_aux_prob,
                lambda_bp_empty=args.lambda_bp_empty,
                anchor_params=anchor_params,
                anchor_l2_lambda=args.anchor_l2_lambda,
                half_epoch_cb=_half_cb if args.save_half_epoch else None,
            )
            val_sp_m = (
                _run_epoch(
                    model, val_sp_loader, None, None, device, is_distributed, is_main, use_amp,
                    args.lambda_policy, args.lambda_value,
                    args.lambda_bp if args.enable_sp_blueprint else 0.0,
                    args.lambda_log_c, args.lambda_conn, args.lambda_sed, args.lambda_op,
                    0.0, "Val-SP",
                    sed_input_prob=(1.0 if resolved_freeze_mode in ("p2_adapters_exact", "p2_adapters_and_value") else 0.0),
                    huber_beta=args.huber_beta,
                    eval_bp_empty=bool(args.eval_bp_empty and args.enable_sp_blueprint),
                )
                if val_sp_loader is not None
                else None
            )
            val_wu_m = (
                _run_epoch(
                    model, val_wu_loader, None, None, device, is_distributed, is_main, use_amp,
                    args.lambda_policy, args.lambda_value, 0.0 if wu_bp_muted else args.lambda_bp, args.lambda_log_c, args.lambda_conn, 0.0, 0.0,
                    0.0, "Val-WU",
                    huber_beta=args.huber_beta,
                    eval_bp_empty=bool(args.eval_bp_empty and not wu_bp_muted),
                )
                if val_wu_loader is not None
                else None
            )
            val_pair_m = (
                _run_pair_eval(model, val_pair_loader, device, is_distributed, use_amp)
                if val_pair_loader is not None
                else None
            )

            scheduler.step()
            cur_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0

            if val_sp_m is not None and val_wu_m is not None:
                comb_loss = 0.70 * val_sp_m["loss"] + 0.30 * val_wu_m["loss"]
            elif val_sp_m is not None:
                comb_loss = val_sp_m["loss"]
            elif val_wu_m is not None:
                comb_loss = val_wu_m["loss"]
            else:
                comb_loss = tr_m["loss"]
            if val_pair_m is not None and args.lambda_pair > 0.0:
                comb_loss = comb_loss + 0.50 * val_pair_m["pair_loss"]

            if is_main:
                sp_bp_tag = (
                    f",BP={val_sp_m.get('blueprint_dice',0.0):.3f}"
                    + (f",BP0={val_sp_m.get('bp0_dice',0.0):.3f}" if "bp0_dice" in val_sp_m else "")
                    if (val_sp_m and "blueprint_dice" in val_sp_m)
                    else ""
                )
                sp_str = (
                    f"ValSP={val_sp_m['loss']:.4f}(MAE={val_sp_m['value_mae']:.3f},logC={val_sp_m.get('log_c_mae',0.0):.3f}{sp_bp_tag})"
                    if val_sp_m
                    else "ValSP=---"
                )
                wu_bp0_tag = f",BP0={val_wu_m.get('bp0_dice',0.0):.3f}" if (val_wu_m and "bp0_dice" in val_wu_m) else ""
                wu_str = (
                    f"ValWU={val_wu_m['loss']:.4f}(Dice={val_wu_m.get('blueprint_dice',0.0):.3f}{wu_bp0_tag})"
                    if val_wu_m
                    else "ValWU=---"
                )
                pr_str = (
                    f" | ValPair={val_pair_m['pair_loss']:.4f}(Acc={val_pair_m['pair_rank_acc']*100:.1f}%,Sib={val_pair_m['pair_sibling_rank_acc']*100:.1f}%,dMAE={val_pair_m['pair_delta_mae']:.4f})"
                    if val_pair_m
                    else ""
                )
                print(
                    f"Ep {epoch+1}/{args.epochs} ({elapsed:.1f}s, lr={cur_lr:.2e}) | "
                    f"Train={tr_m['loss']:.4f} | {sp_str} | {wu_str}{pr_str} | Comb={comb_loss:.4f}",
                    flush=True,
                )
                rec = {
                    "epoch": epoch + 1,
                    "lr": cur_lr,
                    "elapsed_sec": round(elapsed, 2),
                    "combined_val_loss": float(comb_loss),
                    "train": tr_m,
                    "val_selfplay": val_sp_m,
                    "val_warmup": val_wu_m,
                    "val_pair": val_pair_m,
                    "baseline_val_pair": baseline_val_pair if epoch == 0 else None,
                }
                history.append(rec)
                tmp_m = args.out_dir / "train_metrics.json.tmp"
                tmp_m.write_text(json.dumps(history, indent=2), encoding="utf-8")
                os.replace(tmp_m, args.out_dir / "train_metrics.json")
                _save(args.out_dir / "last_model.pt", epoch, rec)
                if args.save_epoch_checkpoints or args.swa_last_k > 1:
                    ep_ckpt = args.out_dir / f"epoch_{epoch + 1}.pt"
                    _save(ep_ckpt, epoch, rec)
                    saved_epoch_paths.append(ep_ckpt)
                if comb_loss < best_score:
                    best_score = comb_loss
                    _save(args.out_dir / "best_model.pt", epoch, rec)

            stop_now = False
            if int(args.early_stopping_patience) > 0:
                if args.early_stopping_metric == "val_mae" and val_sp_m is not None:
                    es_val = float(val_sp_m.get("value_mae", comb_loss))
                else:
                    es_val = float(comb_loss)
                if es_val < es_best - 1e-5:
                    es_best = es_val
                    es_bad_epochs = 0
                else:
                    es_bad_epochs += 1
                    if is_main:
                        print(
                            f"[EARLY-STOP] {args.early_stopping_metric}={es_val:.4f} >= best {es_best:.4f} "
                            f"({es_bad_epochs}/{args.early_stopping_patience})",
                            flush=True,
                        )
                    if es_bad_epochs >= int(args.early_stopping_patience):
                        stop_now = True
            if is_distributed:
                stop_t = torch.tensor([1 if stop_now else 0], dtype=torch.int32, device=device)
                dist.broadcast(stop_t, src=0)
                stop_now = bool(int(stop_t.item()) == 1)
            if stop_now:
                if is_main:
                    print(f"[EARLY-STOP] Triggered at epoch {epoch + 1}/{args.epochs}!", flush=True)
                break

        if is_main and int(args.swa_last_k) > 1:
            swa_cfg = {**cfg, "architecture": arch}
            swa_p = _build_swa_checkpoint(
                saved_epoch_paths,
                args.out_dir / "swa_model.pt",
                last_k=int(args.swa_last_k),
                base_cfg=swa_cfg,
            )
            if swa_p is not None:
                print(f"[SWA] Saved averaged checkpoint ({args.swa_last_k} epochs) -> {swa_p}", flush=True)
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
