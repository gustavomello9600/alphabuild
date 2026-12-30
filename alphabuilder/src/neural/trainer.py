"""
Loss functions and single-epoch training helper for AlphaBuilder v3.3.

Implements:
- Masked joint Cross-Entropy / KL-divergence policy loss consistent with MCTSNode.expand
- SmoothL1 / Huber value loss with moderate negative weighting (W_NEG = 1.5, beta = 0.2)
- Auxiliary Blueprint Head loss (0.5 * BCE + 0.5 * Dice, Wu 2019)
- Backbone gradient norm ratio diagnostic (||grad(lambda_bp * L_bp)|| / ||grad(L_pol)||)
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


LAMBDA_POLICY = 1.0
LAMBDA_VALUE = 2.0
LAMBDA_BLUEPRINT_WARMUP = 0.50
LAMBDA_BLUEPRINT_SELFPLAY = 0.25
LAMBDA_LOG_C_DEFAULT = 0.20
LAMBDA_CONN_DEFAULT = 0.25

W_NEG = 1.5
HUBER_BETA = 0.2


def weighted_value_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    w_neg: float = W_NEG,
    beta: float = HUBER_BETA,
) -> torch.Tensor:
    """
    SmoothL1 (Huber) loss for value prediction with moderate negative weighting.
    Computed in float32 for numerical stability under AMP.
    """
    pred_f = pred.float()
    target_f = target.float()
    huber = F.smooth_l1_loss(pred_f, target_f, reduction="none", beta=beta)
    weights = torch.where(target_f <= 0.0, float(w_neg), 1.0)
    return (weights * huber).mean()


def policy_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    legal_mask: Optional[torch.Tensor] = None,
    policy_mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    phase: Optional[str] = None,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Masked joint KL-divergence / Cross-Entropy loss over legal actions (Add + Remove).

    Args:
        pred: (B, 2, D, H, W) policy logits
        target: (B, 2, D, H, W) normalized target distribution (or nonnegative scores)
        legal_mask: Optional (B, 2, D, H, W) binary mask of legal moves
        policy_mask: Optional (B,) mask (0 on stationary final frames with no action mass)
        temperature: Softmax temperature matching MCTS expansion
        phase: Optional phase hint used only when legal_mask is None
        sample_weights: Optional (B,) non-negative per-sample AWR/episode weights
    """
    logits_f = pred.float()
    target_f = target.float()
    B = logits_f.shape[0]

    if legal_mask is None:
        valid_mask = torch.ones_like(logits_f, dtype=torch.bool)
        if isinstance(phase, str) and phase == "GROWTH":
            valid_mask[:, 1] = False
    else:
        valid_mask = legal_mask > 0.5

    temp = max(float(temperature), 1e-6)
    logits_flat = (logits_f / temp).reshape(B, -1)
    target_flat = target_f.reshape(B, -1)
    valid_move = valid_mask.reshape(B, -1)

    t_masked = (target_flat * valid_move.float()).clamp(min=0.0)
    t_sum = t_masked.sum(dim=-1, keepdim=True)
    t_dist = t_masked / t_sum.clamp(min=1e-8)

    masked_logits = logits_flat.masked_fill(~valid_move, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1).masked_fill(~valid_move, 0.0)

    kl_per_sample = torch.where(
        t_dist > 0.0,
        t_dist * (torch.log(t_dist.clamp(min=1e-12)) - log_probs),
        torch.zeros_like(t_dist),
    ).sum(dim=-1)

    valid_sample = (t_sum.squeeze(-1) > 1e-6) & (valid_move.sum(dim=-1) > 0)
    if policy_mask is not None:
        valid_sample = valid_sample & (policy_mask.reshape(-1) > 0.5)

    if not valid_sample.any():
        return pred.sum() * 0.0

    if sample_weights is not None:
        w = sample_weights.float().reshape(-1)[valid_sample].clamp(min=0.0)
        w_sum = w.sum()
        if float(w_sum.item()) > 1e-8:
            return (kl_per_sample[valid_sample] * w).sum() / w_sum

    return kl_per_sample[valid_sample].mean()


def blueprint_loss(
    pred_bp: torch.Tensor,
    target_bp: torch.Tensor,
    blueprint_mask: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Auxiliary Blueprint Head loss: 0.5 * BCEWithLogits + 0.5 * SoftDice on unpadded domain.
    """
    logits_f = pred_bp.float()
    target_f = target_bp.float()
    if logits_f.ndim == 4:
        logits_f = logits_f.unsqueeze(1)
    if target_f.ndim == 4:
        target_f = target_f.unsqueeze(1)

    bce = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction="none").mean(dim=(1, 2, 3, 4))

    probs = torch.sigmoid(logits_f)
    dims = (1, 2, 3, 4)
    intersection = (probs * target_f).sum(dim=dims)
    denom = probs.sum(dim=dims) + target_f.sum(dim=dims)
    dice = 1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)

    sample_loss = 0.5 * bce + 0.5 * dice

    if blueprint_mask is not None:
        valid = blueprint_mask.reshape(-1) > 0.5
        if not valid.any():
            return pred_bp.sum() * 0.0
        if sample_weights is not None:
            w = sample_weights.float().reshape(-1)[valid].clamp(min=0.0)
            w_sum = w.sum()
            if float(w_sum.item()) <= 1e-8:
                return sample_loss[valid].mean()
            return (sample_loss[valid] * w).sum() / w_sum
        return sample_loss[valid].mean()

    if sample_weights is not None:
        w = sample_weights.float().reshape(-1).clamp(min=0.0)
        w_sum = w.sum()
        if float(w_sum.item()) > 1e-8:
            return (sample_loss * w).sum() / w_sum

    return sample_loss.mean()


def log_compliance_loss(
    pred_log_c: torch.Tensor,
    target_log_c: torch.Tensor,
    compliance_mask: Optional[torch.Tensor] = None,
    beta: float = HUBER_BETA,
) -> torch.Tensor:
    """Masked SmoothL1 loss on log10(compliance) for connected states with FEM ground truth."""
    pred_f = pred_log_c.float().reshape(-1)
    target_f = target_log_c.float().reshape(-1)
    loss_vec = F.smooth_l1_loss(pred_f, target_f, reduction="none", beta=beta)
    if compliance_mask is not None:
        valid = compliance_mask.reshape(-1) > 0.5
        if not valid.any():
            return pred_log_c.sum() * 0.0
        return loss_vec[valid].mean()
    return loss_vec.mean()


def connectivity_loss(
    pred_conn_logit: torch.Tensor,
    target_conn: torch.Tensor,
    conn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masked BCEWithLogits loss on topological connectivity indicator."""
    pred_f = pred_conn_logit.float().reshape(-1)
    target_f = target_conn.float().reshape(-1)
    loss_vec = F.binary_cross_entropy_with_logits(pred_f, target_f, reduction="none")
    if conn_mask is not None:
        valid = conn_mask.reshape(-1) > 0.5
        if not valid.any():
            return pred_conn_logit.sum() * 0.0
        return loss_vec[valid].mean()
    return loss_vec.mean()


def sed_loss(
    pred_sed_u: torch.Tensor,
    target_sed: torch.Tensor,
    sed_mask: Optional[torch.Tensor] = None,
    beta: float = 0.5,
) -> torch.Tensor:
    """
    Masked SmoothL1 loss on dense Strain Energy Density field (`log1p(SED)` predicted
    on channel 0 of `sed_head` output `(B, 4, D, H, W)`).
    """
    pred_s = pred_sed_u[:, :1].float()
    target_s = target_sed.float()
    if target_s.ndim == 4:
        target_s = target_s.unsqueeze(1)
    per_sample = F.smooth_l1_loss(pred_s, target_s, reduction="none", beta=beta).mean(dim=(1, 2, 3, 4))
    if sed_mask is not None:
        valid = sed_mask.reshape(-1) > 0.5
        if not valid.any():
            return pred_sed_u.sum() * 0.0
        return per_sample[valid].mean()
    return per_sample.mean()


def op_policy_loss(
    pred_op_logits: torch.Tensor,
    target_op: torch.Tensor,
    op_mask: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masked KL-divergence loss over global operation logits [ADD, REMOVE, STOP]."""
    logits_f = pred_op_logits.float()
    t_f = target_op.float().clamp(min=0.0)
    t_sum = t_f.sum(dim=-1, keepdim=True)
    t_dist = t_f / t_sum.clamp(min=1e-8)
    log_probs = F.log_softmax(logits_f, dim=-1)
    kl = torch.where(
        t_dist > 0.0,
        t_dist * (torch.log(t_dist.clamp(min=1e-12)) - log_probs),
        torch.zeros_like(t_dist),
    ).sum(dim=-1)
    valid = t_sum.squeeze(-1) > 1e-6
    if op_mask is not None:
        valid = valid & (op_mask.reshape(-1) > 0.5)
    if not valid.any():
        return pred_op_logits.sum() * 0.0
    if sample_weights is not None:
        w = sample_weights.float().reshape(-1)[valid].clamp(min=0.0)
        w_sum = w.sum()
        if float(w_sum.item()) > 1e-8:
            return (kl[valid] * w).sum() / w_sum
    return kl[valid].mean()


def counterfactual_pairwise_loss(
    pred_val_a: torch.Tensor,
    pred_val_b: torch.Tensor,
    target_val_a: torch.Tensor,
    target_val_b: torch.Tensor,
    pred_log_c_a: Optional[torch.Tensor] = None,
    pred_log_c_b: Optional[torch.Tensor] = None,
    target_log_c_a: Optional[torch.Tensor] = None,
    target_log_c_b: Optional[torch.Tensor] = None,
    log_c_mask: Optional[torch.Tensor] = None,
    delta_beta: float = 0.005,
    rank_temp: float = 0.01,
    rank_weight: float = 0.25,
    log_c_weight: float = 0.50,
    min_rank_margin: float = 0.0005,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Training-only counterfactual pairwise delta-value & ranking loss over sibling states
    `(s_a, s_b)` originating from the same parent step.

    Eliminates shared scene bias and teaches `FactoredValueHead` to resolve `ΔR_FEM ~ 0.003`
    between interior REM and surface ADD without altering inference-time MCTS.
    """
    va = pred_val_a.float().reshape(-1)
    vb = pred_val_b.float().reshape(-1)
    ta = target_val_a.float().reshape(-1)
    tb = target_val_b.float().reshape(-1)

    delta_pred = va - vb
    delta_true = ta - tb
    delta_loss = F.smooth_l1_loss(delta_pred, delta_true, beta=float(delta_beta))
    delta_mae = float((delta_pred - delta_true).abs().detach().mean().item())

    sig_mask = delta_true.abs() >= float(min_rank_margin)
    if sig_mask.any():
        rank_targets = (delta_true[sig_mask] > 0.0).float()
        rank_logits = delta_pred[sig_mask] / max(float(rank_temp), 1e-4)
        rank_loss = F.binary_cross_entropy_with_logits(rank_logits, rank_targets)
        with torch.no_grad():
            rank_acc = float(((delta_pred[sig_mask] > 0.0).float() == rank_targets).float().mean().item())
            n_rank = int(sig_mask.sum().item())
    else:
        rank_loss = (va.sum() + vb.sum()) * 0.0
        rank_acc = 0.0
        n_rank = 0

    total = delta_loss + float(rank_weight) * rank_loss
    lc_loss_val = 0.0
    if (
        pred_log_c_a is not None
        and pred_log_c_b is not None
        and target_log_c_a is not None
        and target_log_c_b is not None
        and float(log_c_weight) > 0.0
    ):
        lca = pred_log_c_a.float().reshape(-1)
        lcb = pred_log_c_b.float().reshape(-1)
        tlca = target_log_c_a.float().reshape(-1)
        tlcb = target_log_c_b.float().reshape(-1)
        d_lc_pred = lca - lcb
        d_lc_true = tlca - tlcb
        lc_vec = F.smooth_l1_loss(d_lc_pred, d_lc_true, reduction="none", beta=0.01)
        if log_c_mask is not None:
            valid_lc = log_c_mask.reshape(-1) > 0.5
            lc_loss = lc_vec[valid_lc].mean() if valid_lc.any() else (lca.sum() + lcb.sum()) * 0.0
        else:
            lc_loss = lc_vec.mean()
        total = total + float(log_c_weight) * lc_loss
        lc_loss_val = float(lc_loss.detach().item())

    return total, {
        "pair_loss": float(total.detach().item()),
        "pair_delta_loss": float(delta_loss.detach().item()),
        "pair_rank_loss": float(rank_loss.detach().item()),
        "pair_log_c_loss": lc_loss_val,
        "pair_rank_acc": rank_acc,
        "pair_rank_count": float(n_rank),
        "pair_delta_mae": delta_mae,
    }


def compute_log_c_mae(
    pred_log_c: torch.Tensor,
    target_log_c: torch.Tensor,
    compliance_mask: Optional[torch.Tensor] = None,
) -> Optional[float]:
    """Compute MAE on log10(compliance) over valid connected samples."""
    with torch.no_grad():
        err = (pred_log_c.float().reshape(-1) - target_log_c.float().reshape(-1)).abs()
        if compliance_mask is not None:
            valid = compliance_mask.reshape(-1) > 0.5
            if not valid.any():
                return None
            err = err[valid]
        return float(err.mean().item())


def compute_connectivity_accuracy(
    pred_conn_logit: torch.Tensor,
    target_conn: torch.Tensor,
    conn_mask: Optional[torch.Tensor] = None,
) -> Optional[float]:
    """Compute binary connectivity accuracy over valid samples."""
    with torch.no_grad():
        preds = (torch.sigmoid(pred_conn_logit.float().reshape(-1)) > 0.5).float()
        targets = (target_conn.float().reshape(-1) > 0.5).float()
        if conn_mask is not None:
            valid = conn_mask.reshape(-1) > 0.5
            if not valid.any():
                return None
            preds = preds[valid]
            targets = targets[valid]
        return float((preds == targets).float().mean().item())


def compute_blueprint_dice(
    pred_bp: torch.Tensor,
    target_bp: torch.Tensor,
    blueprint_mask: Optional[torch.Tensor] = None,
    threshold: float = 0.5,
) -> Optional[float]:
    """Compute binary Dice score for auxiliary blueprint predictions on valid samples."""
    with torch.no_grad():
        preds = (torch.sigmoid(pred_bp.float()) > threshold).float()
        targets = (target_bp.float() > 0.5).float()
        if blueprint_mask is not None:
            valid = blueprint_mask.reshape(-1) > 0.5
            if not valid.any():
                return None
            preds = preds[valid]
            targets = targets[valid]
        dims = tuple(range(1, preds.ndim))
        inter = (preds * targets).sum(dim=dims)
        denom = preds.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
        return float(dice.mean().item())


def compute_policy_top1_accuracy(
    pred_policy: torch.Tensor,
    target_policy: torch.Tensor,
    legal_mask: Optional[torch.Tensor] = None,
    policy_mask: Optional[torch.Tensor] = None,
) -> Optional[float]:
    """Compute fraction of non-stationary samples where argmax legal logit hits argmax target."""
    with torch.no_grad():
        B = pred_policy.shape[0]
        logits_flat = pred_policy.float().reshape(B, -1)
        target_flat = target_policy.float().reshape(B, -1)
        if legal_mask is not None:
            valid_move = legal_mask.reshape(B, -1) > 0.5
            logits_flat = logits_flat.masked_fill(~valid_move, -1e9)
            target_flat = target_flat * valid_move.float()

        t_sum = target_flat.sum(dim=-1)
        valid_sample = t_sum > 1e-6
        if policy_mask is not None:
            valid_sample = valid_sample & (policy_mask.reshape(-1) > 0.5)
        if not valid_sample.any():
            return None

        pred_idx = logits_flat[valid_sample].argmax(dim=-1)
        target_idx = target_flat[valid_sample].argmax(dim=-1)
        return float((pred_idx == target_idx).float().mean().item())


def compute_total_loss(
    pred_policy: torch.Tensor,
    pred_value: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
    legal_mask: Optional[torch.Tensor] = None,
    policy_mask: Optional[torch.Tensor] = None,
    pred_blueprint: Optional[torch.Tensor] = None,
    target_blueprint: Optional[torch.Tensor] = None,
    blueprint_mask: Optional[torch.Tensor] = None,
    pred_log_c: Optional[torch.Tensor] = None,
    target_log_c: Optional[torch.Tensor] = None,
    compliance_mask: Optional[torch.Tensor] = None,
    pred_conn_logit: Optional[torch.Tensor] = None,
    target_conn: Optional[torch.Tensor] = None,
    conn_mask: Optional[torch.Tensor] = None,
    pred_sed_u: Optional[torch.Tensor] = None,
    target_sed: Optional[torch.Tensor] = None,
    sed_mask: Optional[torch.Tensor] = None,
    pred_op_logits: Optional[torch.Tensor] = None,
    target_op: Optional[torch.Tensor] = None,
    op_mask: Optional[torch.Tensor] = None,
    policy_weights: Optional[torch.Tensor] = None,
    blueprint_weights: Optional[torch.Tensor] = None,
    lambda_policy: float = LAMBDA_POLICY,
    lambda_value: float = LAMBDA_VALUE,
    lambda_bp: float = LAMBDA_BLUEPRINT_WARMUP,
    lambda_log_c: float = 0.0,
    lambda_conn: float = 0.0,
    lambda_sed: float = 0.0,
    lambda_op: float = 0.0,
    w_neg: float = W_NEG,
    huber_beta: float = HUBER_BETA,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute multi-head loss:
        L_total = lambda_policy * L_pol + lambda_value * L_val + lambda_bp * L_bp
                  + lambda_log_c * L_logC + lambda_conn * L_conn + lambda_sed * L_sed
    """
    p_loss = policy_loss(
        pred_policy,
        target_policy,
        legal_mask=legal_mask,
        policy_mask=policy_mask,
        sample_weights=policy_weights,
    )
    v_loss = weighted_value_loss(pred_value, target_value, w_neg=w_neg, beta=huber_beta)
    total = lambda_policy * p_loss + lambda_value * v_loss

    bp_val = 0.0
    if pred_blueprint is not None and target_blueprint is not None and lambda_bp > 0.0:
        bp_loss_tensor = blueprint_loss(
            pred_blueprint,
            target_blueprint,
            blueprint_mask=blueprint_mask,
            sample_weights=blueprint_weights,
        )
        total = total + lambda_bp * bp_loss_tensor
        bp_val = float(bp_loss_tensor.detach().item())

    core_val = float(total.detach().item())

    log_c_val = 0.0
    if pred_log_c is not None and target_log_c is not None and lambda_log_c > 0.0:
        lc_loss_tensor = log_compliance_loss(
            pred_log_c, target_log_c, compliance_mask=compliance_mask, beta=huber_beta
        )
        total = total + lambda_log_c * lc_loss_tensor
        log_c_val = float(lc_loss_tensor.detach().item())

    conn_val = 0.0
    if pred_conn_logit is not None and target_conn is not None and lambda_conn > 0.0:
        c_loss_tensor = connectivity_loss(pred_conn_logit, target_conn, conn_mask=conn_mask)
        total = total + lambda_conn * c_loss_tensor
        conn_val = float(c_loss_tensor.detach().item())

    sed_val = 0.0
    if pred_sed_u is not None and target_sed is not None and lambda_sed > 0.0:
        s_loss_tensor = sed_loss(pred_sed_u, target_sed, sed_mask=sed_mask)
        total = total + lambda_sed * s_loss_tensor
        sed_val = float(s_loss_tensor.detach().item())

    op_val = 0.0
    if pred_op_logits is not None and target_op is not None and lambda_op > 0.0:
        op_loss_tensor = op_policy_loss(
            pred_op_logits, target_op, op_mask=op_mask, sample_weights=policy_weights
        )
        total = total + lambda_op * op_loss_tensor
        op_val = float(op_loss_tensor.detach().item())

    return total, {
        "loss": float(total.detach().item()),
        "core_loss": core_val,
        "policy_loss": float(p_loss.detach().item()),
        "value_loss": float(v_loss.detach().item()),
        "blueprint_loss": bp_val,
        "log_c_loss": log_c_val,
        "conn_loss": conn_val,
        "sed_loss": sed_val,
        "op_loss": op_val,
    }


def compute_backbone_grad_ratio(
    model: nn.Module,
    p_loss: torch.Tensor,
    bp_loss: torch.Tensor,
    lambda_bp: float = LAMBDA_BLUEPRINT_WARMUP,
) -> Optional[float]:
    """
    Measure ||grad_encoder(lambda_bp * L_bp)||_2 / ||grad_encoder(L_pol)||_2
    before backward() to verify blueprint gradients remain within [0.15, 0.40].
    """
    base_model = model.module if hasattr(model, "module") else model
    encoder = getattr(base_model, "encoder", None)
    if encoder is None:
        return None
    enc_params = [p for p in encoder.parameters() if p.requires_grad]
    if not enc_params or not p_loss.requires_grad or not bp_loss.requires_grad:
        return None

    g_pol = torch.autograd.grad(p_loss, enc_params, retain_graph=True, allow_unused=True)
    g_bp = torch.autograd.grad(lambda_bp * bp_loss, enc_params, retain_graph=True, allow_unused=True)

    pol_sq = sum((g.detach().float().pow(2).sum().item() for g in g_pol if g is not None), 0.0)
    bp_sq = sum((g.detach().float().pow(2).sum().item() for g in g_bp if g is not None), 0.0)
    pol_norm = pol_sq ** 0.5
    if pol_norm <= 1e-12:
        return None
    return float((bp_sq ** 0.5) / pol_norm)


def _forward_model_outputs(
    model: nn.Module,
    state: torch.Tensor,
    want_blueprint: bool,
    want_aux: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    base_model = model.module if hasattr(model, "module") else model
    if want_aux and getattr(base_model, "architecture", "") == "phys_uvit":
        outputs = model(state, return_aux=True, compute_sed=False)
        aux = outputs[2]
        return outputs[0], outputs[1], aux["blueprint"], aux["log_compliance"], aux["conn_logit"]

    if want_blueprint:
        try:
            outputs = model(state, return_blueprint=True)
            if isinstance(outputs, tuple) and len(outputs) == 3:
                return outputs[0], outputs[1], outputs[2], None, None
            return outputs[0], outputs[1], None, None, None
        except TypeError:
            pass
    outputs = model(state)
    if isinstance(outputs, tuple) and len(outputs) == 3:
        return outputs[0], outputs[1], outputs[2], None, None
    return outputs[0], outputs[1], None, None, None


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_bp: float = LAMBDA_BLUEPRINT_WARMUP,
    lambda_log_c: float = 0.0,
    lambda_conn: float = 0.0,
) -> Dict[str, float]:
    """Train model for one epoch cleanly (compatible with 2-head, 3-head, and PhysUViT3D models)."""
    model.train()

    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_bp_loss = 0.0
    total_log_c_loss = 0.0
    total_conn_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        state = batch["state"].to(device)
        target_policy = batch["policy"].to(device)
        target_value = batch["value"].to(device)
        legal_mask = batch["legal_mask"].to(device) if "legal_mask" in batch else None
        policy_mask = batch["policy_mask"].to(device) if "policy_mask" in batch else None
        target_bp = batch["blueprint"].to(device) if "blueprint" in batch else None
        bp_mask = batch["blueprint_mask"].to(device) if "blueprint_mask" in batch else None
        target_log_c = batch["log_compliance"].to(device) if "log_compliance" in batch else None
        comp_mask = batch["compliance_mask"].to(device) if "compliance_mask" in batch else None
        target_conn = batch["conn_target"].to(device) if "conn_target" in batch else None
        conn_mask = batch["conn_mask"].to(device) if "conn_mask" in batch else None

        want_aux = bool(lambda_log_c > 0.0 or lambda_conn > 0.0)
        optimizer.zero_grad(set_to_none=True)
        pred_policy, pred_value, pred_bp, pred_log_c, pred_conn_logit = _forward_model_outputs(
            model,
            state,
            want_blueprint=(target_bp is not None and lambda_bp > 0.0),
            want_aux=want_aux,
        )

        loss, metrics = compute_total_loss(
            pred_policy=pred_policy,
            pred_value=pred_value,
            target_policy=target_policy,
            target_value=target_value,
            legal_mask=legal_mask,
            policy_mask=policy_mask,
            pred_blueprint=pred_bp,
            target_blueprint=target_bp,
            blueprint_mask=bp_mask,
            pred_log_c=pred_log_c,
            target_log_c=target_log_c,
            compliance_mask=comp_mask,
            pred_conn_logit=pred_conn_logit,
            target_conn=target_conn,
            conn_mask=conn_mask,
            lambda_bp=lambda_bp,
            lambda_log_c=lambda_log_c,
            lambda_conn=lambda_conn,
        )

        loss.backward()
        optimizer.step()

        total_loss += metrics["loss"]
        total_policy_loss += metrics["policy_loss"]
        total_value_loss += metrics["value_loss"]
        total_bp_loss += metrics["blueprint_loss"]
        total_log_c_loss += metrics["log_c_loss"]
        total_conn_loss += metrics["conn_loss"]
        num_batches += 1

    denom = max(num_batches, 1)
    return {
        "loss": total_loss / denom,
        "policy_loss": total_policy_loss / denom,
        "value_loss": total_value_loss / denom,
        "blueprint_loss": total_bp_loss / denom,
        "log_c_loss": total_log_c_loss / denom,
        "conn_loss": total_conn_loss / denom,
    }
