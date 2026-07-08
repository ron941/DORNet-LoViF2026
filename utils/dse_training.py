import torch
import torch.nn.functional as F


def encode_degradation_labels(de_id, degradation_to_idx, device):
    if torch.is_tensor(de_id):
        return de_id.long().to(device)
    if isinstance(de_id, (list, tuple)):
        labels = []
        for item in de_id:
            if torch.is_tensor(item):
                labels.append(int(item.item()))
            elif isinstance(item, bytes):
                labels.append(degradation_to_idx[item.decode()])
            elif isinstance(item, str):
                labels.append(degradation_to_idx[item])
            else:
                labels.append(int(item))
        return torch.tensor(labels, dtype=torch.long, device=device)
    if isinstance(de_id, str):
        return torch.tensor([degradation_to_idx[de_id]], dtype=torch.long, device=device)
    return torch.tensor(de_id, dtype=torch.long, device=device)


def input_psnr(degrad_patch, clean_patch):
    error = degrad_patch.float() - clean_patch.float()
    mse = error.square().flatten(1).mean(dim=1).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def severity_target(degrad_patch, clean_patch, labels, degradation_names):
    psnr = input_psnr(degrad_patch, clean_patch)
    ranges = {
        "Blur": (15.0, 35.0),
        "Haze": (10.0, 32.0),
        "Lowlight": (5.0, 25.0),
        "Rain": (15.0, 35.0),
        "Snow": (12.0, 35.0),
    }
    pmin_values = []
    pmax_values = []
    for label in labels.detach().cpu().tolist():
        name = degradation_names[label]
        pmin, pmax = ranges.get(name, (5.0, 35.0))
        pmin_values.append(pmin)
        pmax_values.append(pmax)
    pmin = torch.tensor(pmin_values, dtype=psnr.dtype, device=psnr.device)
    pmax = torch.tensor(pmax_values, dtype=psnr.dtype, device=psnr.device)
    return ((pmax - psnr) / (pmax - pmin).clamp_min(1e-6)).clamp(0.0, 1.0).unsqueeze(1)


def severity_ranking_loss(pred, target, labels, margin=0.05):
    pred = pred.flatten()
    target = target.flatten()
    losses = []
    for label in labels.unique():
        idx = torch.nonzero(labels == label, as_tuple=False).flatten()
        if idx.numel() < 2:
            continue
        diff_t = target[idx][:, None] - target[idx][None, :]
        diff_p = pred[idx][:, None] - pred[idx][None, :]
        mask = diff_t.abs() > 1e-4
        if mask.any():
            sign = diff_t.sign()
            losses.append(F.relu(margin - sign * diff_p)[mask].mean())
    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def supervised_contrastive_loss(z, labels, temperature):
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    z = z.float()
    logits = torch.matmul(z, z.t()) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    pos_mask = labels[:, None].eq(labels[None, :]) & ~eye
    if not pos_mask.any():
        return z.new_tensor(0.0)
    logits = logits.masked_fill(eye, torch.finfo(logits.dtype).min)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    valid = pos_mask.sum(dim=1) > 0
    loss = -(log_prob * pos_mask.float()).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1)
    return loss[valid].mean()


def compute_dse_loss(priors, degrad_patch, clean_patch, labels, degradation_names, ce_fn, opt):
    target = severity_target(degrad_patch, clean_patch, labels, degradation_names)
    ce_loss = ce_fn(priors["logits"], labels)
    reg_loss = F.l1_loss(priors["severity"], target)
    rank_loss = severity_ranking_loss(priors["severity"], target, labels)
    con_loss = supervised_contrastive_loss(priors["z_deg"], labels, opt.dse_temperature)
    total = (
        opt.dse_ce_weight * ce_loss
        + opt.dse_reg_weight * reg_loss
        + opt.dse_rank_weight * rank_loss
        + opt.dse_con_weight * con_loss
    )
    return total, ce_loss, reg_loss, rank_loss, con_loss, target


def quantile_severity_target(degrad_patch, clean_patch, labels, quantiles):
    psnr = input_psnr(degrad_patch, clean_patch)
    p5 = torch.tensor(
        [quantiles[str(int(label))]["p5"] for label in labels.detach().cpu()],
        device=psnr.device,
        dtype=psnr.dtype,
    )
    p95 = torch.tensor(
        [quantiles[str(int(label))]["p95"] for label in labels.detach().cpu()],
        device=psnr.device,
        dtype=psnr.dtype,
    )
    return ((p95 - psnr) / (p95 - p5).clamp_min(1e-6)).clamp(0, 1).unsqueeze(1)


def compute_masked_dse_loss(
    priors,
    degrad_patch,
    clean_patch,
    labels,
    ce_fn,
    quantiles,
    weights,
    temperature,
):
    valid = labels >= 0
    zero = priors["logits"].sum() * 0.0
    if not valid.any():
        return zero, {
            "ce": zero,
            "severity": zero,
            "ranking": zero,
            "contrastive": zero,
            "valid": 0,
        }
    selected_labels = labels[valid]
    target = quantile_severity_target(
        degrad_patch[valid],
        clean_patch[valid],
        selected_labels,
        quantiles,
    )
    ce_loss = ce_fn(priors["logits"][valid].float(), selected_labels)
    severity_loss = F.l1_loss(priors["severity"][valid].float(), target.float())
    ranking_loss = severity_ranking_loss(
        priors["severity"][valid].float(), target.float(), selected_labels
    )
    contrastive_loss = supervised_contrastive_loss(
        priors["z_deg"][valid], selected_labels, temperature
    )
    total = (
        weights["ce"] * ce_loss
        + weights["severity"] * severity_loss
        + weights["ranking"] * ranking_loss
        + weights["contrastive"] * contrastive_loss
    )
    return total, {
        "ce": ce_loss,
        "severity": severity_loss,
        "ranking": ranking_loss,
        "contrastive": contrastive_loss,
        "valid": int(valid.sum()),
    }
