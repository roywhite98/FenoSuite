from collections.abc import Mapping
from typing import Optional

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from plant_phenotype.models.outputs import segmentation_logits


def _reduce_weighted_loss(loss_per_pixel: torch.Tensor, weight_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """对逐像素损失按 weight_mask 加权后求平均。"""
    if weight_mask is None:
        return loss_per_pixel.mean()
    weight_mask = weight_mask.expand_as(loss_per_pixel)
    return (loss_per_pixel * weight_mask).sum() / (weight_mask.sum() + 1e-8)


def _valid_mask_from_weights(weight_mask: Optional[torch.Tensor], ref: torch.Tensor) -> Optional[torch.Tensor]:
    """将 weight_mask > 0 转为有效像素掩码（weight_mask == 0 的低置信/忽略像素不计入损失）。"""
    if weight_mask is None:
        return None
    valid = (weight_mask > 0).to(dtype=ref.dtype, device=ref.device)
    if valid.ndim == 3 and ref.ndim == 4:
        valid = valid.unsqueeze(1)
    elif valid.ndim == 4 and ref.ndim == 3:
        valid = valid.squeeze(1)
    return valid


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def _soft_skel(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(max(1, iters - 1)):
        cur = _soft_erode(cur)
        img1 = _soft_open(cur)
        delta = F.relu(cur - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDiceLoss(nn.Module):
    """拓扑保连通中心线 Dice 损失（clDice），强化细长根系的连通性与防断裂。"""

    def __init__(self, iters: int = 3, smooth: float = 1.0) -> None:
        super().__init__()
        self.iters = max(1, int(iters))
        self.smooth = float(smooth)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if logits.shape[1] > 1:
            probs = 1.0 - logits.float().softmax(1)[:, :1]
            tgt = (targets > 0).float()
            if tgt.ndim == 3:
                tgt = tgt.unsqueeze(1)
        else:
            probs = torch.sigmoid(logits.float())
            tgt = targets.float()
            if tgt.ndim == 3:
                tgt = tgt.unsqueeze(1)
        valid = _valid_mask_from_weights(weight_mask, probs)
        if valid is not None:
            probs = probs * valid
            tgt = tgt * valid
        skel_pred = _soft_skel(probs, self.iters)
        skel_true = _soft_skel(tgt, self.iters)
        tprec = (torch.sum(skel_pred * tgt, dim=(1, 2, 3)) + self.smooth) / (
            torch.sum(skel_pred, dim=(1, 2, 3)) + self.smooth
        )
        tsens = (torch.sum(skel_true * probs, dim=(1, 2, 3)) + self.smooth) / (
            torch.sum(skel_true, dim=(1, 2, 3)) + self.smooth
        )
        cl_dice = 2.0 * (tprec * tsens) / (tprec + tsens + 1e-8)
        return (1.0 - cl_dice).mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if logits.shape[1] > 1:
            # Sum by class without allocating a full one-hot label tensor.
            probs = logits.float().softmax(1).flatten(2)
            labels = targets.long().reshape(logits.shape[0], 1, -1)
            if weight_mask is not None:
                valid = (weight_mask > 0).to(dtype=probs.dtype, device=probs.device).reshape(logits.shape[0], -1)
                probs = probs * valid.unsqueeze(1)
                ones = valid
            else:
                ones = torch.ones((logits.shape[0], labels.shape[2]), dtype=probs.dtype, device=probs.device)
            matched = probs.gather(1, labels).squeeze(1)
            pred = probs.sum(2)
            intersection = torch.zeros_like(pred).scatter_add_(1, labels[:, 0], matched)
            truth = torch.zeros_like(pred).scatter_add_(1, labels[:, 0], ones)
            dice = (2 * intersection + self.smooth) / (pred + truth + self.smooth)
            return 1 - dice[:, 1:].mean()
        probs = torch.sigmoid(logits)
        valid = _valid_mask_from_weights(weight_mask, probs)
        if valid is not None:
            probs = probs * valid
            targets = targets * valid
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        loss = 1.0 - dice
        return loss.mean()


def _binary_effective_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    bootstrap_weight: float = 0.0,
) -> torch.Tensor:
    eff = targets
    if label_smoothing > 0.0:
        eff = eff * (1.0 - label_smoothing) + 0.5 * label_smoothing
    if bootstrap_weight > 0.0:
        pred_prob = torch.sigmoid(logits.detach()).to(dtype=eff.dtype)
        eff = (1.0 - bootstrap_weight) * eff + bootstrap_weight * pred_prob
    return eff


class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: Optional[float] = None,
        label_smoothing: float = 0.0,
        bootstrap_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.label_smoothing = float(label_smoothing)
        self.bootstrap_weight = float(bootstrap_weight)
        self._bootstrap_active = False
        self.dice = DiceLoss()
        if pos_weight is not None:
            self.register_buffer("_pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
            self.bce = nn.BCEWithLogitsLoss(pos_weight=self._pos_weight)
        else:
            self._pos_weight = None
            self.bce = nn.BCEWithLogitsLoss()

    def to(self, device):
        self.bce.to(device)
        self.dice.to(device)
        return super().to(device)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: (N, 1, H, W)
            targets: (N, 1, H, W) 0/1
            weight_mask: (N, 1, H, W) 可选，像素权重；0 表示忽略区域（如伪标签不确定像素）
        """
        beta = self.bootstrap_weight if self._bootstrap_active else 0.0
        eff_targets = _binary_effective_targets(
            logits, targets, label_smoothing=self.label_smoothing, bootstrap_weight=beta
        )
        loss_dice = self.dice(logits, eff_targets, weight_mask)

        if weight_mask is not None:
            # 逐像素 BCE 加权，weight_mask == 0 的忽略像素不参与梯度
            bce_per_pixel = F.binary_cross_entropy_with_logits(
                logits, eff_targets, reduction="none", pos_weight=self._pos_weight
            )
            loss_bce = _reduce_weighted_loss(bce_per_pixel, weight_mask)
        else:
            loss_bce = self.bce(logits, eff_targets)

        return self.bce_weight * loss_bce + self.dice_weight * loss_dice


class CascadedMultiScaleDiceLoss(nn.Module):
    """
    级联多尺度 DICE 损失：在三个尺度（完整、1/4、1/16）上分别计算 DICE 并线性组合，
    通过跨尺度监督增强模型对细节与整体上下文的特征感知与泛化能力。
    """

    def __init__(
        self,
        scale_factors: tuple = (1, 4, 16),
        scale_weights: Optional[tuple] = None,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.scale_factors = scale_factors
        if scale_weights is not None:
            self.scale_weights = tuple(scale_weights)
        else:
            self.scale_weights = tuple(1.0 / len(scale_factors) for _ in scale_factors)
        self.smooth = smooth
        self._dice = DiceLoss(smooth=smooth)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: (N, 1, H, W) 模型预测 logits
            targets: (N, 1, H, W) 二值 mask 0/1
            weight_mask: 未使用，仅为与 BCEDiceLoss 接口一致
        """
        if logits.dim() == 3:
            logits = logits.unsqueeze(1)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)
        n, _, h, w = logits.shape
        total = None
        for scale_factor, weight in zip(self.scale_factors, self.scale_weights):
            if scale_factor == 1:
                logits_s = logits
                targets_s = targets
                weight_s = weight_mask
            else:
                h_s = max(1, h // scale_factor)
                w_s = max(1, w // scale_factor)
                size_s = (h_s, w_s)
                logits_s = F.interpolate(
                    logits, size=size_s, mode="bilinear", align_corners=False
                )
                if logits.size(1) > 1:
                    targets_s = F.interpolate(targets.float(), size=size_s, mode="nearest").long()
                else:
                    targets_s = F.interpolate(
                        targets.float(), size=size_s, mode="bilinear", align_corners=False
                    )
                    targets_s = (targets_s >= 0.5).float()
                if weight_mask is not None:
                    wm = weight_mask.float()
                    if wm.ndim == 3:
                        wm = wm.unsqueeze(1)
                    weight_s = F.interpolate(wm, size=size_s, mode="nearest")
                else:
                    weight_s = None
            scale_loss = self._dice(logits_s, targets_s, weight_s)
            if total is None:
                total = weight * scale_loss
            else:
                total = total + weight * scale_loss
        if total is None:
            total = torch.zeros(1, device=logits.device, dtype=logits.dtype).squeeze(0)
        return total


class BCECascadedMultiScaleDiceLoss(nn.Module):
    """
    BCE + 级联多尺度 DICE：主监督为 BCE，DICE 部分在完整、1/4、1/16 三尺度上线性组合。
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: Optional[float] = None,
        cascaded_scale_factors: tuple = (1, 4, 16),
        cascaded_scale_weights: Optional[tuple] = None,
        dice_smooth: float = 1.0,
        label_smoothing: float = 0.0,
        bootstrap_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.label_smoothing = float(label_smoothing)
        self.bootstrap_weight = float(bootstrap_weight)
        self._bootstrap_active = False
        self.cascaded_dice = CascadedMultiScaleDiceLoss(
            scale_factors=cascaded_scale_factors,
            scale_weights=cascaded_scale_weights,
            smooth=dice_smooth,
        )
        if pos_weight is not None:
            self.register_buffer("_pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
            self.bce = nn.BCEWithLogitsLoss(pos_weight=self._pos_weight)
        else:
            self._pos_weight = None
            self.bce = nn.BCEWithLogitsLoss()

    def to(self, device):
        self.bce.to(device)
        self.cascaded_dice.to(device)
        return super().to(device)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        beta = self.bootstrap_weight if self._bootstrap_active else 0.0
        eff_targets = _binary_effective_targets(
            logits, targets, label_smoothing=self.label_smoothing, bootstrap_weight=beta
        )
        loss_dice = self.cascaded_dice(logits, eff_targets, weight_mask)
        if weight_mask is not None:
            bce_per_pixel = F.binary_cross_entropy_with_logits(
                logits, eff_targets, reduction="none", pos_weight=self._pos_weight
            )
            loss_bce = _reduce_weighted_loss(bce_per_pixel, weight_mask)
        else:
            loss_bce = self.bce(logits, eff_targets)
        return self.bce_weight * loss_bce + self.dice_weight * loss_dice


class MulticlassSegmentationLoss(nn.Module):
    """Cross entropy plus foreground soft Dice for mutually exclusive classes."""

    def __init__(self, cfg: dict, cascaded: bool):
        super().__init__()
        self.ce_weight = cfg.get("ce_weight", cfg.get("bce_weight", 0.5))
        self.dice_weight = cfg.get("dice_weight", 0.5)
        self.pos_weight = cfg.get("pos_weight")
        self.label_smoothing = float(cfg.get("label_smoothing", 0.0))
        self.bootstrap_weight = float(cfg.get("bootstrap_weight", 0.0))
        self._bootstrap_active = False
        smooth = cfg.get("dice_smooth", 1.0)
        self.dice = CascadedMultiScaleDiceLoss(
            scale_factors=cfg.get("cascaded_scale_factors", (1, 4, 16)),
            scale_weights=cfg.get("cascaded_scale_weights") or None,
            smooth=smooth,
        ) if cascaded else DiceLoss(smooth)

    def forward(self, logits, targets, weight_mask=None):
        if targets.ndim == 4:
            targets = targets.squeeze(1)
        labels = targets.long()
        ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=self.label_smoothing)
        beta = self.bootstrap_weight if self._bootstrap_active else 0.0
        if beta > 0.0:
            probs_det = F.softmax(logits.detach(), dim=1)
            log_probs = F.log_softmax(logits, dim=1)
            self_ce = -(probs_det * log_probs).sum(dim=1)
            ce = (1.0 - beta) * ce + beta * self_ce
        ce_weights = weight_mask
        if ce_weights is not None:
            ce_weights = ce_weights.reshape_as(ce)
        elif self.pos_weight is not None:
            ce_weights = torch.where(labels > 0, float(self.pos_weight), 1.0)
        return (self.ce_weight * _reduce_weighted_loss(ce, ce_weights)
                + self.dice_weight * self.dice(logits, labels, weight_mask))


def auxiliary_targets(targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inner 8-connected boundary and per-image normalized class distance.

    Pixels outside the crop are background. Measure distance to the closest
    pixel outside each class, including neighbors of another foreground class.
    """
    from scipy.ndimage import distance_transform_edt

    labels = targets.detach().float()
    if labels.ndim == 3:
        labels = labels.unsqueeze(1)
    padded = F.pad(labels, (1, 1, 1, 1), value=0)
    low = -F.max_pool2d(-padded, kernel_size=3, stride=1)
    high = F.max_pool2d(padded, kernel_size=3, stride=1)
    edge = ((labels > 0) & (low != high)).float()
    masks = labels[:, 0].cpu().numpy()
    distances = np.zeros(masks.shape, dtype=np.float32)
    for index, mask in enumerate(masks):
        distance = distances[index]
        for label in np.unique(mask):
            if label:
                distance += distance_transform_edt(np.pad(mask == label, 1))[1:-1, 1:-1]
        maximum = distance.max()
        if maximum > 0:
            distances[index] = distance / maximum
    distance_target = torch.from_numpy(distances[:, None]).to(device=targets.device)
    return edge, distance_target


class SegmentationWithAuxiliaryLoss(nn.Module):
    """Keep tensor-model losses unchanged; supervise all present auxiliary heads and optional clDice.

    ``loss.edge_weight`` scales boundary BCE and ``loss.distance_weight`` scales
    MSE on the distance head's raw regression output. Both default to 0.2 and
    may be set to zero independently.
    """

    def __init__(
        self,
        segmentation_loss: nn.Module,
        edge_weight: float = 0.2,
        distance_weight: float = 0.2,
        *,
        cldice_weight: float = 0.0,
        cldice_iters: int = 3,
        cldice_warmup_epochs: int = 0,
        cldice_classes=None,
        bootstrap_warmup_epochs: int = 5,
    ) -> None:
        super().__init__()
        if (
            not np.isfinite(edge_weight)
            or not np.isfinite(distance_weight)
            or not np.isfinite(cldice_weight)
            or min(edge_weight, distance_weight, cldice_weight) < 0
        ):
            raise ValueError("Auxiliary loss weights must be finite and nonnegative")
        self.segmentation_loss = segmentation_loss
        self.edge_weight = edge_weight
        self.distance_weight = distance_weight
        self.cldice_weight = self.target_cldice_weight = float(cldice_weight)
        self.cldice_warmup_epochs = cldice_warmup_epochs
        self.cldice_classes = cldice_classes
        self.cldice = SoftClDiceLoss(iters=cldice_iters) if self.cldice_weight > 0 else None
        self.bootstrap_warmup_epochs = max(0, int(bootstrap_warmup_epochs))

    def set_epoch(self, epoch: int) -> None:
        """控制噪声容忍自举（Soft Bootstrapping）在预热轮次后激活。"""
        if self.cldice_warmup_epochs > 0:
            self.cldice_weight = self.target_cldice_weight * min(1., epoch / self.cldice_warmup_epochs)
        active = int(epoch) > self.bootstrap_warmup_epochs
        if hasattr(self.segmentation_loss, "_bootstrap_active"):
            self.segmentation_loss._bootstrap_active = active

    def forward(self, outputs, targets: torch.Tensor,
                weight_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        seg_logits = segmentation_logits(outputs)
        loss = self.segmentation_loss(seg_logits, targets, weight_mask)
        if self.cldice is not None and self.cldice_weight > 0:
            if self.cldice_classes and seg_logits.shape[1] > 1:
                # One-vs-rest log odds preserve the softmax probability of each thin class.
                logits = seg_logits.float()
                topology = logits.new_zeros(())
                pixels = logits.new_zeros(())
                for i in self.cldice_classes:
                    rest = torch.cat((logits[:, :i], logits[:, i + 1:]), dim=1)
                    odds = logits[:, i:i + 1] - torch.logsumexp(rest, dim=1, keepdim=True)
                    target = (targets == i).float()
                    count = target.sum()
                    topology = topology + count * self.cldice(odds, target, weight_mask)
                    pixels = pixels + count
                loss = loss + self.cldice_weight * topology / pixels.clamp_min(1)
            else:
                loss = loss + self.cldice_weight * self.cldice(seg_logits, targets, weight_mask)
        if not isinstance(outputs, Mapping):
            return loss
        use_edge = self.edge_weight > 0 and "edge" in outputs
        use_distance = self.distance_weight > 0 and "distance" in outputs
        if use_edge or use_distance:
            edge_target, distance_target = auxiliary_targets(targets)
            valid = _valid_mask_from_weights(weight_mask, edge_target)
            if use_edge:
                if valid is not None and (valid == 0).any():
                    edge_loss = _reduce_weighted_loss(
                        F.binary_cross_entropy_with_logits(outputs["edge"], edge_target, reduction="none"),
                        valid,
                    )
                else:
                    edge_loss = F.binary_cross_entropy_with_logits(outputs["edge"], edge_target)
                loss = loss + self.edge_weight * edge_loss
            if use_distance:
                if outputs["distance"].shape != distance_target.shape:
                    raise ValueError("Distance prediction and target must have the same shape")
                if valid is not None and (valid == 0).any():
                    dist_loss = _reduce_weighted_loss(
                        F.mse_loss(outputs["distance"], distance_target, reduction="none"),
                        valid,
                    )
                else:
                    dist_loss = F.mse_loss(outputs["distance"], distance_target)
                loss = loss + self.distance_weight * dist_loss
        return loss


def build_criterion(loss_cfg: dict, device: torch.device, num_classes: int = 1) -> nn.Module:
    """
    根据配置构建损失函数，使 loss 在配置中可选。
    支持类型：bce_dice（默认）、bce_cascaded_multiscale_dice。多类别用交叉熵替代 BCE。
    """
    loss_cfg = loss_cfg or {}
    loss_type = (loss_cfg.get("type") or "bce_dice").lower().strip()
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
    bootstrap_weight = float(loss_cfg.get("bootstrap_weight", 0.0))
    if num_classes > 1:
        criterion = MulticlassSegmentationLoss(loss_cfg, loss_type == "bce_cascaded_multiscale_dice")
    elif loss_type == "bce_cascaded_multiscale_dice":
        weights_cfg = loss_cfg.get("cascaded_scale_weights")
        cascaded_weights = tuple(weights_cfg) if weights_cfg else None
        criterion = BCECascadedMultiScaleDiceLoss(
            bce_weight=loss_cfg.get("bce_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
            pos_weight=loss_cfg.get("pos_weight", None),
            cascaded_scale_factors=tuple(loss_cfg.get("cascaded_scale_factors", [1, 4, 16])),
            cascaded_scale_weights=cascaded_weights,
            dice_smooth=loss_cfg.get("dice_smooth", 1.0),
            label_smoothing=label_smoothing,
            bootstrap_weight=bootstrap_weight,
        )
    else:
        criterion = BCEDiceLoss(
            bce_weight=loss_cfg.get("bce_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
            pos_weight=loss_cfg.get("pos_weight", None),
            label_smoothing=label_smoothing,
            bootstrap_weight=bootstrap_weight,
        )
    return SegmentationWithAuxiliaryLoss(
        criterion,
        edge_weight=float(loss_cfg.get("edge_weight", 0.2)),
        distance_weight=float(loss_cfg.get("distance_weight", 0.2)),
        cldice_weight=float(loss_cfg.get("cldice_weight", 0.0)),
        cldice_classes=loss_cfg.get("cldice_classes"),
        cldice_warmup_epochs=int(loss_cfg.get("cldice_warmup_epochs", 0)),
        cldice_iters=int(loss_cfg.get("cldice_iters", 3)),
        bootstrap_warmup_epochs=int(loss_cfg.get("bootstrap_warmup_epochs", 5)),
    ).to(device)
