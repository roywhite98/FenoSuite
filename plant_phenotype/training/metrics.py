import numpy as np
import torch


@torch.no_grad()
def class_counts(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-channel intersections and predicted/true pixel counts, additive across batches."""
    n = logits.shape[1]
    pred = logits.argmax(1).flatten()
    truth = targets.long().flatten()
    return torch.stack([torch.bincount(x, minlength=n) for x in (pred[pred == truth], pred, truth)])


def foreground_scores(counts: torch.Tensor) -> tuple[float, float]:
    """Macro Dice and IoU, excluding classes absent from both prediction and truth."""
    intersection, pred, truth = counts[:, 1:].double()
    total = pred + truth
    present = total > 0
    if not present.any():
        return 1.0, 1.0
    intersection, total = intersection[present], total[present]
    return (2 * intersection / total).mean().item(), (intersection / (total - intersection)).mean().item()


@torch.no_grad()
def dice_coef(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    if logits.shape[1] > 1:
        return foreground_scores(class_counts(logits, targets))[0]
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + 1e-7) / (union + 1e-7)
    return dice.mean().item()


@torch.no_grad()
def iou_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    if logits.shape[1] > 1:
        return foreground_scores(class_counts(logits, targets))[1]
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection
    iou = (intersection + 1e-7) / (union + 1e-7)
    return iou.mean().item()


def cldice_counts(prediction, target, remove_small_objects=0):
    """Additive skeleton hits/lengths for one pair of binary masks or probabilities."""
    from skimage.morphology import skeletonize
    from plant_phenotype.segmentation.predict import _remove_small

    pred = np.asarray(prediction) > 0.5
    truth = np.asarray(target) > 0
    if remove_small_objects > 1:
        pred = _remove_small(pred.astype(np.uint8), remove_small_objects).astype(bool)
    if not pred.any() and not truth.any():
        return np.zeros(4, dtype=np.int64)
    sp = skeletonize(np.ascontiguousarray(pred))
    st = skeletonize(np.ascontiguousarray(truth))
    return np.array([(sp & truth).sum(), sp.sum(), (st & pred).sum(), st.sum()])


def cldice_score(counts):
    hp, p, ht, t = map(int, counts)
    if not (p or t):
        return 1.0
    return 2 * hp * ht / (hp * t + ht * p) if hp and ht else 0.0


class SegmentationMetrics:
    """Postprocessed micro scores per class, weighted by ground-truth pixels."""

    def __init__(self, channels, minimum=0, monitors=None, *, threshold=None, hysteresis_low=None):
        self.minimum = minimum
        self.threshold = threshold
        self.hysteresis_low = hysteresis_low
        self.counts = np.zeros((max(1, channels - 1), 7), dtype=np.int64)
        self.monitors = monitors
        self.postprocess_scores = True

    @classmethod
    def from_config(cls, cfg):
        from plant_phenotype.segmentation.predict import prediction_parameters, advanced_prediction_options
        _, threshold, minimum = prediction_parameters(cfg)
        return cls(cfg["model"]["classes"], minimum, cfg["train"].get("class_monitors"),
                   threshold=threshold, hysteresis_low=advanced_prediction_options(cfg)["hysteresis_low"])

    def update(self, logits, masks):
        pairs = []
        from plant_phenotype.segmentation.predict import postprocess
        for output, mask in zip(logits.detach().float().cpu().numpy(), masks.cpu().numpy()):
            size = output.shape[-2:]
            pred = postprocess(output, size, size, self.threshold, self.minimum, hysteresis_low=self.hysteresis_low)
            if len(output) == 1:
                pred = pred > 0
            truth = mask.reshape(size)
            for i, row in enumerate(self.counts, 1):
                p, t = pred == i, truth == i
                row[:3] += [(p & t).sum(), p.sum(), t.sum()]
                row[3:] += cldice_counts(p, t)
            pairs.append((pred, truth))
        return pairs

    def scores(self):
        hit, pred, gt = self.counts[:, :3].T
        total = pred + gt
        weights = gt if gt.any() else np.maximum(1, pred)
        dice = np.where(total, 2 * hit / np.maximum(total, 1), 1.)
        iou = np.where(total, hit / np.maximum(total - hit, 1), 1.)
        cldice = np.array([cldice_score(row[3:]) for row in self.counts])
        values = dict(dice=dice, iou=iou, cldice=cldice)
        if self.monitors:
            thin = np.array(self.monitors) == "cldice"
            values.update(primary=np.where(thin, cldice, dice), secondary=np.where(thin, dice, iou))
        return {key: float(np.average(value, weights=weights)) for key, value in values.items()}
