"""Build portable candidate configurations from training/validation data only."""
import math
from pathlib import Path

import yaml

from . import DEFAULT_FINE_EPOCHS, EFFECTIVE_BATCH, read_json, save_json

MODELS = ("unet", "unetplusplus", "segformer", "mobile_sam", "deeplabv3plus")
CONFIGS = Path(__file__).resolve().parents[2] / "resources" / "configs"


def choose_monitor(stats):
    # Class names break ties only. A name alone can't turn a compact mask into a root.
    thin = other = 0
    for row in stats:
        row["root_hint"] = "根" in row["name"] or "root" in row["name"].lower()
        elongated = row["width"] <= 12 and (row["length_ratio"] >= 4 or row["branches"] >= 3)
        row["monitor"] = "cldice" if elongated else "dice"
        if elongated:
            thin += row["pixels"]
        else:
            other += row["pixels"]
    tie = any(r["root_hint"] and r["monitor"] == "cldice" for r in stats)
    return "cldice" if thin > other or (thin == other and tie) else "dice"


def set_monitor(cfg, analysis, override=None):
    monitor = override or analysis["monitor"]
    if monitor not in ("dice", "cldice"):
        raise ValueError("Unknown metric")
    labels = [override or c["monitor"] for c in analysis["morphology"]]
    cfg["train"].update(monitor=monitor, class_monitors=labels)
    cfg["loss"].update(cldice_weight=0.3 if "cldice" in labels else 0., cldice_warmup_epochs=5,
                       cldice_classes=[i for i, key in enumerate(labels, 1) if key == "cldice"])


def make_plan(data_root, analysis, splits, use_cpu=False):
    configs = {}
    fg = analysis["foreground"]
    for name in MODELS:
        cfg = yaml.safe_load((CONFIGS / (name + ".yaml")).read_text(encoding="utf-8"))
        cfg["data"] = {"normalize": "auto"}
        cfg["model"].update(classes=analysis["channels"], label_classes=splits["classes"])
        sam = name == "mobile_sam"
        if sam:
            from plant_phenotype.datasets.paths import workspace_root
            checkpoint = Path(cfg["model"]["checkpoint"])
            if checkpoint.as_posix() == "workspace/weights/mobile_sam.pt":
                checkpoint = workspace_root() / "weights/mobile_sam.pt"
            cfg["model"]["checkpoint"] = str(checkpoint.resolve())
        train = cfg["train"]
        for key in ("save_dir", "epochs", "early_stop_patience"):
            train.pop(key, None)
        train.update(patch_size=[analysis["patch_size"]] * 2, val_mode="sliding_window",
                     lr=1e-4 if sam or name == "segformer" else 1e-3,
                     encoder_lr_scale=0.1 if sam else 1., num_workers=0,
                     lr_schedule="cosine", warmup_epochs=1, enable_visualization=False,
                     undersample_background=0.5 if analysis["empty"] > 0.3 else 1.,
                     foreground_crop_prob=0.7 if fg < 0.05 else 0.5)
        cfg["loss"].update(pos_weight=min(10., max(1., math.sqrt((1 - fg) / max(fg, 1e-9)))))
        if fg < 0.05:
            cfg["loss"].update(dice_weight=0.7, bce_weight=0.3)
        set_monitor(cfg, analysis)
        configs[name] = cfg
    return dict(data_root=str(Path(data_root).resolve()), splits=splits, analysis=analysis, use_cpu=use_cpu,
                configs=configs, steps=[200, 500, 1000], minimum_epochs=[5, 8, 12],
                effective_batch_size=EFFECTIVE_BATCH, validation_steps=25, fine_validation_steps=10,
                fine_epochs=DEFAULT_FINE_EPOCHS)


def minimum_batch(cfg):
    return 2 if cfg["model"]["name"] == "deeplabv3+" else 1


def physical_batches(cfg, limit, effective=EFFECTIVE_BATCH):
    return [b for b in range(minimum_batch(cfg), min(limit, effective) + 1) if effective % b == 0]


def iters_per_epoch(plan, cfg):
    n = len(plan["splits"]["train"])
    if "effective_batch_size" in plan:
        return math.ceil(n / plan["effective_batch_size"])
    t = cfg["train"]
    batch = min(n, t["batch_size"])
    weighted = t.get("undersample_background", 1) < 1 or t.get("oversample_foreground", 1) > 1
    return math.ceil(n / batch) if n < batch * 4 or weighted else n // batch


def stage_length(plan, cfg, phase):
    """New jobs count optimizer steps. Legacy jobs retain epoch-based checkpoints."""
    updates = iters_per_epoch(plan, cfg)
    if phase == "fine":
        return plan["fine_epochs"] * (updates if "effective_batch_size" in plan else 1)
    minimum = plan["minimum_epochs"][phase - 1]
    steps = plan["steps"][phase - 1]
    if "effective_batch_size" in plan:
        return max(steps, minimum * updates)
    return max(minimum, math.ceil(steps / updates))


def validation_interval(plan, phase):
    interval = plan["fine_validation_steps" if phase == "fine" else "validation_steps"]
    if type(interval) is not int or interval < 1:
        raise ValueError("验证间隔必须是正整数。")
    return interval


def validate_batches(plan):
    """Apply the same microbatch constraints to YAML and direct CLI plans."""
    if "effective_batch_size" not in plan:
        return
    if plan["effective_batch_size"] != EFFECTIVE_BATCH or type(plan["effective_batch_size"]) is not int:
        raise ValueError(f"有效批量必须为 {EFFECTIVE_BATCH}。")
    for name, cfg in plan["configs"].items():
        if name not in plan.get("profiles", {}):
            continue
        limit = min(plan["profiles"][name]["batch_size"], len(plan["splits"]["train"]))
        allowed = physical_batches(cfg, limit)
        batch = cfg["train"]["batch_size"]
        if type(batch) is not int or batch not in allowed:
            raise ValueError(f"{name}: batch_size 必须为 {allowed} 中的一项。")


def estimate_seconds(plan):
    """Average survivor cost, assuming no extensions and the full fine-tuning budget."""
    total = 0
    for phase, cap in ((1, len(plan["configs"])), (2, 3), (3, 2), ("fine", 1)):
        costs = []
        for name, cfg in plan["configs"].items():
            profile = plan["profiles"][name]
            length = stage_length(plan, cfg, phase)
            if "effective_batch_size" in plan:
                batches = length * (plan["effective_batch_size"] // cfg["train"]["batch_size"])
                checks = math.ceil(length / validation_interval(plan, phase))
            else:
                batches, checks = length * iters_per_epoch(plan, cfg), length
            validation = profile["inference"] * plan["analysis"].get("validation_windows", 0)
            costs.append(batches * profile["seconds"] + checks * (validation + profile.get("save_seconds", 0)))
        total += sum(costs) * min(cap, len(costs)) / max(1, len(costs))
    return total


def save_plan(folder, plan):
    save_json(folder / "plan.json", plan)
    save_json(folder / "preflight.json", dict(plan["analysis"], profiles=plan.get("profiles", {}),
                                             device=plan.get("device"), excluded=plan.get("excluded", {})))
    for name, cfg in plan["configs"].items():
        if name not in MODELS:
            raise ValueError(name)
        (folder / name).mkdir(exist_ok=True)
        (folder / name / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                                   encoding="utf-8")


def confirm(folder, selected=None, monitor=None, fine_epochs=None, *, save=True):
    plan = read_json(folder / "plan.json")
    configs = {}
    for name in plan["configs"]:
        if selected is not None and name not in selected:
            continue
        cfg = yaml.safe_load((folder / name / "config.yaml").read_text(encoding="utf-8"))
        if monitor:
            set_monitor(cfg, plan["analysis"], monitor)
        t = cfg["train"]
        if not monitor and t["monitor"] != plan["analysis"]["monitor"]:
            set_monitor(cfg, plan["analysis"], t["monitor"])
        if configs and t["class_monitors"] != next(iter(configs.values()))["train"]["class_monitors"]:
            raise ValueError("请为所有候选模型选择相同的排名指标。")
        if (type(t["batch_size"]) is not int or not 1 <= t["batch_size"] <= 16
                or not math.isfinite(t["lr"]) or t["lr"] <= 0):
            raise ValueError(f"{name}: invalid batch_size or lr")
        configs[name] = cfg
    if not configs:
        raise ValueError("请至少选择一个可用模型。")
    plan["configs"] = configs
    if fine_epochs is not None:
        if int(fine_epochs) < 1:
            raise ValueError("fine_epochs must be positive")
        plan["fine_epochs"] = int(fine_epochs)
    if plan.get("profiles"):
        validate_batches(plan)
        plan["estimate"] = estimate_seconds(plan)
    if save:
        save_plan(folder, plan)
    return plan
