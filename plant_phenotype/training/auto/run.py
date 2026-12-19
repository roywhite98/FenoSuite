"""Shared in-process and SSH entry point. Paths inside splits are relative to data_root."""
import argparse
import json
import os
from pathlib import Path

from . import read_json, save_json
from .planner import make_plan, save_plan, validate_batches
from .profiler import check_local_vram, inspect_data, profile
from .scheduler import Scheduler


def event_line(event):
    return "@@AUTO " + json.dumps(event, ensure_ascii=False, allow_nan=False)


def preflight(data_root, folder, use_cpu=False, cancel=lambda: False):
    try:
        analysis, splits = inspect_data(data_root, cancel)
        plan = make_plan(data_root, analysis, splits, use_cpu)
    except Exception as exc:
        save_json(folder / "preflight.json", {"errors": [str(exc)]})
        raise
    save_plan(folder, plan)
    return plan


def run(plan_path, *, plan=None, resume=False, profile_only=False, event_callback=None,
        cancel=lambda: False, ssh_worker=False):
    path = Path(plan_path).resolve()
    folder = path.parent
    if (folder / "state.json").exists() and not resume:
        raise ValueError("已有进度，请使用 --resume")
    if resume and profile_only:
        raise ValueError("--resume and --profile-only cannot be combined")
    supplied_plan = plan is not None
    if not supplied_plan:
        plan = read_json(path)
    emit = event_callback or (lambda event: print(event_line(event), flush=True))
    if not ssh_worker:
        check_local_vram(emit, use_cpu=plan.get("use_cpu", False))
    if supplied_plan and profile_only:
        folder.mkdir(parents=True, exist_ok=True)
        emit(dict(event="run_dir", path=str(folder)))
    if "splits" not in plan:
        if resume:
            raise ValueError("Cannot resume without a frozen split")
        options = {k: plan[k] for k in ("steps", "minimum_epochs", "fine_epochs", "validation_steps",
                                         "fine_validation_steps") if k in plan}
        plan = preflight(plan["data_root"], folder, plan.get("use_cpu", False), cancel)
        plan.update(options)
    if profile_only or "profiles" not in plan:
        profile(plan, emit, cancel)
        save_plan(folder, plan)
        if path.name != "plan.json":
            save_json(path, plan)
        if profile_only:
            return plan
        # A single CLI invocation can both profile and train.
        if not ssh_worker:
            check_local_vram(emit, use_cpu=plan["use_cpu"])
    else:
        validate_batches(plan)
        if supplied_plan:
            save_plan(folder, plan)
    return Scheduler(plan, folder, emit, cancel, resume).run(replay=resume and event_callback is not None)


def main():
    parser = argparse.ArgumentParser(description="AutoTrain")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    stop_file = args.plan.parent / "stop"
    ssh_worker = os.environ.get("FENOSUITE_AUTO_SSH_WORKER") == "1"
    run(args.plan, resume=args.resume, profile_only=args.profile_only, cancel=stop_file.exists,
        ssh_worker=ssh_worker)


if __name__ == "__main__":
    main()
