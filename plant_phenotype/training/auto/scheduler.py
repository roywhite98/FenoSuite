"""Successive halving with resumable per-model optimizer and round state."""
from copy import deepcopy
import gc
import math
import shutil
import time

import torch

from ..train import _run_training_impl
from . import read_json, save_json
from .planner import iters_per_epoch, minimum_batch, MODELS, stage_length, validation_interval
from .profiler import is_oom
from .report import comparison, evaluate, report

BAND = 0.005


def _position(event):
    return event.get("step", event["epoch"])


def ema(events, key):
    recent = events[-3:]
    value = recent[0][key]
    for row in recent[1:]:
        value = (row[key] + value) / 2
    return value


def promote(rows, limit):
    cutoff = rows[min(limit, len(rows)) - 1]["primary"]
    return [r["model"] for r in rows if cutoff - r["primary"] < BAND]


def should_extend(rows, limit, history):
    if len(rows) <= limit:
        return False
    cutoff = rows[limit - 1]["primary"]
    for row in rows:
        recent = history[row["model"]][-3:]
        if (len(recent) == 3 and abs(row["primary"] - cutoff) < BAND and
                (recent[-1]["primary"] - recent[0]["primary"]) / 2 > BAND):
            return True
    return False


def export_best(folder, name, filename="best_model.pth"):
    dest = folder / "best" / filename
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    shutil.copyfile(folder / name / "best.pth", tmp)
    tmp.replace(dest)


class Scheduler:
    def __init__(self, plan, folder, emit, cancel, resume):
        self.plan, self.folder, self.emit, self.cancel = plan, folder, emit, cancel
        names = list(plan["configs"])
        if not names or not set(names).issubset(MODELS):
            raise ValueError("无可用模型，请检查权重与训练环境。")
        self.path = folder / "state.json"
        if self.path.exists() and not resume:
            raise ValueError("已有进度，请使用 --resume")
        self.state = read_json(self.path) if resume else dict(
            phase=1, active=names, extended=False, jobs={}, failed={}, retries={}, status={})
        if not set(self.state["active"]).issubset(names):
            raise ValueError("任务配置与保存的模型清单不一致。")
        self.history = {}
        for name in names:
            file = folder / name / "history.json"
            events = read_json(file) if resume and file.exists() else []
            if resume and name in self.state["active"] and self.state["phase"] not in ("evaluate", "finished"):
                last = folder / name / ("fine_last.pth" if self.state["phase"] == "fine" else "last.pth")
                if last.exists():
                    # The process may have been stopped between checkpoint and history writes.
                    event = torch.load(last, map_location="cpu", weights_only=True, mmap=True)["event"]
                    job = self.state["jobs"].get(name, {})
                    event.update(start=job.get("start", 0), target=job.get("end", _position(event)), remaining=0.)
                    if not events or (events[-1]["round"], _position(events[-1])) != (event["round"], _position(event)):
                        events.append(event)
                        save_json(file, events)
            self.history[name] = events
        self.save()

    def save(self):
        save_json(self.path, self.state)

    def check(self):
        if self.cancel():
            raise RuntimeError("cancelled")

    def board(self):
        rows = []
        for name, events in self.history.items():
            if not events:
                continue
            rows.append(dict(model=name, round=events[-1]["round"], primary=ema(events, "primary"),
                             secondary=ema(events, "secondary"), best=max(r["primary"] for r in events),
                             status=self.state["status"].get(name, "running"),
                             **self.plan["profiles"][name]))
        rows.sort(key=lambda r: (r["model"] not in self.state["active"], -r["primary"],
                                 -r["secondary"], r["inference"]))
        return rows

    def prepare(self):
        state = self.state
        phase = state["phase"]
        for name in state["active"]:
            if name in state["jobs"]:
                continue
            cfg = deepcopy(self.plan["configs"][name])
            if name in state["retries"]:
                cfg["train"]["batch_size"] = state["retries"][name]
            history = self.history[name]
            start = _position(history[-1]) if history and phase != "fine" else 0
            length = stage_length(self.plan, cfg, phase)
            state["jobs"][name] = dict(start=start, end=start + length)
        self.save()
        self.emit(dict(event="round_start", round=phase, models=state["active"], extended=state["extended"]))

    def train(self, name):
        state = self.state
        phase = state["phase"]
        job = state["jobs"][name]
        events = self.history[name]
        fine = phase == "fine"
        directory = self.folder / name
        last = directory / ("fine_last.pth" if fine else "last.pth")
        previous = events[-1] if events and (not fine or events[-1]["round"] == phase) else None
        done = _position(previous) if previous else 0
        if done >= job["end"] or (previous and previous["stopped"]):
            return
        cfg = deepcopy(self.plan["configs"][name])
        cfg["data"]["root_dir"] = self.plan["data_root"]
        t = cfg["train"]
        t.update(epochs=job["end"], save_dir=str(directory), auto_round=phase, auto_model=name,
                 early_stop_patience=15 if fine else job["end"] + 1, finetune=False)
        if name in state["retries"]:
            t["batch_size"] = state["retries"][name]
        if "effective_batch_size" in self.plan:
            updates = iters_per_epoch(self.plan, cfg)
            t.update(effective_batch_size=self.plan["effective_batch_size"],
                     validation_steps=validation_interval(self.plan, phase),
                     cycle_start_step=job["start"], auto_end_step=job["end"],
                     epochs=math.ceil(job["end"] / updates))
        if fine:
            lr = t["lr"] * 0.3
            t.update(lr=lr, lr_schedule="plateau", min_delta=0.002, stop_lr=lr / 100)
            t.pop("cycle_start", None)
            cfg["loss"]["cldice_warmup_epochs"] = 0
        else:
            t.update(cycle_start=job["start"], lr_schedule="cosine")
        new_fine = fine and not last.exists()
        resume = directory / "best.pth" if new_fine else last
        if new_fine and not resume.exists():
            raise FileNotFoundError(resume)
        if done and not last.exists():
            raise FileNotFoundError(last)
        started = time.monotonic()

        def epoch(event):
            events.append(event)
            elapsed = time.monotonic() - started
            position = _position(event)
            event["remaining"] = (job["end"] - position) * elapsed / max(1, position - done)
            event["target"] = job["end"]
            event["start"] = job["start"]
            save_json(directory / "history.json", events)
            self.emit(dict(event, ranking=[r["model"] for r in self.board()],
                           ema_primary=ema(events, "primary"), ema_secondary=ema(events, "secondary")))
            self.check()

        state["status"][name] = "running"
        _run_training_impl(cfg, lambda _: None, use_cpu=self.plan["use_cpu"], splits=self.plan["splits"],
                           resume_from=str(resume) if resume.exists() else None, finetune=new_fine,
                           max_epochs_this_call=None if "auto_end_step" in t else job["end"] - done,
                           event_callback=epoch, check_cancel=self.check)

    def run_model(self, name):
        state = self.state
        while True:
            self.check()
            try:
                self.train(name)
                state["status"][name] = "done"
                self.emit(dict(event="model_done", model=name, round=state["phase"]))
                break
            except OSError:
                # A failed read or checkpoint write affects the whole run.
                raise
            except Exception as exc:
                self.check()
                original = self.plan["configs"][name]
                batch = state["retries"].get(name, original["train"]["batch_size"])
                minimum = minimum_batch(original)
                if is_oom(exc) and batch > minimum:
                    smaller = max(minimum, batch // 2)
                    state["retries"][name] = smaller
                    phase = state["phase"]
                    if "effective_batch_size" not in self.plan and isinstance(phase, int) and not state["extended"] and not any(
                            event["round"] == phase for event in self.history[name]):
                        cfg = deepcopy(original)
                        cfg["train"]["batch_size"] = smaller
                        job = state["jobs"][name]
                        job["end"] = job["start"] + stage_length(self.plan, cfg, phase)
                    self.emit(dict(event="retry", model=name, batch_size=smaller))
                else:
                    if state["phase"] == "fine":
                        raise RuntimeError(f"精训失败: {exc}") from exc
                    state["failed"][name] = str(exc)
                    state["status"][name] = "failed"
                    state["active"].remove(name)
                    self.emit(dict(event="eliminated", model=name, reason=str(exc)))
                    break
            self.save()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.save()

    def stage(self):
        self.prepare()
        state = self.state
        phase = state["phase"]
        for name in list(state["active"]):
            self.run_model(name)
        self.check()
        rows = [r for r in self.board() if r["model"] in state["active"]]
        if not rows:
            raise RuntimeError(f"所有候选模型均失败: {state['failed']}")
        limit = (3, 2, 1)[phase - 1]
        if not state["extended"] and should_extend(rows, limit, self.history):
            for job in state["jobs"].values():
                job["end"] += math.ceil((job["end"] - job["start"]) / 2)
            state["extended"] = True
            self.save()
            return
        names = [r["model"] for r in rows]
        image = comparison(self.folder, self.plan, names, phase, self.cancel)
        promoted = promote(rows, limit) if phase < 3 else names[:1]
        if phase == 3:
            runner_up = next((r["model"] for r in self.board() if r["model"] != names[0]
                              and r["model"] not in state["failed"]), None)
            if runner_up:
                export_best(self.folder, runner_up, "runner_up.pth")
            state.update(winner=names[0], runner_up=runner_up)
        for name in names:
            status = "promoted" if name in promoted else "eliminated"
            state["status"][name] = status
            self.emit(dict(event=status, model=name, round=phase))
        board = self.board()
        save_json(self.folder / "leaderboard.json", board)
        self.emit(dict(event="round_done", round=phase, image=image, board=board))
        state.update(active=promoted, phase=phase + 1 if phase < 3 else "fine", jobs={}, extended=False)
        self.save()

    def monitor(self):
        train = next(iter(self.plan["configs"].values()))["train"]
        return "mixed" if len(set(train["class_monitors"])) > 1 else train["monitor"]

    def run(self, *, replay=False):
        state = self.state
        profiles = {k: self.plan["profiles"][k] for k in self.plan["configs"]}
        self.emit(dict(event="preflight", profiles=profiles, device=self.plan["device"], estimate=self.plan.get("estimate", 0),
                       monitor=self.monitor()))
        if replay:
            for events in self.history.values():
                for event in events:
                    self.emit(event)
            board = self.folder / "leaderboard.json"
            images = sorted((self.folder / "compare").glob("round_*.png"))
            if board.exists() and images:
                self.emit(dict(event="round_done", board=read_json(board),
                               image=images[-1].relative_to(self.folder).as_posix()))
        try:
            while isinstance(state["phase"], int):
                self.stage()
            winner = state["winner"]
            if state["phase"] == "fine":
                self.prepare()
                self.run_model(winner)
                state["status"][winner] = "champion"
                export_best(self.folder, winner)
                state["phase"] = "evaluate"
                self.save()
            if state["phase"] == "evaluate":
                checkpoint = self.folder / "best" / "best_model.pth"
                test = evaluate(self.plan, checkpoint, "test", self.cancel) if self.plan["splits"]["test"] else {}
                board = self.board()
                save_json(self.folder / "leaderboard.json", board)
                report(self.folder, self.plan, board, winner, test)
                state.update(phase="finished", test=test)
                self.save()
            result = dict(event="finished", model=winner, test=state["test"], board=self.board())
            self.emit(result)
            return result
        except (Exception, KeyboardInterrupt):
            board = self.board()
            if board:
                save_json(self.folder / "leaderboard.json", board)
                export_best(self.folder, board[0]["model"])
            self.save()
            raise
