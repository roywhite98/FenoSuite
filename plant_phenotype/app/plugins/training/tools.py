# -*- coding: utf-8 -*-
from pathlib import Path

from plant_phenotype.app.data_context import DataContext
from plant_phenotype.app.task_models import CancelToken, ToolResult, ToolSpec
from plant_phenotype.datasets.training_source import semantic_training_data, is_dataset_dir
from plant_phenotype.training.facade import get_facade


def _validate_segmentation_config(config_path):
    import yaml
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if cfg.get("task") == "detection":
        raise ValueError("请在模型训练页选择目标检测。")


def _config_include_predicted(config_path: str) -> bool:
    try:
        import yaml
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        return bool(cfg.get("data", {}).get("include_predicted", False))
    except Exception:
        return False


class LocalTrainTool:
    spec = ToolSpec(
        id="training.local_train",
        name="本地训练",
        category="training",
        description="进程内执行模型训练",
        input_schema={
            "type": "object",
            "required": ["config_path"],
            "properties": {
                "config_path": {"type": "string"},
                "data_root": {"type": "string"},
                "save_dir": {"type": "string"},
                "use_cpu": {"type": "boolean", "default": False},
                "resume_from": {"type": "string"},
                "finetune": {"type": "boolean", "default": False},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
        result_viewer="log",
    )

    def validate(self, inputs: dict, context: DataContext) -> None:
        cfg = str(inputs.get("config_path", "")).strip()
        if not cfg:
            raise ValueError("缺少 config_path")
        if not Path(cfg).is_file():
            raise ValueError(f"配置文件不存在: {cfg}")
        _validate_segmentation_config(cfg)
        data_root = inputs.get("data_root")
        if data_root and not Path(str(data_root)).is_dir():
            raise ValueError(f"数据目录不存在: {data_root}")
        if data_root and is_dataset_dir(data_root):
            semantic_training_data(data_root, include_predicted=_config_include_predicted(cfg))
        resume = inputs.get("resume_from")
        if resume and not Path(str(resume)).is_file():
            raise ValueError(f"继续训练权重不存在: {resume}")

    def run(
        self,
        inputs: dict,
        context: DataContext,
        reporter,
        cancel: CancelToken,
    ) -> ToolResult:
        cancel.raise_if_cancelled()

        def line_cb(line: str) -> None:
            reporter.log(line)
            cancel.raise_if_cancelled()

        get_facade().run_local(
            config_path=str(inputs["config_path"]),
            data_root=str(inputs["data_root"]) if inputs.get("data_root") else None,
            save_dir=str(inputs["save_dir"]) if inputs.get("save_dir") else None,
            use_cpu=bool(inputs.get("use_cpu", False)),
            resume_from=str(inputs["resume_from"]) if inputs.get("resume_from") else None,
            finetune=bool(inputs.get("finetune", False)),
            line_callback=line_cb,
        )
        import yaml
        config = yaml.safe_load(Path(str(inputs["config_path"])).read_text(encoding="utf-8")) or {}
        save_dir = inputs.get("save_dir") or config.get("train", {}).get("save_dir", "./workspace/runs/training")
        checkpoint = Path(save_dir) / "best_model.pth"
        if checkpoint.is_file():
            context.set_last_checkpoint_path(checkpoint)
        return ToolResult(status="success", message="训练完成")


_SSH_PROPERTIES = {
    "ssh_address": {"type": "string", "description": "如 ssh -p 2222 root@host、root@host:2222 或仅 host（端口 22、用户 root）"},
    "password": {"type": "string"},
    "key_path": {"type": "string"},
    "python": {"type": "string", "default": "python"},
    "remote_dir": {"type": "string", "default": "~/fenosuite_train"},
    "auto_install": {"type": "boolean", "default": False},
}


def _ssh_target(inputs: dict):
    from plant_phenotype.training.ssh_client import DEFAULT_REMOTE_DIR, DEFAULT_REMOTE_PYTHON, SSHTarget, parse_ssh_address

    address = str(inputs.get("ssh_address", "")).strip()
    if not address:
        raise ValueError("缺少 SSH 连接地址")
    host, port, user, key = parse_ssh_address(address)
    key_path = str(inputs.get("key_path") or "").strip() or key
    if key_path and not Path(key_path).expanduser().is_file():
        raise ValueError(f"私钥文件不存在: {key_path}")
    return SSHTarget(
        host=host,
        port=port,
        username=user or "root",
        password=str(inputs.get("password") or "") or None,
        key_path=str(Path(key_path).expanduser()) if key_path else None,
        python=str(inputs.get("python") or "").strip() or DEFAULT_REMOTE_PYTHON,
        remote_dir=str(inputs.get("remote_dir") or "").strip() or DEFAULT_REMOTE_DIR,
    )


class SSHCheckTool:
    spec = ToolSpec(
        id="training.ssh_check",
        name="测试 SSH 训练环境",
        category="training",
        description="连接 SSH 服务器并检查远端 Python / PyTorch / GPU 与训练依赖",
        input_schema={"type": "object", "required": ["ssh_address"], "properties": dict(_SSH_PROPERTIES)},
        output_schema={"type": "object"},
        long_running=True,
        result_viewer="log",
    )

    def validate(self, inputs: dict, context: DataContext) -> None:
        _ssh_target(inputs)

    def run(self, inputs: dict, context: DataContext, reporter, cancel: CancelToken) -> ToolResult:
        env = get_facade().check_ssh(
            _ssh_target(inputs),
            auto_install=bool(inputs.get("auto_install", False)),
            line_callback=reporter.log,
        )
        return ToolResult(status="success", message="SSH 训练环境可用", metrics={"cuda": env.cuda, "gpus": env.gpus})


class SSHTrainTool:
    spec = ToolSpec(
        id="training.ssh_train",
        name="SSH 远程训练",
        category="training",
        description="经 SSH 上传最小训练代码与数据，在远端训练并下载产物",
        input_schema={
            "type": "object",
            "required": ["ssh_address", "config_path", "data_root"],
            "properties": {
                **_SSH_PROPERTIES,
                "config_path": {"type": "string"},
                "data_root": {"type": "string"},
                "save_dir": {"type": "string"},
                "resume_from": {"type": "string"},
                "finetune": {"type": "boolean", "default": False},
            },
        },
        output_schema={"type": "object"},
        long_running=True,
        result_viewer="log",
    )

    def validate(self, inputs: dict, context: DataContext) -> None:
        _ssh_target(inputs)
        cfg = str(inputs.get("config_path", "")).strip()
        if not cfg or not Path(cfg).is_file():
            raise ValueError(f"配置文件不存在: {cfg}")
        _validate_segmentation_config(cfg)
        data_root = str(inputs.get("data_root", "")).strip()
        if not data_root or not Path(data_root).is_dir():
            raise ValueError(f"数据目录不存在: {data_root}")
        if is_dataset_dir(data_root):
            semantic_training_data(data_root, include_predicted=_config_include_predicted(cfg))
        resume = inputs.get("resume_from")
        if resume and not Path(str(resume)).is_file():
            raise ValueError(f"继续训练权重不存在: {resume}")

    def run(self, inputs: dict, context: DataContext, reporter, cancel: CancelToken) -> ToolResult:
        cancel.raise_if_cancelled()

        import yaml
        config = yaml.safe_load(Path(str(inputs["config_path"])).read_text(encoding="utf-8")) or {}
        save_dir = inputs.get("save_dir") or config.get("train", {}).get("save_dir", "./workspace/runs/training")
        result = get_facade().run_ssh(
            _ssh_target(inputs),
            config_path=str(inputs["config_path"]),
            data_root=str(inputs["data_root"]),
            save_dir=str(save_dir),
            resume_from=str(inputs["resume_from"]) if inputs.get("resume_from") else None,
            finetune=bool(inputs.get("finetune", False)),
            auto_install=bool(inputs.get("auto_install", False)),
            # The SSH client owns cancellation, including the final stop confirmation.
            line_callback=reporter.log,
            should_cancel=cancel.is_cancelled,
        )
        checkpoint = Path(result["save_dir"]) / "best_model.pth"
        if checkpoint.is_file():
            context.set_last_checkpoint_path(checkpoint)
        return ToolResult(
            status="success",
            message=f"SSH 远程训练完成，产物已下载到 {result['save_dir']}",
            metrics=result,
        )


def _auto_spec(action, name, required):
    return ToolSpec(
        id="training.auto_" + action, name=name, category="training", description=name,
        input_schema={"type": "object", "required": required, "properties": {
            **_SSH_PROPERTIES, "mode": {"enum": ["local", "ssh"]}, "data_root": {"type": "string"},
            "run_dir": {"type": "string"}, "save_dir": {"type": "string"},
            "models": {"type": "array", "items": {"type": "string"}},
            "monitor": {"enum": ["dice", "cldice"]}, "resume": {"type": "boolean"},
            "fine_epochs": {"type": "integer", "minimum": 1},
        }}, output_schema={"type": "object"}, long_running=True, result_viewer="log",
    )


class AutoPreflightTool:
    spec = _auto_spec("preflight", "自动训练预检", ["data_root"])

    def validate(self, inputs, context):
        if not inputs.get("data_root") or not Path(inputs["data_root"]).is_dir():
            raise ValueError("请选择数据集或数据目录。")
        if inputs.get("mode") == "ssh":
            _ssh_target(inputs)

    def run(self, inputs, context, reporter, cancel):
        from datetime import datetime
        from plant_phenotype.datasets.paths import workspace_root
        from plant_phenotype.training.auto.run import preflight, run, event_line

        parent = Path(inputs.get("save_dir") or workspace_root() / "runs")
        folder = (parent / datetime.now().strftime("auto_%Y%m%d_%H%M%S_%f")).resolve()
        if inputs.get("mode") == "ssh":
            from plant_phenotype.training.auto.remote import profile_remote
            folder.mkdir(parents=True)
            reporter.log(event_line(dict(event="run_dir", path=str(folder))))
            plan = preflight(inputs["data_root"], folder, cancel=cancel.is_cancelled)
            plan = profile_remote(_ssh_target(inputs), plan, folder, reporter.log, cancel.raise_if_cancelled,
                                  bool(inputs.get("auto_install")))
        else:
            initial = dict(data_root=inputs["data_root"], use_cpu=inputs.get("use_cpu", False))
            plan = run(folder / "plan.json", plan=initial, profile_only=True,
                       event_callback=lambda e: reporter.log(event_line(e)), cancel=cancel.is_cancelled)
        return ToolResult(status="success", message="预检完成", metrics={"run_dir": str(folder),
                          "models": list(plan["configs"]), "monitor": plan["analysis"]["monitor"]})


class AutoTrainTool:
    spec = _auto_spec("train", "自动训练", ["run_dir"])
    attach = False

    def validate(self, inputs, context):
        folder = Path(inputs["run_dir"])
        if not (folder / "plan.json").is_file():
            raise ValueError("请先完成预检。")
        remote = self.attach or inputs.get("mode") == "ssh"
        if remote != (folder / "remote.json").is_file():
            raise ValueError("训练方式与预检不一致。")
        if remote:
            _ssh_target(inputs)

    def run(self, inputs, context, reporter, cancel):
        from plant_phenotype.training.auto.planner import confirm
        from plant_phenotype.training.auto.run import event_line, run

        folder = Path(inputs["run_dir"]).resolve()
        resume = bool(inputs.get("resume"))
        remote = self.attach or inputs.get("mode") == "ssh"
        plan = None
        if not resume and not self.attach:
            if (folder / "state.json").exists():
                raise ValueError("已有进度，请继续上次自动训练。")
            plan = confirm(folder, inputs.get("models"), inputs.get("monitor"), inputs.get("fine_epochs"),
                           save=remote)
        from plant_phenotype.training.ssh_client import DetachedJob
        checkpoint = folder / "best/best_model.pth"
        try:
            if remote:
                from plant_phenotype.training.auto.remote import run_remote
                run_remote(_ssh_target(inputs), folder, reporter.log, cancel.raise_if_cancelled,
                           resume=resume, attach=self.attach, detach=inputs.get("_detach"))
            else:
                run(folder / "plan.json", plan=plan, resume=resume,
                    event_callback=lambda e: reporter.log(event_line(e)), cancel=cancel.is_cancelled)
        except DetachedJob:
            return ToolResult(status="success", message="已断开跟踪，远端继续训练。", metrics={"detached": True})
        finally:
            if checkpoint.is_file():
                context.set_last_checkpoint_path(checkpoint)
        return ToolResult(status="success", message="自动训练完成", metrics={"run_dir": str(folder),
                          "checkpoint": str(checkpoint), "report": str(folder / "report.html")})


class AutoAttachTool(AutoTrainTool):
    spec = _auto_spec("attach", "接管远端任务", ["run_dir", "ssh_address"])
    attach = True


class DetectionTrainTool:
    spec = ToolSpec(
        id="training.detect", name="训练目标检测模型", category="training",
        description="训练 Faster R-CNN，支持当前数据集、配对掩码和 YOLO 框标注",
        input_schema={"type": "object", "required": ["data_root", "config_path"], "properties": {
            **_SSH_PROPERTIES, "mode": {"enum": ["local", "ssh"]}, "data_root": {"type": "string"},
            "config_path": {"type": "string"}, "save_dir": {"type": "string"},
            "resume_from": {"type": "string"}, "finetune": {"type": "boolean"},
            "use_cpu": {"type": "boolean"}, "box_mode": {"enum": ["whole", "components"]},
            "epochs": {"type": "integer", "minimum": 1},
        }}, output_schema={"type": "object"}, long_running=True, result_viewer="log",
    )

    def validate(self, inputs, context):
        if not inputs.get("data_root") or not Path(inputs["data_root"]).is_dir():
            raise ValueError("请选择数据集或数据目录。")
        if not Path(inputs["config_path"]).is_file():
            raise ValueError("请选择配置文件。")
        if inputs.get("resume_from") and not Path(inputs["resume_from"]).is_file():
            raise ValueError("请选择有效的检测权重。")
        if inputs.get("mode") == "ssh":
            _ssh_target(inputs)

    def run(self, inputs, context, reporter, cancel):
        import tempfile
        import yaml
        from plant_phenotype.app.data_context import KEY_LAST_DETECTOR_PATH
        from plant_phenotype.detection import BEST

        cancel.raise_if_cancelled()
        cfg = yaml.safe_load(Path(inputs["config_path"]).read_text(encoding="utf-8"))
        if cfg.get("task") != "detection":
            raise ValueError("请选择 fasterrcnn.yaml 检测配置。")
        if inputs.get("box_mode"):
            cfg["data"]["box_mode"] = inputs["box_mode"]
        if inputs.get("epochs") is not None:
            cfg["train"]["epochs"] = int(inputs["epochs"])
        folder = Path(inputs.get("save_dir") or cfg["train"]["save_dir"]).resolve()
        resume, finetune = inputs.get("resume_from"), bool(inputs.get("finetune"))
        if inputs.get("mode") == "ssh":
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "detection.yaml"
                path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
                remote = get_facade().run_ssh(
                    _ssh_target(inputs), config_path=str(path), data_root=inputs["data_root"], save_dir=str(folder),
                    resume_from=resume, finetune=finetune, auto_install=inputs.get("auto_install", False),
                    line_callback=reporter.log, should_cancel=cancel.is_cancelled,
                )
                if BEST not in remote["files"]:
                    raise RuntimeError("远端没有生成检测权重。")
        else:
            from plant_phenotype.detection.train import train_detector
            cfg["data"]["root_dir"] = inputs["data_root"]
            cfg["train"]["save_dir"] = str(folder)
            train_detector(cfg, reporter.log, use_cpu=inputs.get("use_cpu", False), resume_from=resume,
                           finetune=finetune, check=cancel.raise_if_cancelled)
        cancel.raise_if_cancelled()
        checkpoint = folder / BEST
        if not checkpoint.is_file():
            raise RuntimeError("没有生成检测权重。")
        context.set(KEY_LAST_DETECTOR_PATH, str(checkpoint))
        return ToolResult(status="success", message="检测训练完成",
                          metrics={"checkpoint": str(checkpoint), "save_dir": str(folder)})
