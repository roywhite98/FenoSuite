# -*- coding: utf-8 -*-
"""模型训练 Tab：选择配置与数据来源（当前数据集或自定义目录），本地或 SSH 远程训练并显示日志。"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional

from plant_phenotype.gui.i18n import tr

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QButtonGroup,
    QStackedWidget,
    QSpinBox,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from plant_phenotype.gui.utils import browse_directory, browse_file, match_width, show_yaml_editor_dialog
from plant_phenotype.training.facade import get_facade
from plant_phenotype.training.ssh_client import DEFAULT_REMOTE_DIR, DEFAULT_REMOTE_PYTHON

from .log_messages import training_log_text
from .auto_panel import AutoPanel

# 默认配置路径（包内）
DEFAULT_CONFIG = get_facade().default_config_path()

MODE_LOCAL = "local"
MODE_SSH = "ssh"


class TrainingTab(QWidget):
    """模型训练页：本地或 SSH 远程训练，配置路径、数据来源、保存目录，启动训练并显示日志。"""

    def __init__(self, parent=None, platform_app=None):
        super().__init__(parent)
        self._platform_app = platform_app
        self._task_id: str | None = None
        self._task_is_check = False
        self._task_logs_shown = 0
        self._log_entries: list[str | Callable[[], str]] = []
        self.setProperty("mdDensity", "compact")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(8)

        self._detection = False
        self._manual_paths = {}
        self._detector_checkpoint = None
        self._modes = QButtonGroup(self)
        self._panels = QStackedWidget()
        switch = QHBoxLayout()
        for index, label in enumerate(("普通训练", "自动训练", "目标检测")):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setChecked(index == 0)
            self._modes.addButton(button, index)
            switch.addWidget(button)
        switch.addStretch()
        layout.addLayout(switch)
        settings = QSettings()
        mode_grp = QGroupBox("训练方式")
        mode_ly = QHBoxLayout(mode_grp)
        mode_ly.setContentsMargins(8, 8, 8, 8)
        mode_ly.setSpacing(8)
        self._mode_combo = QComboBox()
        modes = {"本地训练": MODE_LOCAL, "SSH 远程": MODE_SSH}
        for label, key in modes.items():
            self._mode_combo.addItem(label, key)
        saved = str(settings.value("training/mode", MODE_LOCAL))
        self._mode_combo.setCurrentIndex(max(0, self._mode_combo.findData(modes.get(saved, saved))))
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_ly.addWidget(self._mode_combo)
        self._use_cpu_check = QCheckBox("仅使用 CPU")
        self._use_cpu_check.setChecked(False)
        mode_ly.addWidget(self._use_cpu_check)
        mode_ly.addStretch(0)
        layout.addWidget(mode_grp)

        self._ssh_grp = QGroupBox("SSH 服务器")
        self._ssh_grp.setToolTip("训练代码和数据将上传至远端。")
        ssh_grid = QGridLayout(self._ssh_grp)
        ssh_grid.setContentsMargins(8, 8, 8, 8)
        ssh_grid.setVerticalSpacing(6)
        ssh_grid.setHorizontalSpacing(8)
        ssh_grid.addWidget(QLabel("连接:"), 0, 0)
        self._ssh_addr_edit = QLineEdit(str(settings.value("training/ssh_address", "")))
        self._ssh_addr_edit.setPlaceholderText("主机地址或 SSH 命令")
        self._ssh_addr_edit.setToolTip("默认用户 root，端口 22")
        ssh_grid.addWidget(self._ssh_addr_edit, 0, 1, 1, 2)
        ssh_grid.addWidget(QLabel("密码:"), 0, 3)
        self._ssh_pwd_edit = QLineEdit()
        self._ssh_pwd_edit.setEchoMode(QLineEdit.EchoMode.Password)
        ssh_grid.addWidget(self._ssh_pwd_edit, 0, 4, 1, 2)

        ssh_grid.addWidget(QLabel("私钥:"), 1, 0)
        self._ssh_key_edit = QLineEdit(str(settings.value("training/ssh_key", "")))
        ssh_grid.addWidget(self._ssh_key_edit, 1, 1)
        btn_key = QPushButton("浏览")
        btn_key.clicked.connect(self._browse_ssh_key)
        ssh_grid.addWidget(btn_key, 1, 2)
        ssh_grid.addWidget(QLabel("远端 Python:"), 1, 3)
        self._ssh_python_edit = QLineEdit(str(settings.value("training/ssh_python", DEFAULT_REMOTE_PYTHON)))
        self._ssh_python_edit.setToolTip("已安装 PyTorch 的 Python 路径")
        ssh_grid.addWidget(self._ssh_python_edit, 1, 4, 1, 2)

        ssh_grid.addWidget(QLabel("远端目录:"), 2, 0)
        self._ssh_dir_edit = QLineEdit(str(settings.value("training/ssh_remote_dir", DEFAULT_REMOTE_DIR)))
        self._ssh_dir_edit.setToolTip("远端任务存储目录")
        ssh_grid.addWidget(self._ssh_dir_edit, 2, 1, 1, 2)
        self._ssh_install_check = QCheckBox("自动安装缺少的依赖")
        self._ssh_install_check.setToolTip("不含 PyTorch")
        self._ssh_install_check.setChecked(settings.value("training/ssh_auto_install", True, type=bool))
        ssh_grid.addWidget(self._ssh_install_check, 2, 3, 1, 2)
        self._ssh_test_btn = QPushButton("测试连接")
        self._ssh_test_btn.clicked.connect(self._test_ssh)
        ssh_grid.addWidget(self._ssh_test_btn, 2, 5)
        ssh_grid.setColumnStretch(1, 3)
        ssh_grid.setColumnStretch(4, 2)
        layout.addWidget(self._ssh_grp)

        grp = QGroupBox("路径")
        grp.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        grid = QGridLayout(grp)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setVerticalSpacing(6)
        grid.setHorizontalSpacing(8)
        grid.addWidget(QLabel("配置文件:"), 0, 0)
        self._config_edit = QLineEdit()
        if DEFAULT_CONFIG.is_file():
            self._config_edit.setText(DEFAULT_CONFIG.as_posix())
        grid.addWidget(self._config_edit, 0, 1)
        btn_cfg = QPushButton("浏览")
        btn_cfg.clicked.connect(self._browse_config)
        grid.addWidget(btn_cfg, 0, 2)
        btn_preview_yaml = QPushButton("预览 YAML")
        btn_preview_yaml.clicked.connect(self._preview_yaml)
        grid.addWidget(btn_preview_yaml, 0, 3)

        grid.addWidget(QLabel("数据来源:"), 1, 0)
        self._data_edit = QLineEdit()
        if self._dataset_service() is not None:
            self._data_edit.setPlaceholderText("当前数据集")
        self._data_edit.textChanged.connect(self._data_edit.setToolTip)
        grid.addWidget(self._data_edit, 1, 1)
        btn_data = QPushButton("浏览")
        btn_data.clicked.connect(self._browse_data)
        grid.addWidget(btn_data, 1, 2)

        grid.addWidget(QLabel("保存目录:"), 2, 0)
        self._save_edit = QLineEdit()
        grid.addWidget(self._save_edit, 2, 1)
        btn_save = QPushButton("浏览")
        btn_save.clicked.connect(self._browse_save)
        grid.addWidget(btn_save, 2, 2)

        grid.addWidget(QLabel("继续训练权重:"), 3, 0)
        self._resume_edit = QLineEdit()
        grid.addWidget(self._resume_edit, 3, 1)
        btn_resume = QPushButton("浏览")
        btn_resume.clicked.connect(self._browse_resume)
        grid.addWidget(btn_resume, 3, 2)
        self._finetune_check = QCheckBox("仅加载权重微调")
        self._finetune_check.setToolTip("微调会重置轮次、优化器与最佳指标。取消勾选可断点续训。")
        grid.addWidget(self._finetune_check, 3, 3)

        layout.addWidget(grp)

        self._det_options = QWidget()
        det_options = QHBoxLayout(self._det_options)
        det_options.setContentsMargins(0, 0, 0, 0)
        det_options.addWidget(QLabel("Faster R-CNN · ResNet-50 FPN"))
        det_options.addWidget(QLabel("语义掩码转框"))
        self._box_mode = QComboBox()
        self._box_mode.addItem("按配置文件", None)
        self._box_mode.addItem("每类一个整体框", "whole")
        self._box_mode.addItem("每个连通区域一个框", "components")
        self._box_mode.setToolTip("实例掩码和 YOLO 标注直接使用各自的目标框。")
        det_options.addWidget(self._box_mode)
        det_options.addWidget(QLabel("训练轮数"))
        self._det_epochs = QSpinBox()
        self._det_epochs.setRange(0, 100000)
        self._det_epochs.setSpecialValueText("按配置文件")
        det_options.addWidget(self._det_epochs)
        det_options.addStretch()
        self._det_options.hide()
        layout.addWidget(self._det_options)
        self._manual_fields = [grid.itemAtPosition(row, col).widget()
                               for row in (0, 3) for col in range(4)]
        self._paths_group = grp
        normal = QWidget()
        normal_layout = QVBoxLayout(normal)
        normal_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout = QHBoxLayout()
        self._start_btn = QPushButton("开始训练")
        self._start_btn.setProperty("mdRole", "filled")
        self._start_btn.clicked.connect(self._start_training)
        btn_layout.addWidget(self._start_btn)
        self._stop_btn = QPushButton("停止")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_task)
        btn_layout.addWidget(self._stop_btn)
        self._predict_detector = QPushButton("在预测页使用")
        self._predict_detector.clicked.connect(self._open_detector)
        self._predict_detector.hide()
        btn_layout.addWidget(self._predict_detector)
        btn_layout.addStretch(1)
        normal_layout.addLayout(btn_layout)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("训练日志")
        normal_layout.addWidget(self._log)
        self._auto = AutoPanel(self)
        self._panels.addWidget(normal)
        self._panels.addWidget(self._auto)
        self._modes.idClicked.connect(self._select_task)
        self._panels.currentChanged.connect(self._change_panel)
        for edit in (self._data_edit, self._save_edit, self._ssh_addr_edit, self._ssh_python_edit, self._ssh_dir_edit):
            edit.textChanged.connect(self._auto.invalidate)
        self._mode_combo.currentIndexChanged.connect(self._auto.invalidate)
        layout.addWidget(self._panels, 1)
        match_width([btn_cfg, btn_preview_yaml, btn_data, btn_save, btn_resume, btn_key, self._stop_btn], self._start_btn)

        self._on_mode_changed()
        if platform_app is not None and platform_app.tasks is not None:
            platform_app.tasks.task_state_changed.connect(self._on_task_state_changed)

    def _select_task(self, index):
        detection = index == 2
        if detection != self._detection:
            edits = (self._config_edit, self._resume_edit, self._save_edit)
            self._manual_paths[self._detection] = ([edit.text() for edit in edits], self._finetune_check.isChecked())
            defaults = ([DEFAULT_CONFIG.with_name("fasterrcnn.yaml").as_posix(), "", ""], False)
            paths, finetune = self._manual_paths.get(detection, defaults)
            for edit, value in zip(edits, paths):
                edit.setText(value)
            self._finetune_check.setChecked(finetune)
            self._detection = detection
            self._clear_log()
        self._panels.setCurrentIndex(1 if index == 1 else 0)
        self._det_options.setVisible(detection)
        self._predict_detector.setVisible(detection and bool(self._detector_checkpoint))

    def _open_detector(self):
        window = self.window()
        page = window.tab_segmentation()
        if page is not None and page.use_detector(self._detector_checkpoint):
            window._tabs.setCurrentWidget(page)

    def _change_panel(self, index):
        for field in self._manual_fields:
            field.setVisible(index == 0)
        self._on_mode_changed()

    def _dataset_service(self):
        return getattr(self._platform_app, "datasets", None)

    def _use_dataset(self) -> bool:
        """数据来源留空时使用当前数据集，填写目录时使用自定义目录。"""
        return not self._data_edit.text().strip() and self._dataset_service() is not None

    def _resolve_dataset_root(self) -> Optional[str]:
        """校验当前数据集可用于语义分割训练。"""
        from plant_phenotype.datasets.store import DatasetError
        from plant_phenotype.datasets.training_source import semantic_training_data
        from plant_phenotype.datasets.schema import split_label

        try:
            ds = self._dataset_service().current()
        except Exception as e:
            QMessageBox.warning(self, tr("训练"), tr("数据集加载失败: {}", e))
            return None
        if ds is None:
            QMessageBox.warning(self, tr("训练"), tr("请选择数据集或数据目录。"))
            return None
        if self._detection:
            return str(ds.path)
        include_predicted = False
        cfg_path = self._config_edit.text().strip()
        if cfg_path and Path(cfg_path).is_file():
            try:
                import yaml
                cfg_data = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {}
                include_predicted = bool(cfg_data.get("data", {}).get("include_predicted", False))
            except Exception:
                include_predicted = False
        try:
            groups, _ = semantic_training_data(ds.path, include_predicted=include_predicted)
        except DatasetError as e:
            QMessageBox.warning(self, tr("训练"), tr("数据集「{}」不能用于当前训练:\n{}", ds.name, training_log_text(str(e))))
            return None
        if not (groups["train"] or groups[""]):
            QMessageBox.warning(self, tr("训练"), tr("数据集「{}」中没有可用于训练的已标注样本。", ds.name))
            return None
        n_pairs = sum(len(v) for v in groups.values())
        counts = [(split_label(k or None), len(v)) for k, v in groups.items() if v]
        name, path = ds.name, ds.path

        def dataset_header() -> str:
            splits = " · ".join(f"{tr(label)} {count}" for label, count in counts)
            return tr("使用数据集「{}」：{} 对已标注样本，{} ({})", name, n_pairs, splits, path)

        self._append_log(dataset_header)
        return str(ds.path)

    def _on_mode_changed(self) -> None:
        mode = self._mode_combo.currentData()
        self._ssh_grp.setVisible(mode == MODE_SSH)
        self._use_cpu_check.setVisible(mode == MODE_LOCAL and self._panels.currentIndex() == 0)

    def _browse_ssh_key(self) -> None:
        path = browse_file(self, tr("选择 SSH 私钥"), "last_dir/ssh_key", "All (*)", str(Path.home() / ".ssh"))
        if path:
            self._ssh_key_edit.setText(path)

    def _ssh_inputs(self) -> Optional[dict]:
        """SSH 表单输入；地址为空时提示并返回 None。保存除密码外的设置。"""
        address = self._ssh_addr_edit.text().strip()
        if not address:
            QMessageBox.warning(self, tr("训练"), tr("请填写主机地址或 SSH 命令。"))
            return None
        inputs = {
            "ssh_address": address,
            "password": self._ssh_pwd_edit.text(),
            "key_path": self._ssh_key_edit.text().strip(),
            "python": self._ssh_python_edit.text().strip() or DEFAULT_REMOTE_PYTHON,
            "remote_dir": self._ssh_dir_edit.text().strip() or DEFAULT_REMOTE_DIR,
            "auto_install": self._ssh_install_check.isChecked(),
        }
        settings = QSettings()
        settings.setValue("training/ssh_address", address)
        settings.setValue("training/ssh_key", inputs["key_path"])
        settings.setValue("training/ssh_python", inputs["python"])
        settings.setValue("training/ssh_remote_dir", inputs["remote_dir"])
        settings.setValue("training/ssh_auto_install", inputs["auto_install"])
        return inputs

    def _run_task(self, tool_id: str, inputs: dict, *, is_check: bool = False) -> None:
        if self._platform_app is None or self._platform_app.tasks is None:
            self._append_log(lambda: tr("平台任务调度器不可用"))
            return
        self._set_running(True)
        self._task_is_check = is_check
        self._task_logs_shown = 0
        self._task_id = self._platform_app.tasks.run_tool(tool_id, inputs)

    def _set_running(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._ssh_test_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        self._det_options.setEnabled(not running)
        self._predict_detector.setEnabled(not running)
        self._auto.busy = running
        self._auto.update_controls()
        self._mode_combo.setEnabled(not running)
        self._use_cpu_check.setEnabled(not running)
        self._paths_group.setEnabled(not running)
        self._ssh_grp.setEnabled(not running)
        for button in self._modes.buttons():
            button.setEnabled(not running)

    def _stop_task(self) -> None:
        if self._task_id is not None and self._platform_app is not None and self._platform_app.tasks is not None:
            if self._panels.currentIndex() == 1:
                self._auto.stop.setEnabled(False)
                self._auto.summary.setText(tr("正在停止…"))
            else:
                self._append_log(lambda: tr("正在停止…"))
            self._stop_btn.setEnabled(False)
            self._platform_app.tasks.cancel(self._task_id)

    def _test_ssh(self) -> None:
        if self._task_id is not None:
            return
        inputs = self._ssh_inputs()
        if inputs is None:
            return
        if self._panels.currentIndex() == 1:
            self._auto.pages.setCurrentWidget(self._auto.log)
            self._auto.log.appendPlainText(tr("正在连接并检查远端训练环境…"))
        else:
            self._clear_log()
            self._append_log(lambda: tr("正在连接并检查远端训练环境…"))
        self._run_task("training.ssh_check", inputs, is_check=True)

    def _browse_config(self) -> None:
        path = browse_file(
            self,
            tr("选择配置文件"),
            "last_dir/train_config",
            "YAML (*.yaml *.yml);;All (*)",
            str(DEFAULT_CONFIG.parent),
        )
        if path:
            self._config_edit.setText(Path(path).as_posix())

    def _preview_yaml(self) -> None:
        path = self._config_edit.text().strip() or str(DEFAULT_CONFIG)
        show_yaml_editor_dialog(self, path)

    def _browse_data(self) -> None:
        path = browse_directory(self, tr("选择数据来源目录"), "last_dir/train_data")
        if path:
            self._data_edit.setText(path)

    def _browse_save(self) -> None:
        path = browse_directory(self, tr("选择保存目录"), "last_dir/train_save")
        if path:
            self._save_edit.setText(path)

    def _browse_resume(self) -> None:
        path = browse_file(
            self,
            tr("选择继续训练权重"),
            "last_dir/train_resume",
            tr("PyTorch 权重 (*.pth);;All (*)"),
        )
        if path:
            self._resume_edit.setText(Path(path).as_posix())

    def _start_training(self) -> None:
        if self._task_id is not None:
            return
        config_path = self._config_edit.text().strip()
        if not config_path:
            QMessageBox.warning(self, tr("训练"), tr("请选择配置文件。"))
            return
        if not Path(config_path).is_file():
            QMessageBox.warning(self, tr("训练"), tr("配置文件不存在: {}", config_path))
            return
        self._clear_log()
        if self._use_dataset():
            data_root = self._resolve_dataset_root()
            if data_root is None:
                return
        else:
            data_root = self._data_edit.text().strip() or None
            if data_root and not Path(data_root).is_dir():
                QMessageBox.warning(self, tr("训练"), tr("数据来源目录不存在: {}", data_root))
                return
        save_dir = self._save_edit.text().strip() or None
        mode = self._mode_combo.currentData()
        QSettings().setValue("training/mode", mode)

        if save_dir and not Path(save_dir).is_dir():
            try:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
            except Exception as e:
                QMessageBox.warning(self, tr("训练"), tr("无法创建保存目录: {}", e))
                return

        resume_from = self._resume_edit.text().strip() or None
        if resume_from and not Path(resume_from).is_file():
            QMessageBox.warning(self, tr("训练"), tr("继续训练权重文件不存在: {}", resume_from))
            return

        finetune = self._finetune_check.isChecked()
        if self._detection:
            if not data_root:
                QMessageBox.warning(self, tr("训练"), tr("请选择数据集或数据目录。"))
                return
            inputs = self._ssh_inputs() if mode == MODE_SSH else {"use_cpu": self._use_cpu_check.isChecked()}
            if inputs is None:
                return
            inputs.update(mode=mode, config_path=config_path, data_root=data_root, save_dir=save_dir,
                          resume_from=resume_from, finetune=finetune, box_mode=self._box_mode.currentData(),
                          epochs=self._det_epochs.value() or None)
            self._run_task("training.detect", inputs)
            return
        if mode == MODE_SSH:
            if not data_root:
                QMessageBox.warning(self, tr("训练"), tr("请选择要上传的数据集或目录。"))
                return
            inputs = self._ssh_inputs()
            if inputs is None:
                return
            inputs.update(config_path=config_path, data_root=data_root, save_dir=save_dir,
                          resume_from=resume_from, finetune=finetune)
            self._run_task("training.ssh_train", inputs)
            return

        self._run_task(
            "training.local_train",
            {
                "config_path": config_path,
                "data_root": data_root,
                "save_dir": save_dir,
                "use_cpu": self._use_cpu_check.isChecked(),
                "resume_from": resume_from,
                "finetune": finetune,
            },
        )

    def _on_task_state_changed(self, state) -> None:
        if state.id != self._task_id:
            return
        auto = self._panels.currentIndex() == 1
        for line in state.logs[self._task_logs_shown:]:
            if auto:
                try:
                    self._auto.line(line)
                except (ValueError, KeyError, TypeError) as exc:
                    self._auto.log.appendPlainText(tr("无法读取训练事件 · {}", exc))
            else:
                self._append_log(line)
        self._task_logs_shown = len(state.logs)
        if state.status not in ("success", "failed", "cancelled"):
            return
        self._task_id = None
        self._set_running(False)
        if auto:
            self._auto.completed(state)
            if self._task_is_check:
                self._auto.log.appendPlainText(tr(state.message))
            return
        if state.status == "cancelled":
            self._append_log(lambda: tr("已停止"))
        elif state.status == "failed":
            self._on_finished_error(state.error or state.message)
        elif state.tool_id == "training.detect":
            path = state.result.metrics["checkpoint"]
            self._detector_checkpoint = path
            self._predict_detector.show()
            self._append_log(lambda: tr("检测训练完成 · {}", path))
        elif self._task_is_check:
            message = state.message
            self._append_log(lambda: tr(message))
        else:
            metrics = state.result.metrics if state.result is not None else {}
            self._on_finished_ok(metrics.get("save_dir"))

    def _clear_log(self) -> None:
        self._log_entries.clear()
        self._log.clear()

    @staticmethod
    def _render_entry(entry: str | Callable[[], str]) -> str:
        return entry() if callable(entry) else training_log_text(entry)

    def _append_log(self, entry: str | Callable[[], str]) -> None:
        self._log_entries.append(entry)
        self._log.appendPlainText(self._render_entry(entry))

    def retranslate_data(self) -> None:
        """Repaint existing messages without consuming any new task output."""
        if not self._log_entries:
            return
        scroll = self._log.verticalScrollBar()
        pos, at_end = scroll.value(), scroll.value() == scroll.maximum()
        self._log.setPlainText("\n".join(map(self._render_entry, self._log_entries)))
        scroll.setValue(scroll.maximum() if at_end else pos)

    def _on_finished_ok(self, save_path: Optional[str] = None) -> None:
        log_text = self._log.toPlainText()
        dice_str = "N/A"
        save_path = save_path or self._save_edit.text().strip() or "workspace/runs/training"
        for line in reversed(log_text.splitlines()):
            if "dice" in line.lower():
                m = re.search(r"dice[:\s=]+([0-9]+\.[0-9]+)", line, re.IGNORECASE)
                if m:
                    dice_str = m.group(1)
                break
        self._append_log(
            lambda: tr("\n=== 训练完成 | 最终 Dice: {} | 保存路径: {} ===", dice_str, save_path)
        )

    def _on_finished_error(self, msg: str) -> None:
        self._append_log(lambda: tr("错误: {}", training_log_text(msg)))
        QMessageBox.critical(self, tr("连接失败") if self._task_is_check else tr("训练失败"), training_log_text(msg))

    def detach_remote(self) -> None:
        self._auto.detach_request.set()

    def wait_workers(self) -> None:
        """关闭前等待后台线程结束。"""
        if self._task_id is not None and self._platform_app is not None and self._platform_app.tasks is not None:
            self._platform_app.tasks.wait_task(self._task_id)
