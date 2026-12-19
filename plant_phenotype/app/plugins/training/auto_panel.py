"""AutoTrain controls and events shared by local and detached SSH training."""
import json
from pathlib import Path
from threading import Event

from PyQt6.QtCore import QPointF, Qt, QUrl, QSettings
from PyQt6.QtGui import QColor, QDesktopServices, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QHeaderView, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from plant_phenotype.gui.i18n import tr, set_text
from plant_phenotype.gui.utils import browse_directory, show_yaml_editor_dialog
from plant_phenotype.training.auto import DEFAULT_FINE_EPOCHS, read_json
from plant_phenotype.training.auto.planner import estimate_seconds
from .log_messages import training_log_text

NAMES = dict(unet="U-Net", unetplusplus="U-Net++", segformer="SegFormer B2",
             mobile_sam="MobileSAM", deeplabv3plus="DeepLabV3+")
STATUS = dict(running="训练中", promoted="晋级", eliminated="淘汰", done="本轮完成",
              champion="冠军", failed="失败", ready="就绪")
COLORS = ["#00897b", "#427ae0", "#dc8726", "#ac5fc7", "#cd5362"]


class Curves(QWidget):
    def __init__(self):
        super().__init__()
        self.series = {}
        self.setMinimumHeight(110)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width() - 65, self.height() - 60
        n = max([2, *(len(s) for s in self.series.values())])
        for tick in range(5):
            y = 32 + int(h * tick / 4)
            p.setPen(self.palette().mid().color())
            p.drawLine(40, y, 40 + w, y)
            p.setPen(self.palette().text().color())
            p.drawText(3, y + 5, f"{1 - tick / 4:.2f}")
        p.drawText(40, h + 53, tr("验证次数") + f"  1 – {n}")
        for i, (name, points) in enumerate(self.series.items()):
            p.setPen(QPen(QColor(COLORS[i % len(COLORS)]), 2))
            p.drawText(40 + i * w // len(self.series), 18, NAMES[name])
            line = QPolygonF([QPointF(40 + j * w / (n - 1), 32 + (1 - v) * h)
                              for j, v in enumerate(points)])
            p.drawPolyline(line)
            if points:
                p.drawEllipse(line.last(), 2.5, 2.5)


class AutoPanel(QWidget):
    def __init__(self, tab):
        super().__init__()
        self.tab = tab
        self.folder = None
        self.data_root = ""
        self.detach_request = Event()
        self.ready = self.busy = False
        self.rows = {}
        self.detected = "dice"
        self.estimate_plan = None
        self.pixmap = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        layout.addLayout(controls)

        def button(row, text, action):
            b = QPushButton(text)
            b.clicked.connect(action)
            row.addWidget(b)
            return b

        self.inspect = button(controls, "预检", lambda: self.launch("preflight"))
        self.monitor = QComboBox()
        for text, key in [("自动选择指标", None), ("clDice", "cldice"), ("Dice", "dice")]:
            self.monitor.addItem(text, key)
        controls.addWidget(self.monitor)
        controls.addWidget(QLabel("精训上限"))
        self.limit = QSpinBox()
        self.limit.setRange(1, 100000)
        self.limit.setValue(DEFAULT_FINE_EPOCHS)
        controls.addWidget(self.limit)
        self.start = button(controls, "确认并训练", lambda: self.launch("train"))
        self.start.setProperty("mdRole", "filled")
        self.stop = button(controls, "停止", tab._stop_task)
        controls.addStretch()
        self.resume = button(controls, "继续上次自动训练", lambda: self.launch("resume"))
        self.attach = button(controls, "接管远端任务", lambda: self.launch("attach"))
        self.detach = button(controls, "断开跟踪", self.detach_request.set)
        self.detach.hide()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.hide()
        layout.addWidget(self.summary)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.pages = QTabWidget()
        layout.addWidget(self.pages, 1)
        self.table = QTableWidget(0, 7)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().hide()
        self.headers("dice")
        self.monitor.currentIndexChanged.connect(self.metric_changed)
        self.table.itemChanged.connect(self.refresh_estimate)
        self.limit.valueChanged.connect(self.refresh_estimate)
        self.pages.addTab(self.table, "候选模型与排名")
        self.chart = Curves()
        self.pages.addTab(self.chart, "主指标曲线")
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.pages.addTab(self.image, "分割对比")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1000)
        self.pages.addTab(self.log, "预检与日志")
        self.pages.currentChanged.connect(lambda _: self.scale_image())
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.location = button(footer, "打开任务目录", lambda: self.open_path(self.folder))
        self.report = button(footer, "查看报告", lambda: self.open_path(self.folder / "report.html"))
        footer.addStretch()
        self.use = button(footer, "在图像分割中使用", self.apply_model)
        self.update_controls()

    def metric_changed(self):
        if self.ready:
            self.headers(self.monitor.currentData() or self.detected)
            self.refresh_estimate()

    def refresh_estimate(self, *_):
        if not self.ready or self.busy or not self.estimate_plan:
            return
        plan = self.estimate_plan
        selected = {name: plan["configs"][name] for name, row in self.rows.items()
                    if self.table.item(row, 0).checkState() == Qt.CheckState.Checked}
        if not selected:
            self.summary.hide()
            return
        self.summary.show()
        seconds = estimate_seconds(dict(plan, configs=selected, fine_epochs=self.limit.value()))
        counts = plan["analysis"]["counts"]
        metric = self.monitor.currentData() or self.detected
        set_text(self.summary, "训练 {} · 验证 {} · 测试 {} · {} · 预计共 {} 分钟（含验证、保存和精训）",
                 counts["train"], counts["val"], counts["test"],
                 tr("加权主指标") if metric == "mixed" else ("clDice" if metric == "cldice" else "Dice"),
                 round(seconds / 60, 1))

    def headers(self, metric):
        labels = {"cldice": ("clDice", "Dice"), "dice": ("Dice", "IoU"),
                  "mixed": (tr("加权主指标"), tr("加权次指标"))}
        self.table.setHorizontalHeaderLabels([tr("模型"), *labels[metric], tr("状态"), tr("预计显存 MiB"), "ms/tile", "YAML"])

    def update_controls(self):
        for widget in (self.inspect, self.resume, self.attach):
            widget.setEnabled(not self.busy)
        self.attach.setVisible(self.tab._mode_combo.currentData() == "ssh" and not self.busy)
        self.resume.setVisible(not self.busy)
        self.stop.setEnabled(self.busy)
        if not self.busy:
            self.detach.hide()
        for widget in (self.start, self.monitor, self.limit):
            widget.setEnabled(self.ready and not self.busy)
        self.location.setEnabled(self.folder is not None)
        self.report.setEnabled(bool(self.folder and (self.folder / "report.html").is_file()))
        self.use.setEnabled(bool(self.folder and (self.folder / "best/best_model.pth").is_file()))
        for row in range(self.table.rowCount()):
            self.table.cellWidget(row, 6).setEnabled(self.ready and not self.busy)
            item = self.table.item(row, 0)
            flags = item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable
            if self.ready and not self.busy:
                flags |= Qt.ItemFlag.ItemIsUserCheckable
            item.setFlags(flags)

    def invalidate(self):
        if not self.busy:
            self.ready = False
            self.update_controls()

    def launch(self, action):
        mode = self.tab._mode_combo.currentData()
        inputs = self.tab._ssh_inputs() if mode == "ssh" else {}
        if inputs is None:
            return
        inputs["mode"] = mode
        QSettings().setValue("training/mode", mode)
        if action == "preflight":
            root = self.tab._data_edit.text().strip()
            if not root and self.tab._dataset_service():
                try:
                    ds = self.tab._dataset_service().current()
                except Exception as exc:
                    QMessageBox.warning(self, tr("训练"), tr("数据集加载失败: {}", exc))
                    return
                root = str(ds.path) if ds else ""
            if not root:
                QMessageBox.warning(self, tr("训练"), tr("请选择数据集或数据目录。"))
                return
            inputs.update(data_root=root, save_dir=self.tab._save_edit.text().strip())
            self.data_root = root
            self.folder = None
            self.ready = False
            self.monitor.setCurrentIndex(0)
            self.pages.setCurrentWidget(self.log)
            set_text(self.summary, "正在检查数据与训练环境…")
        else:
            if action == "train":
                names = [n for n, r in self.rows.items()
                         if self.table.item(r, 0).checkState() == Qt.CheckState.Checked]
                if not names:
                    QMessageBox.warning(self, tr("训练"), tr("请至少选择一个可用模型。"))
                    return
                inputs.update(models=names, monitor=self.monitor.currentData(), fine_epochs=self.limit.value())
            else:
                default = str(QSettings().value("training/last_auto", ""))
                path = browse_directory(self, tr("选择自动训练任务目录"), "last_dir/auto_train", default)
                if not path:
                    return
                self.folder = Path(path)
                inputs["resume"] = action == "resume"
            inputs["run_dir"] = str(self.folder)
            if mode == "ssh":
                self.detach_request.clear()
                inputs["_detach"] = self.detach_request
                self.detach.show()
            self.pages.setCurrentWidget(self.table)
            set_text(self.summary, "正在启动自动训练…")
        self.summary.show()
        # Keep the selection editable if the final VRAM check stops a local launch.
        self.ready = self.ready and action == "train" and mode == "local"
        self.log.clear()
        self.chart.series.clear()
        self.chart.update()
        self.pixmap = None
        self.image.clear()
        if not self.ready:
            self.rows.clear()
            self.table.setRowCount(0)
        self.progress.setRange(0, 0)
        self.tab._run_task("training.auto_" + ("train" if action == "resume" else action), inputs)

    def add_models(self, profiles):
        for name, data in profiles.items():
            if name in self.rows:
                continue
            row = self.table.rowCount()
            self.rows[name] = row
            self.table.insertRow(row)
            for col, value in enumerate([NAMES[name], "—", "—", tr("就绪"),
                                         f'{data["memory_mb"]:.0f}', f'{1000 * data["inference"]:.1f}']):
                self.table.setItem(row, col, QTableWidgetItem(value))
            self.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
            edit = QPushButton(tr("编辑"))
            edit.clicked.connect(lambda _, n=name: show_yaml_editor_dialog(self, self.folder / n / "config.yaml"))
            self.table.setCellWidget(row, 6, edit)
        self.update_controls()

    def score(self, name, primary, secondary, status):
        row = self.rows[name]
        for col, value in enumerate((f"{primary:.4f}", f"{secondary:.4f}", tr(STATUS[status])), 1):
            self.table.item(row, col).setText(value)

    def line(self, line):
        if not line.startswith("@@AUTO "):
            self.log.appendPlainText(training_log_text(line))
            return
        e = json.loads(line[7:])
        tag, name = e["event"], e.get("model")
        if tag == "run_dir":
            self.folder = Path(e["path"])
            self.location.setEnabled(True)
            QSettings().setValue("training/last_auto", str(self.folder))
            QSettings().setValue("last_dir/auto_train", str(self.folder))
        elif tag == "vram":
            self.log.appendPlainText(tr("本机空闲显存 {} / {} MiB · 最低要求 {} GiB",
                                        e["free"], e["total"], e["minimum"]))
        elif tag == "probing":
            set_text(self.summary, "正在测速 · {} · {}", e["device"]["name"], NAMES[name])
        elif tag == "preflight":
            self.ready = False
            self.rows.clear()
            self.table.setRowCount(0)
            self.add_models(e["profiles"])
            self.headers(e["monitor"])
            for model, reason in e.get("excluded", {}).items():
                self.log.appendPlainText(tr("已排除 {} · {}", NAMES[model], reason))
        elif tag == "round_start":
            if e.get("extended"):
                self.log.appendPlainText(tr("第 {} 轮延长 50%", e["round"]))
            set_text(self.summary, "当前阶段 · {}", tr("冠军精训") if e["round"] == "fine" else f'R{e["round"]}')
        elif tag == "epoch":
            if name in self.rows:
                self.score(name, e.get("ema_primary", e["primary"]), e.get("ema_secondary", e["secondary"]), "running")
                for index, model in enumerate(e.get("ranking", [])):
                    header = self.table.verticalHeader()
                    header.moveSection(header.visualIndex(self.rows[model]), index)
            self.chart.series.setdefault(name, []).append(e["primary"])
            self.chart.update()
            self.progress.setRange(0, e["target"] - e["start"])
            self.progress.setValue(e.get("step", e["epoch"]) - e["start"])
            stage = tr("冠军精训") if e["round"] == "fine" else f'R{e["round"]}'
            if "step" in e:
                set_text(self.summary, "{} · {} · 第 {} 步，共 {} 步 · 本阶段预计剩余 {} 分钟",
                         stage, NAMES[name], e["step"] - e["start"], e["target"] - e["start"],
                         round(e["remaining"] / 60, 1))
            else:
                set_text(self.summary, "{} · {} · 第 {} 轮 · 本阶段该模型预计剩余 {} 分钟",
                         stage, NAMES[name], e["epoch"], round(e["remaining"] / 60, 1))
        elif tag in ("promoted", "eliminated", "model_done"):
            if name in self.rows:
                self.table.item(self.rows[name], 3).setText(tr(STATUS["done" if tag == "model_done" else tag]))
            if e.get("reason"):
                self.log.appendPlainText(f'{name} · {e["reason"]}')
        elif tag in ("round_done", "finished"):
            for index, row in enumerate(e["board"]):
                model = row["model"]
                if model in self.rows:
                    self.score(model, row["primary"], row["secondary"], row["status"])
                    header = self.table.verticalHeader()
                    header.moveSection(header.visualIndex(self.rows[model]), index)
            if tag == "round_done":
                self.pixmap = QPixmap(str(self.folder / e["image"]))
                self.scale_image()
            else:
                set_text(self.summary, "冠军 · {}", NAMES[name])
                self.progress.setRange(0, 100)
                self.progress.setValue(100)
                if e["test"]:
                    self.log.appendPlainText(tr("测试集") + " · " + str(e["test"]))
        elif tag == "retry":
            self.log.appendPlainText(tr("{} 显存不足，重试 batch={}", NAMES[name], e["batch_size"]))

    def completed(self, state):
        if state.status != "success":
            self.progress.setRange(0, 100)
            set_text(self.summary, "已停止" if state.status == "cancelled" else "任务失败")
            if state.error:
                self.log.appendPlainText(training_log_text(state.error))
                self.pages.setCurrentWidget(self.log)
        elif state.result and state.result.metrics.get("detached"):
            self.progress.setRange(0, 100)
            set_text(self.summary, "已断开跟踪，远端继续训练。")
        elif state.tool_id == "training.auto_preflight":
            try:
                data = read_json(self.folder / "preflight.json")
                self.estimate_plan = read_json(self.folder / "plan.json")
            except (OSError, ValueError) as exc:
                self.log.appendPlainText(str(exc))
                self.pages.setCurrentWidget(self.log)
                self.progress.setRange(0, 100)
                set_text(self.summary, "预检失败")
                return
            self.ready = bool(self.rows)
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            if self.ready:
                self.pages.setCurrentWidget(self.table)
            metrics = {c["monitor"] for c in data["morphology"]}
            metric = "mixed" if len(metrics) > 1 else data["monitor"]
            self.detected = metric
            self.headers(metric)
            self.refresh_estimate()
            self.log.appendPlainText(tr("数据来源") + " · " + self.data_root)
            self.log.appendPlainText(tr("保存目录") + " · " + str(self.folder))
            self.log.appendPlainText(tr("前景 {}% · 空掩码 {}% · 碎片 {} · 训练尺寸 {} px",
                round(100 * data["foreground"], 2), round(100 * data["empty"], 2), data["fragments"], data["patch_size"]))
            if data.get("device"):
                self.log.appendPlainText(data["device"]["name"])
            if "effective_batch_size" in self.estimate_plan:
                self.log.appendPlainText(tr("有效批量 {} · 每次验证 {} 个滑窗",
                                            self.estimate_plan["effective_batch_size"], data["validation_windows"]))
            for name, details in data["profiles"].items():
                self.log.appendPlainText(f'{NAMES[name]} · batch {details["batch_size"]} · {details["seconds"]:.3f} s/iter')
                if "validation_mb" in details:
                    self.log.appendPlainText(tr("预计验证显存 {} MiB", round(details["validation_mb"])))
            for c in data["morphology"]:
                self.log.appendPlainText(tr("{} · 宽度 {} px · 长度比 {} · 分叉 {} · {}", c["name"],
                    round(c["width"], 2), round(c["length_ratio"], 2), round(c["branches"], 2), c["monitor"]))
            for message in data["warnings"]:
                if message.startswith("已排除 ") and message.endswith("份未经复核的预测标注。"):
                    message = tr("已排除 {} 份未经复核的预测标注。", data["predicted"])
                self.log.appendPlainText(tr(message))
            if data["warnings"] or data["excluded"]:
                self.pages.setCurrentWidget(self.log)
            if not self.ready:
                set_text(self.summary, "无可用模型")
        self.update_controls()

    def scale_image(self):
        if self.pixmap and not self.pixmap.isNull():
            self.image.setPixmap(self.pixmap.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.scale_image()

    def open_path(self, path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def apply_model(self):
        path = self.folder / "best/best_model.pth"
        self.tab._platform_app.context.set_last_checkpoint_path(path)
        window = self.window()
        page = window.tab_segmentation()
        if page is not None:
            if page._task_id is not None:
                QMessageBox.warning(self, tr("图像分割"), tr("请先等待当前预测完成。"))
                return
            page._select_prediction(0)
            page._ckpt_edit.setText(path.as_posix())
            window._tabs.setCurrentWidget(page)
