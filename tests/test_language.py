"""Language switching must preserve data and active controls."""
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QSettings
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from plant_phenotype.app.task_models import TaskState
from plant_phenotype.gui.dataset_panel import DatasetSamplePanel
from plant_phenotype.gui.i18n import SETTING, language, set_language
from plant_phenotype.gui.main_window import MainWindow
from plant_phenotype.app.plugins.datasets.dialogs import ImportDialog


class LanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        workspace = patch.dict(os.environ, PLANT_PHENOTYPE_WORKSPACE=tmp.name)
        workspace.start()
        self.addCleanup(workspace.stop)
        self.settings = QSettings(str(self.root / "test.ini"), QSettings.Format.IniFormat)
        for module in ("gui.main_window", "gui.i18n", "gui.workdir_tree", "app.plugins.training.tab",
                       "app.plugins.annotation.tab"):
            settings = patch(f"plant_phenotype.{module}.QSettings", return_value=self.settings)
            settings.start()
            self.addCleanup(settings.stop)
        self.addCleanup(set_language, language(), remember=False)
        self.addCleanup(self.app.setApplicationDisplayName, self.app.applicationDisplayName())

    def window(self):
        window = MainWindow()
        self.addCleanup(self.close_window, window)
        return window

    def close_window(self, window):
        window.close()
        window.deleteLater()
        self.app.sendPostedEvents(window, QEvent.Type.DeferredDelete)

    def test_split_has_one_temporary_result_and_no_success_dialog(self):
        w = self.window()
        w.show()
        page = w._tabs.widget(0)
        service = w.platform_app.datasets
        ds = service.store.create("split-test")
        image = QImage(8, 8, QImage.Format.Format_RGB32)
        image.fill(0)
        path = self.root / "leaf.png"
        self.assertTrue(image.save(str(path)))
        sample = ds.add_image(path)
        ds.save()
        service.set_current(ds.id)
        self.app.processEvents()
        with patch.object(QMessageBox, "information") as info, patch.object(QMessageBox, "critical") as error:
            page._start_task("datasets.split", {
                "dataset_id": ds.id, "mode": "assign", "split": "train", "sample_ids": [sample.id],
            }, "split")
            self.assertTrue(page._progress.isVisible())
            self.assertFalse(w.statusBar().isVisible())
            w._tabs.setCurrentIndex(1)
            self.assertIn("Split dataset", w.statusBar().currentMessage())
            w._tabs.setCurrentIndex(0)
            self.assertFalse(w.statusBar().isVisible())
            for _ in range(500):
                if page._task_id is None:
                    break
                QTest.qWait(10)
            self.assertIsNone(page._task_id)
            error.assert_not_called()
            info.assert_not_called()
        self.assertEqual(service.store.load(ds.id).sample(sample.id).split, "train")
        self.assertFalse(w.statusBar().currentMessage())
        self.assertTrue(page._status.isVisible())
        self.assertEqual(page._status.text(), "Split complete")
        w._language.setCurrentIndex(w._language.findData("zh"))
        self.assertEqual(page._status.text(), "划分完成")
        self.assertTrue(page._status_timer.isActive())
        page._status_timer.start(1)
        QTest.qWait(40)
        self.assertTrue(page._status.isHidden())

    def test_failed_task_keeps_error_details_without_an_extra_status(self):
        w = self.window()
        page = w._tabs.widget(0)
        page._task_id = "test"
        page._task_kind = "split"
        state = TaskState("test", "datasets.split", "数据划分", "failed", error="Write error")
        with patch.object(QMessageBox, "critical") as error:
            w.platform_app.tasks.task_state_changed.emit(state)
            error.assert_called_once_with(page, "Task failed", "Write error")
        self.assertTrue(page._status.isHidden())
        self.assertFalse(w.statusBar().currentMessage())

    def test_config_and_checkpoint_paths_use_forward_slashes(self):
        checkpoint = self.root / "模型 权重" / "seg_mobile_sam.pth"
        with patch("plant_phenotype.app.data_context.DataContext.get_last_checkpoint_path",
                   return_value=str(checkpoint)):
            w = self.window()
        seg = w.tab_segmentation()
        self.assertEqual(seg._ckpt_edit.text(), checkpoint.as_posix())
        for page in (seg, w.tab_training()):
            config = page._config_edit.text()
            self.assertTrue(Path(config).is_file())
            self.assertNotIn("\\", config)
        selected = self.root / "配置" / "custom.yaml"
        with patch("plant_phenotype.app.plugins.segmentation.tab.browse_file", return_value=str(selected)):
            seg._browse_config()
        self.assertEqual(seg._config_edit.text(), selected.as_posix())
        trained = self.root / "out" / "best_model.pth"
        w.platform_app.context.set_last_checkpoint_path(trained)
        seg._on_task_state_changed(TaskState("train", "training.local_train", "本地训练", "success"))
        self.assertEqual(seg._ckpt_edit.text(), trained.as_posix())

    def test_save_preview_mask_uses_original_pixels_and_protects_source(self):
        import numpy as np
        from PIL import Image
        from PyQt6.QtWidgets import QFileDialog

        w = self.window()
        page = w.tab_segmentation()
        source = self.root / "原图.png"
        output = self.root / "导出"
        output.mkdir()
        image = np.full((11, 18, 3), 127, dtype=np.uint8)
        Image.fromarray(image).save(source)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[2:9, 5] = 255
        page._output_edit.setText(str(output))
        page._preview_image_edit.setText(str(source))
        self.assertFalse(page._save_mask_btn.isEnabled())
        page._on_preview_ok(image, mask)
        page._preview_show_mask_check.setChecked(False)
        page._preview_alpha_slider.setValue(0)
        self.assertEqual(page._save_mask_btn.text(), "Save mask")
        self.assertTrue(page._save_mask_btn.isEnabled())
        dest = output / "原图_mask.png"
        with patch.object(QFileDialog, "exec", return_value=0):
            page._save_mask_btn.click()
        self.assertFalse(dest.exists())
        with patch.object(QFileDialog, "exec", return_value=1):
            page._save_mask_btn.click()
            with Image.open(dest) as saved:
                self.assertEqual(saved.mode, "L")
                np.testing.assert_array_equal(np.asarray(saved), mask)
            self.assertIn(dest.as_posix(), page._log.toPlainText())
            with patch.object(QFileDialog, "selectedFiles", return_value=[str(source)]), \
                 patch.object(QMessageBox, "warning") as warning:
                page._save_mask_btn.click()
                warning.assert_called_once()
        with Image.open(source) as original:
            np.testing.assert_array_equal(np.asarray(original), image)
        w._language.setCurrentIndex(w._language.findData("zh"))
        self.assertEqual(page._save_mask_btn.text(), "保存掩码")
        page._preview_image_edit.setText(str(self.root / "next.png"))
        self.assertFalse(page._save_mask_btn.isEnabled())
        self.assertIsNone(page._preview_mask)

    def test_segmentation_stop_during_inference_and_preview(self):
        from plant_phenotype.segmentation.predict import ModelHolder

        w = self.window()
        page = w.tab_segmentation()
        w._tabs.setCurrentWidget(page)
        self.assertEqual(page._stop_btn.text(), "Stop")
        self.assertFalse(page._stop_btn.isEnabled())
        images = self.root / "images"
        images.mkdir()
        image = QImage(16, 16, QImage.Format.Format_RGB32)
        image.fill(0)
        for name in ("a", "b", "c"):
            self.assertTrue(image.save(str(images / f"{name}.png")))
        ckpt = self.root / "model.pth"
        ckpt.touch()
        page._ckpt_edit.setText(str(ckpt))
        page._source_combo.setCurrentIndex(page._source_combo.findData("dir"))
        page._image_edit.setText(str(images))
        page._output_edit.setText(str(self.root / "out"))
        page._preview_image_edit.setText(str(images / "a.png"))
        page._no_cuda_check.setChecked(True)
        calls = []
        started = threading.Event()
        resume = threading.Event()

        def model(x):
            calls.append(1)
            if len(calls) > 1:
                started.set()
                resume.wait(10)
            return x[:, :1]

        with (
            patch.object(ModelHolder, "get", return_value=(model, {"train": {"patch_size": 16}})),
            patch.object(QMessageBox, "warning") as warning,
            patch.object(QMessageBox, "critical") as error,
            patch.object(page, "_start_store") as store,
        ):
            for btn in (page._start_btn, page._preview_btn):
                started.clear()
                resume.clear()
                btn.click()
                try:
                    self.assertTrue(started.wait(5))
                    self.assertTrue(page._stop_btn.isEnabled())
                    self.assertFalse(page._start_btn.isEnabled())
                    page._stop_btn.click()
                    self.assertFalse(page._stop_btn.isEnabled())
                finally:
                    resume.set()
                for _ in range(500):
                    if page._task_id is None:
                        break
                    QTest.qWait(10)
                self.assertIsNone(page._task_id)
                self.assertTrue(page._start_btn.isEnabled())
                self.assertTrue(page._preview_btn.isEnabled())
                self.assertTrue(page._log.toPlainText().endswith("Stopped"))
                self.assertNotIn("[错误]", page._log.toPlainText())
            self.assertEqual(len(calls), 3)
            self.assertEqual([p.name for p in (self.root / "out/masks").iterdir()], ["a_mask.png"])
            self.assertEqual(page._preview_placeholder.text(), "Stopped")
            w._language.setCurrentIndex(w._language.findData("zh"))
            self.assertEqual(page._stop_btn.text(), "停止")
            self.assertEqual(page._preview_placeholder.text(), "已停止")
            warning.assert_not_called()
            error.assert_not_called()
            store.assert_not_called()

    def test_stop_after_last_image_prevents_dataset_write(self):
        w = self.window()
        page = w.tab_segmentation()
        page._pending_store = {"target": "current"}
        with (patch.object(w.platform_app.tasks, "run_tool", return_value="batch"),
              patch.object(w.platform_app.tasks, "cancel") as cancel,
              patch.object(page, "_start_store") as store):
            page._start_task("batch", "segmentation.batch_predict", {})
            page._stop_btn.click()
            page._stop_btn.click()
            cancel.assert_called_once_with("batch")
            page._on_task_state_changed(TaskState("batch", "segmentation.batch_predict", "批量分割", "success"))
            self.assertIsNone(page._pending_store)
            self.assertIsNone(page._task_id)
            store.assert_not_called()

    def test_training_modes_and_legacy_fallback(self):
        self.settings.setValue("training/mode", "http")
        w = self.window()
        page = w.tab_training()
        modes = page._mode_combo
        self.assertEqual([modes.itemData(i) for i in range(modes.count())], ["local", "ssh"])
        self.assertEqual(modes.currentData(), "local")
        self.assertTrue(page._ssh_grp.isHidden())
        page._data_edit.setText(str(self.root))
        page._ssh_addr_edit.setText("example.org")
        with patch.object(page, "_run_task") as run:
            page._start_training()
            self.assertEqual(run.call_args.args[0], "training.local_train")
            modes.setCurrentIndex(modes.findData("ssh"))
            self.assertFalse(page._ssh_grp.isHidden())
            page._start_training()
            self.assertEqual(run.call_args.args[0], "training.ssh_train")
            self.assertEqual(self.settings.value("training/mode"), "ssh")

    def test_ssh_log_switches_language_during_training(self):
        from plant_phenotype.training.ssh_client import RemoteEnv

        w = self.window()
        page = w.tab_training()
        page._task_id = "train"
        env = RemoteEnv("3.12.11", "2.13.0+cu132", True, ["NVIDIA GeForce RTX 4090"])
        lines = [
            "已连接 root@example.org:2222", f"远端环境: {env.describe()}",
            "远端任务目录: /cloud/数据/jobs/abc", "上传训练代码（0.1 MB）…",
            "  训练代码已上传 30%", "正在打包数据目录…", "上传数据（119.6 MB）…",
            "  数据已上传 75%", "  继续训练权重已上传 50%", "third-party: 数据 {file}",
        ]
        state = TaskState("train", "training.ssh_train", "SSH 远程训练", "running", logs=lines.copy())
        page._on_task_state_changed(state)
        english = page._log.toPlainText()
        self.assertIn("Connected to root@example.org:2222", english)
        self.assertIn("Remote environment: Python 3.12.11, PyTorch 2.13.0+cu132, NVIDIA GeForce RTX 4090", english)
        self.assertIn("Remote job folder: /cloud/数据/jobs/abc", english)
        self.assertIn("Uploading training code (0.1 MB)…\n  Training code uploaded: 30%", english)
        self.assertIn("Packing the data folder…\nUploading data (119.6 MB)…\n  Data uploaded: 75%", english)
        self.assertIn("  Checkpoint uploaded: 50%\nthird-party: 数据 {file}", english)
        self.assertEqual(state.logs, lines)
        w._language.setCurrentIndex(w._language.findData("zh"))
        self.assertEqual(page._log.toPlainText(), "\n".join(lines))
        state.logs.extend(["训练样本 80 个，验证样本 20 个", "Epoch [1/1] val_dice=0.9123"])
        page._on_task_state_changed(state)
        w._language.setCurrentIndex(w._language.findData("en"))
        state.status = "success"
        page._on_task_state_changed(state)
        text = page._log.toPlainText()
        self.assertTrue(text.startswith(english + "\nTraining samples: 80, validation samples: 20"))
        self.assertEqual(text.count("Epoch [1/1] val_dice=0.9123"), 1)
        self.assertIn("Training complete · Final Dice: 0.9123", text)
        w._language.setCurrentIndex(w._language.findData("zh"))
        self.assertIn("训练完成 | 最终 Dice: 0.9123", page._log.toPlainText())

    def test_ssh_check_log_and_failure(self):
        w = self.window()
        page = w.tab_training()
        page._ssh_addr_edit.setText("example.org")
        page._append_log("old task")
        with patch.object(w.platform_app.tasks, "run_tool", return_value="check"):
            page._test_ssh()
        error = "ValueError: 端口无效: 99999\nraw details"
        state = TaskState("check", "training.ssh_check", "测试 SSH 训练环境", "failed",
                          logs=["远端环境: Python 3.12，PyTorch 未安装，无可用 GPU（将使用 CPU）"], error=error)
        with patch.object(QMessageBox, "critical") as box:
            page._on_task_state_changed(state)
            box.assert_called_once_with(page, "Connection failed", "ValueError: Invalid port: 99999\nraw details")
        self.assertIn("PyTorch not installed, No GPU available", page._log.toPlainText())
        self.assertNotIn("old task", page._log.toPlainText())
        w._language.setCurrentIndex(w._language.findData("zh"))
        self.assertEqual(page._log.toPlainText(), f"正在连接并检查远端训练环境…\n{state.logs[0]}\n错误: {error}")

    def test_training_dataset_splits_keep_the_path_and_counts(self):
        from plant_phenotype.datasets.training_source import describe_splits

        w = self.window()
        page = w.tab_training()
        path = "/data/训练集；样本"
        for groups in ({"": 8}, {"train": 5}, {"train": 5, "": 2, "val": 1, "test": 4}):
            splits = describe_splits({key: [("a", "b")] * n for key, n in groups.items()})
            page._append_log(f"从数据集索引读取已标注样本: {path}；{splits}")
        text = page._log.toPlainText()
        self.assertEqual(text.count(path), 3)
        self.assertIn("8 unassigned pairs, using a random validation split", text)
        self.assertIn("Training: 5, random validation split", text)
        self.assertIn("Training: 5 + 2 unassigned, validation: 1, test: 4 (excluded)", text)

    def test_default_and_persistence(self):
        self.settings.setValue("training/mode", "SSH 远程")
        w = self.window()
        self.assertEqual(w._language.currentData(), "en")
        self.assertEqual(w.windowTitle(), "FenoSuite")
        self.assertEqual(self.app.applicationDisplayName(), "FenoSuite")
        self.assertEqual(w._tabs.tabText(3), "Segmentation")
        self.assertEqual(w.tab_training()._mode_combo.currentData(), "ssh")
        w._tabs.setCurrentIndex(3)
        seg = w.tab_segmentation()
        seg._ckpt_edit.setText("数据集")
        seg._store_combo.setCurrentIndex(1)
        w.tab_annotation()._annotation_modified = True
        w._language.setCurrentIndex(w._language.findData("zh"))
        self.assertEqual(self.settings.value(SETTING), "zh")
        self.assertEqual(w.windowTitle(), "植物表型分析软件")
        self.assertEqual(self.app.applicationDisplayName(), "植物表型分析软件")
        self.assertEqual(w._tabs.currentIndex(), 3)
        self.assertEqual(w._tabs.tabText(3), "图像分割")
        self.assertEqual(seg._ckpt_edit.text(), "数据集")
        self.assertEqual(seg._store_combo.currentData(), "current")
        self.assertEqual(w.tab_training()._mode_combo.currentData(), "ssh")
        self.assertTrue(w.tab_annotation()._annotation_modified)
        w.close()
        reopened = self.window()
        self.assertEqual(reopened._language.currentData(), "zh")
        self.assertEqual(reopened.windowTitle(), "植物表型分析软件")
        reopened._language.setCurrentIndex(reopened._language.findData("en"))
        self.assertEqual(reopened.windowTitle(), "FenoSuite")
        self.assertEqual(self.settings.value(SETTING), "en")
        dialog = ImportDialog(reopened)
        buttons = dialog.findChild(QDialogButtonBox)
        self.assertEqual(buttons.button(QDialogButtonBox.StandardButton.Ok).text(), "Import")
        dialog.close()

    def test_placeholder_is_localized_after_refresh_but_user_data_is_preserved(self):
        w = self.window()
        panels = w.findChildren(DatasetSamplePanel)
        self.assertTrue(panels)
        for panel in panels:
            self.assertEqual(panel._combo.currentText(), "None")
        service = w.platform_app.datasets
        ds = service.store.create("未选择")
        path = self.root / "植物.png"
        image = QImage(8, 8, QImage.Format.Format_RGB32)
        image.fill(0)
        self.assertTrue(image.save(str(path)))
        ds.add_image(path, split="train")
        ds.save()
        service.set_current(ds.id)
        self.app.processEvents()
        page = w._tabs.widget(0)
        page._table.selectRow(0)
        for code, placeholder, status in (("zh", "未选择", "未标注"), ("en", "None", "Unlabeled")):
            w._language.setCurrentIndex(w._language.findData(code))
            self.app.processEvents()
            self.assertEqual(page._table.item(0, 3).text(), status)
            self.assertTrue(page._table.item(0, 0).isSelected())
            for panel in panels:
                for refresh in (None, panel.refresh, panel._refresh_combo_only):
                    if refresh:
                        refresh()
                    self.assertEqual(panel._combo.itemText(0), placeholder)
                    self.assertEqual(panel._combo.currentData(), ds.id)
                    self.assertEqual(panel._combo.currentText(), "未选择")
        service.set_current(None)
        self.app.processEvents()
        for panel in panels:
            self.assertEqual(panel._combo.currentText(), "None")
