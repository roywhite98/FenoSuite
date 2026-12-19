import os
from typing import Callable, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from plant_phenotype.datasets import mask_io
from plant_phenotype.datasets.schema import LabelClass, default_color
from plant_phenotype.datasets.training_source import TrainingEntry
from plant_phenotype.image_io import normalize_extensions, load_image_uint8_rgb

__all__ = ["MaskEncoding", "RootSegDataset"]


class MaskEncoding:
    """Map sparse PNG IDs to compact output channels shared by both splits."""

    def __init__(self, classes: list[LabelClass], *, legacy_255: bool = False, rgb: bool = False):
        self.classes = sorted(classes, key=lambda c: c.id)
        ids = [c.id for c in self.classes]
        if not ids or len(set(ids)) != len(ids) or min(ids) < 1 or max(ids) > 65535:
            raise ValueError("前景类别编号须在 1 到 65535 之间且不能重复。")
        self.channels = len(ids) + 1 if len(ids) > 1 else 1
        # float32 preserves 16-bit indices and is supported by OpenCV transforms.
        self.lookup = np.full(max(max(ids), 255) + 1, -1, dtype=np.float32)
        self.lookup[0] = 0
        self.lookup[ids] = np.arange(1, len(ids) + 1)
        if legacy_255:
            self.lookup[255] = self.lookup[1]
        self.color_mapping = ({"#000000": 0, **{mask_io.color_key(c.color): c.id for c in self.classes}}
                              if rgb else None)

    @classmethod
    def from_masks(cls, paths: Iterable[str]):
        """自定义目录按全体训练和验证掩码建表，保留单张图里没出现的已声明类别。"""
        declared = {}
        ids, colors = set(), set()
        binary_255 = False
        for path in paths:
            labels = mask_io.read_mask_classes(path)
            if labels:
                for c in labels:
                    if c.id in declared and declared[c.id].name != c.name:
                        raise ValueError(f"类别 {c.id} 的名称不一致，请先统一标注: {path}")
                    declared[c.id] = c
                continue
            raw = mask_io.read_raw_mask(path, preserve_rgb=True)
            if raw.ndim == 3:
                # An RGB mask that happens to contain only white/black still
                # uses the same color table as the other RGB files.
                colors.update(mask_io.parse_color_key(key) for key in mask_io.unique_keys(raw))
                continue
            values = set(np.unique(raw).tolist()) - {0}
            if values == {255}:
                binary_255 = True
            else:
                ids.update(values)
        if any(r != g or g != b for r, g, b in colors):
            if ids or declared or binary_255:
                raise ValueError("彩色和编号掩码混用，请先导入数据集并统一类别映射。")
            classes = [LabelClass(i, str(i), color)
                       for i, color in enumerate(sorted(colors - {(0, 0, 0)}), 1)]
            return cls(classes, rgb=True)
        gray = {r for r, _, _ in colors} - {0}
        if gray == {255}:
            binary_255 = True
        else:
            ids.update(gray)
        ids.update(declared)
        # Standalone single-class PNGs from the editor encode class 1 as 255.
        # An explicitly declared class 255 always takes precedence.
        legacy_255 = binary_255 and 255 not in ids and (not ids or 1 in declared or ids == {1})
        if binary_255:
            ids.add(1 if legacy_255 else 255)
        return cls([declared.get(i, LabelClass(i, str(i), default_color(i))) for i in ids or {1}],
                   legacy_255=legacy_255)

    def read(self, path: str) -> np.ndarray:
        raw = mask_io.read_raw_mask(path, preserve_rgb=self.color_mapping is not None)
        if self.color_mapping is not None and raw.ndim == 3:
            raw, unknown = mask_io.apply_mapping(raw, self.color_mapping)
            if unknown:
                raise ValueError(f"掩码含未定义颜色 {list(unknown)}: {path}")
        if raw.ndim != 2 or raw.min() < 0 or raw.max() >= len(self.lookup):
            raise ValueError(f"掩码含未定义标签或格式错误: {path}")
        mask = self.lookup[raw]
        if mask.min() < 0:
            raise ValueError(f"掩码含未定义标签 {np.unique(raw[mask < 0]).tolist()}: {path}")
        return mask


def _is_naming_mode(images_dir: str, masks_dir: str) -> bool:
    """子目录均为空或 '.' 时使用命名区分 image/mask（同目录下 xxx.png 与 xxx_mask.png）。"""
    return (not images_dir or images_dir.strip() == ".") and (not masks_dir or masks_dir.strip() == ".")


class RootSegDataset(Dataset):
    """
    根系语义分割数据集

    支持两种方式（与数据标注逻辑一致）：
    1) 命名区分：root_dir 下同一目录，图像 xxx.png 对应 mask xxx_mask.png（mask_suffix 可配）。
    2) 子文件夹（可选）：root_dir/images_dir 与 root_dir/masks_dir，图像与 mask 按文件名 stem 对应。

    图像格式：通过 image_extensions 支持多种后缀（.png, .jpg, .jpeg, .tiff, .tif, .gif, .webp, .bmp 等），
    未指定时可用 image_ext 单扩展名或默认多格式。mask 仍为 stem + mask_suffix + mask_ext（如 .png）。

    3) 显式配对：传入 pairs=[(原图绝对路径, 掩码绝对路径), ...]（来自数据集 samples.json）。

    root_dir 由 UI 或命令行指定，不在 YAML 中必填。支持 return_weight_mask、预计算 has_foreground。
    """

    def __init__(
        self,
        root_dir: str,
        images_dir: str = "",
        masks_dir: str = "",
        image_ext: str = ".png",
        image_extensions: Optional[Union[Tuple[str, ...], List[str]]] = None,
        mask_ext: str = ".png",
        mask_suffix: str = "_mask",
        transform: Optional[Callable] = None,
        file_list: Optional[List[str]] = None,
        return_weight_mask: bool = False,
        foreground_weight: float = 3.0,
        pairs: Optional[List[Tuple[str, str]]] = None,
        encoding: Optional[MaskEncoding] = None,
        entries: Optional[List[TrainingEntry]] = None,
        strong_transform: Optional[Callable] = None,
        crop_size: Optional[Tuple[int, int]] = None,
        foreground_crop_prob: float = 0.0,
        pseudo_high_thresh: float = 0.9,
        pseudo_low_thresh: float = 0.1,
        pseudo_loss_weight: float = 0.5,
        boundary_ignore_width: int = 0,
    ) -> None:
        self.root_dir = os.path.abspath(root_dir)
        self._pair_masks: Optional[dict] = None
        self._sample_statuses: Optional[List[str]] = None
        self._sample_probs: Optional[List[Optional[str]]] = None
        self.mask_ext = mask_ext if mask_ext.startswith(".") else "." + mask_ext
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.strong_transform = strong_transform
        self.return_weight_mask = return_weight_mask
        self.foreground_weight = foreground_weight
        self.crop_size = (int(crop_size[0]), int(crop_size[1])) if crop_size is not None else None
        self.foreground_crop_prob = float(foreground_crop_prob)
        self.pseudo_high_thresh = float(pseudo_high_thresh)
        self.pseudo_low_thresh = float(pseudo_low_thresh)
        self.pseudo_loss_weight = float(pseudo_loss_weight)
        self.boundary_ignore_width = max(0, int(boundary_ignore_width))
        self._encoding = encoding
        self._naming_mode = _is_naming_mode(images_dir or "", masks_dir or "")
        # 支持多种图像格式：优先 image_extensions，否则用 image_ext 单扩展名
        if image_extensions is not None:
            self._image_extensions = normalize_extensions(image_extensions)
        else:
            self._image_extensions = normalize_extensions(image_ext)

        if self._naming_mode:
            self.images_dir = self.root_dir
            self.masks_dir = self.root_dir
        else:
            self.images_dir = os.path.join(self.root_dir, (images_dir or "images").strip())
            self.masks_dir = os.path.join(self.root_dir, (masks_dir or "masks").strip())

        if entries is not None:
            self.images_dir = self.masks_dir = self.root_dir
            self.image_files = [e.image for e in entries]
            self._pair_masks = {e.image: e.mask for e in entries}
            self._sample_statuses = [e.status for e in entries]
            self._sample_probs = [e.prob_mask for e in entries]
        elif pairs is not None:
            self.images_dir = self.masks_dir = self.root_dir
            self.image_files = [img for img, _ in pairs]
            self._pair_masks = {img: mask for img, mask in pairs}
        elif file_list is not None:
            self.image_files = list(file_list)
        else:
            if self._naming_mode:
                # 同目录：仅把“图像”当样本，排除已是 mask 的文件（stem 以 mask_suffix 结尾）
                all_files = os.listdir(self.images_dir)
                candidates = sorted(
                    [
                        f
                        for f in all_files
                        if any(f.lower().endswith(ext) for ext in self._image_extensions)
                        and not os.path.splitext(f)[0].endswith(self.mask_suffix)
                    ]
                )
            else:
                candidates = sorted(
                    [
                        f
                        for f in os.listdir(self.images_dir)
                        if any(f.lower().endswith(ext) for ext in self._image_extensions)
                    ]
                )
            # 仅保留存在对应 mask 的图像；若全部没有 mask 才报错，允许部分标注
            self.image_files = [
                f for f in candidates
                if os.path.isfile(self._mask_path_for(os.path.splitext(f)[0]))
            ]
            if not self.image_files:
                raise RuntimeError(
                    f"No image with a corresponding mask found in {self.images_dir}. "
                    f"Checked {len(candidates)} image(s). Ensure mask files exist in {self.masks_dir!r} "
                    f"with name: 图像 stem + {self.mask_suffix!r} + {self.mask_ext}（例如 image.png → image{self.mask_suffix}{self.mask_ext}）. "
                )

        self._has_foreground: Optional[List[bool]] = None

    def mask_paths(self) -> Iterable[str]:
        return (self._mask_path_for_image(name) for name in self.image_files)

    @property
    def encoding(self) -> MaskEncoding:
        if self._encoding is None:
            self._encoding = MaskEncoding.from_masks(self.mask_paths())
        return self._encoding

    def _mask_path_for_image(self, img_name: str) -> str:
        if self._pair_masks is not None:
            return self._pair_masks[img_name]
        return self._mask_path_for(os.path.splitext(img_name)[0])

    def _mask_path_for(self, base_name: str) -> str:
        if self._naming_mode:
            return os.path.join(self.masks_dir, base_name + self.mask_suffix + self.mask_ext)
        # 子文件夹模式：也支持 mask_suffix（如 images/xxx.png 对应 masks/xxx_mask.png）
        return os.path.join(self.masks_dir, base_name + self.mask_suffix + self.mask_ext)

    def precompute_foreground_flags(self) -> List[bool]:
        """预计算每张图像是否包含前景（根），用于过采样/欠采样。"""
        if self._has_foreground is not None:
            return self._has_foreground
        flags = []
        for path in self.mask_paths():
            flags.append(bool(self.encoding.read(path).any()))
        self._has_foreground = flags
        return flags

    @property
    def has_predicted_samples(self) -> bool:
        return bool(self._sample_statuses and any(s == "predicted" for s in self._sample_statuses))

    @property
    def needs_weight_mask(self) -> bool:
        return bool(self.return_weight_mask or self.has_predicted_samples or self.boundary_ignore_width > 0)

    def get_sample_weights(
        self,
        oversample_foreground: float = 1.0,
        undersample_background: float = 1.0,
        pseudo_max_ratio: Optional[float] = None,
    ) -> List[float]:
        """
        返回每张图像的采样权重，用于 WeightedRandomSampler。
        - oversample_foreground: 包含前景的样本权重（>1 则过采样）
        - undersample_background: 仅背景的样本权重（<1 则欠采样）
        - pseudo_max_ratio: 伪标签总采样权重相对人工标注总权重的上限比例（如 1.0 表示最多 1:1）
        """
        if oversample_foreground != 1.0 or undersample_background != 1.0:
            flags = self.precompute_foreground_flags()
            weights = [
                oversample_foreground if fg else undersample_background
                for fg in flags
            ]
        else:
            weights = [1.0] * len(self.image_files)
        if pseudo_max_ratio is not None and pseudo_max_ratio >= 0 and self._sample_statuses:
            real_sum = sum(w for w, s in zip(weights, self._sample_statuses) if s != "predicted")
            pseudo_sum = sum(w for w, s in zip(weights, self._sample_statuses) if s == "predicted")
            if real_sum > 0 and pseudo_sum > 0:
                target_pseudo = real_sum * float(pseudo_max_ratio)
                if pseudo_sum > target_pseudo:
                    scale = target_pseudo / pseudo_sum
                    weights = [
                        w * scale if s == "predicted" else w
                        for w, s in zip(weights, self._sample_statuses)
                    ]
        return weights

    def _foreground_guided_crop(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        prob: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if self.crop_size is None or self.foreground_crop_prob <= 0.0:
            return image, mask, prob
        ch, cw = self.crop_size
        h, w = mask.shape[:2]
        if h <= ch and w <= cw:
            return image, mask, prob
        if np.random.rand() >= self.foreground_crop_prob:
            return image, mask, prob
        ys, xs = np.nonzero(mask > 0)
        if ys.size == 0:
            return image, mask, prob
        pick = int(np.random.randint(0, ys.size))
        cy, cx = int(ys[pick]), int(xs[pick])
        jitter_y = int(np.random.randint(-ch // 3, ch // 3 + 1)) if ch > 2 else 0
        jitter_x = int(np.random.randint(-cw // 3, cw // 3 + 1)) if cw > 2 else 0
        y0 = max(0, min(h - ch, cy - ch // 2 + jitter_y)) if h > ch else 0
        x0 = max(0, min(w - cw, cx - cw // 2 + jitter_x)) if w > cw else 0
        y1 = min(h, y0 + ch)
        x1 = min(w, x0 + cw)
        image = image[y0:y1, x0:x1]
        mask = mask[y0:y1, x0:x1]
        if prob is not None:
            prob = prob[y0:y1, x0:x1]
        return image, mask, prob

    def _build_pixel_weights(
        self,
        mask_arr: np.ndarray,
        status: str,
        prob_arr: Optional[np.ndarray],
    ) -> np.ndarray:
        if self.return_weight_mask:
            w = np.where(mask_arr > 0, float(self.foreground_weight), 1.0).astype(np.float32)
        else:
            w = np.ones(mask_arr.shape, dtype=np.float32)
        if status != "predicted" and self.boundary_ignore_width > 0:
            k = 2 * self.boundary_ignore_width + 1
            kernel = np.ones((k, k), dtype=np.uint8)
            fg = (mask_arr > 0).astype(np.uint8)
            dil = cv2.dilate(fg, kernel, iterations=1)
            ero = cv2.erode(fg, kernel, iterations=1)
            band = dil != ero
            w[band] *= 0.25
        if status == "predicted":
            w *= float(self.pseudo_loss_weight)
            if prob_arr is not None:
                if self.encoding.channels == 1:
                    uncertain = (prob_arr > self.pseudo_low_thresh) & (prob_arr < self.pseudo_high_thresh)
                else:
                    uncertain = prob_arr < self.pseudo_high_thresh
                w[uncertain] = 0.0
        return w

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = self._mask_path_for_image(img_name)
        status = self._sample_statuses[idx] if self._sample_statuses is not None else "annotated"
        prob_path = self._sample_probs[idx] if self._sample_probs is not None else None

        image = load_image_uint8_rgb(img_path)
        mask = self.encoding.read(mask_path)
        prob_arr: Optional[np.ndarray] = None
        if prob_path and os.path.isfile(prob_path):
            with Image.open(prob_path) as pf:
                prob_raw = np.asarray(pf.convert("L"), dtype=np.float32) / 255.0
            if prob_raw.shape == mask.shape:
                prob_arr = prob_raw

        image, mask, prob_arr = self._foreground_guided_crop(image, mask, prob_arr)

        tf = self.strong_transform if (status == "predicted" and self.strong_transform is not None) else self.transform
        if tf is not None:
            if prob_arr is not None:
                augmented = tf(image=image, masks=[mask, prob_arr])
                image = augmented["image"]
                mask, prob_arr = augmented["masks"][0], augmented["masks"][1]
                if isinstance(prob_arr, torch.Tensor):
                    prob_arr = prob_arr.detach().cpu().numpy()
            else:
                augmented = tf(image=image, mask=mask)
                image = augmented["image"]
                mask = augmented["mask"]

        # Images are CHW. Binary masks are float 1HW, class targets are long HW.
        if isinstance(image, np.ndarray):
            image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1).float()
            mask_np = np.asarray(mask, dtype=np.float32)
            mask = torch.from_numpy(mask_np).unsqueeze(0).float()
        else:
            if image.dim() == 3 and image.shape[-1] == 3:
                image = image.permute(2, 0, 1).float()
            else:
                image = image.float()
            if isinstance(mask, torch.Tensor):
                mask_np = mask.detach().cpu().numpy()
                mask = mask.unsqueeze(0).float() if mask.dim() == 2 else mask.float()
            else:
                mask_np = np.asarray(mask, dtype=np.float32)
                mask = torch.from_numpy(mask_np).unsqueeze(0).float()

        if self.encoding.channels > 1:
            mask = mask.squeeze(0).long()
        if self.needs_weight_mask:
            if mask_np.ndim == 3:
                mask_np = mask_np[0]
            w_np = self._build_pixel_weights(mask_np, status, prob_arr)
            weight_mask = torch.from_numpy(w_np).float()
            if self.encoding.channels == 1:
                weight_mask = weight_mask.unsqueeze(0)
            return image, mask, weight_mask
        return image, mask
