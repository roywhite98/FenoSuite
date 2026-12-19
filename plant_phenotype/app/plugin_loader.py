# -*- coding: utf-8 -*-
"""加载内置插件模块。"""
from __future__ import annotations

from .plugin_api import PlatformApp
from .plugins import (
    annotation, crown_roots, datasets, dicot_roots, roi, root_phenotype, root_phenotype_beta,
    segmentation, statistics, training,
)


def load_builtin_plugins(app: PlatformApp) -> None:
    """仅在界面加载时导入各插件的页面与工具。"""
    for module in (datasets, annotation, training, segmentation, roi, root_phenotype,
                   root_phenotype_beta, crown_roots, dicot_roots, statistics):
        module.get_plugin().register(app)
