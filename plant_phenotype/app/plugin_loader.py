# -*- coding: utf-8 -*-
"""加载内置插件模块。"""
from __future__ import annotations

from .plugin_api import PlatformApp
from .plugins import annotation, datasets, root_phenotype, root_phenotype_beta, segmentation, training


def load_builtin_plugins(app: PlatformApp) -> None:
    """仅在界面加载时导入各插件的页面与工具。"""
    for module in (datasets, annotation, training, segmentation, root_phenotype, root_phenotype_beta):
        module.get_plugin().register(app)
