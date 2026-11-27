# AgenticArxiv/rl/torch24_compat.py
"""torch 2.4(DTK das 构建)的门面兼容层。

transformers 5.14.1 按 torch>=2.5 的公共 API ``torch.distributed.tensor``
导入 ``DTensor`` / ``Replicate`` / ``Shard`` / ``distribute_tensor`` 及
``placement_types`` / ``_utils`` / ``experimental`` 子模块;torch 2.4.1
(das 构建)里这些名字只存在于内部模块 ``torch.distributed._tensor``,
直接 ``import transformers`` 会得到::

    ImportError: cannot import name 'DTensor' from 'torch.distributed.tensor'

本模块在 ``import transformers`` 之前把缺的名字从内部模块别名为公共门面
(等价于作者 DCU 环境覆盖层里的 torch.distributed.tensor 属性级 shim,
见 docs/edge-vlm-posttrain.md)。torch>=2.5 上是幂等空操作。

用法:import transformers / trl 之前调用一次;镜像里通过 site-packages 的
.pth 在解释器启动时自动调用(见 Dockerfile)。
"""
from __future__ import annotations

import importlib
import sys
import types

_NAMES = ("DTensor", "Replicate", "Shard", "distribute_tensor")
_SUBMODULES = ("placement_types", "_utils", "experimental")


def ensure_torch24_tensor_facade() -> bool:
    """补齐 torch.distributed.tensor 门面;返回是否打了补丁。"""
    try:
        import torch
    except Exception:
        return False
    try:
        from torch.distributed import tensor as facade
    except Exception:
        facade = None
    if facade is not None and hasattr(facade, "DTensor"):
        return False  # torch>=2.5 或完整门面,无需补
    try:
        internal = importlib.import_module("torch.distributed._tensor")
    except Exception:
        return False

    if facade is None:
        facade = types.ModuleType("torch.distributed.tensor")
        facade.__path__ = []  # 包语义,让子模块 import 走 sys.modules 缓存
        sys.modules["torch.distributed.tensor"] = facade
        torch.distributed.tensor = facade

    patched = False
    for name in _NAMES:
        if not hasattr(facade, name) and hasattr(internal, name):
            setattr(facade, name, getattr(internal, name))
            patched = True
    for sub in _SUBMODULES:
        if hasattr(facade, sub):
            continue
        try:
            mod = importlib.import_module("torch.distributed._tensor." + sub)
        except Exception:
            continue
        setattr(facade, sub, mod)
        sys.modules.setdefault("torch.distributed.tensor." + sub, mod)
        patched = True
    return patched
