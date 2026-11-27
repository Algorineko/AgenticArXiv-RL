# AgenticArxiv/utils/paths.py
"""路径显示与落盘脱敏的唯一入口。

工具运行时的 local_path 必须保持可解析（models/store_memory 的路径校验、
api/endpoints 的文件删除都依赖它），所以脱敏只发生在持久化层：
轨迹导出、报告落盘、数据集构建。

约定沿用 506e89a：仓内路径 → 仓库相对；仓外路径 → ~ 缩写。
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def display_path(path) -> str:
    """人类可读路径：仓内 → 仓库相对，仓外 home → ~ 缩写，其余原样。"""
    s = str(path)
    if not s:
        return s
    try:
        p = Path(s).expanduser()
        resolved = p.resolve() if p.exists() else Path(os.path.abspath(p))
        return resolved.relative_to(REPO_ROOT).as_posix()
    except (ValueError, OSError):
        pass
    home = str(Path.home())
    if s.startswith(home + os.sep):
        return "~" + s[len(home):]
    return s


def _replacements() -> list:
    home = str(Path.home())
    return [
        (str(REPO_ROOT) + os.sep, ""),      # 仓内绝对路径 → 仓库相对
        (str(REPO_ROOT), ""),               # 裸仓根提及
        (home + os.sep, "~/"),              # 仓外 home 路径 → ~ 缩写
        ("~~/", "~/"),                      # 双重缩写修复
    ]


def scrub_text(text: str) -> str:
    """把字符串里的机器绝对路径替换为仓库相对 / ~ 缩写形式。"""
    for old, new in _replacements():
        if old and old in text:
            text = text.replace(old, new)
    return text


def scrub_obj(obj):
    """递归清洗 dict / list / tuple 中的字符串；其余类型原样返回。"""
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {key: scrub_obj(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [scrub_obj(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(scrub_obj(item) for item in obj)
    return obj
