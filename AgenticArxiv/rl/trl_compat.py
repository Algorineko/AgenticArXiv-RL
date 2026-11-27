"""trl 的旧版 torch 兼容层。

TRL 的 DPOTrainer / GRPOTrainer / PPOTrainer 在内部无条件地
``from torch.distributed.fsdp import FSDPModule``，而 ``FSDPModule`` 只
在 torch>=2.6 才存在。因此在使用 torch<2.6（例如本仓库本地 RTX 4050 +
torch 2.5.x）时，仅仅 ``from trl import ...`` 就会直接崩溃：:

    ImportError: cannot import name 'FSDPModule' from 'torch.distributed.fsdp'

单卡训练（大多数用户的场景）根本不需要真正的 FSDP 分布式打包，所以这里
在导入 trl 之前补一个最小可用的占位类，让 DPO / GRPO / PPO 的
``prepare_fsdp`` 能正常通过 while isinstance 判断、正常走非 FSDP 分支。

用法：在 ``from trl import ...`` 之前 ``import AgenticArxiv.rl.trl_compat``。
"""

from __future__ import annotations

import logging
import os
import tempfile

logger = logging.getLogger(__name__)

# 目标：早期是 torch.distributed.fsdp.FSDPModule
_ATTACH_TARGET: str = "torch.distributed.fsdp"


def ensure_vllm_block() -> bool:
    """AA_RL_BLOCK_VLLM=1 时把 vllm 换成空壳包，阻止 trl 的 vllm 探测/补丁路径。

    背景（docs/edge-vlm-posttrain.md）：TRL 0.29 只支持 vLLM 0.10.2–0.12.0，
    平台定制版 0.6.2 装在一起会让 ``import trl`` 失败——trl/_compat.py 的
    vllm 补丁只捕获 ImportError，而 vllm 0.6.2 在 import 时就调用
    ``torch.ones(1).cuda()``，无 GPU（或 HIP 初始化失败）时抛 RuntimeError
    直接炸掉 trl 导入。

    做法：往 sys.path[0] 放一个空的 ``vllm`` 包目录并让它抢在真实 site-packages
    之前被找到。trl 的版本检查读到真实 dist-info 的 0.6.2 → 判定低于 0.11.1 →
    ``import vllm.model_executor...`` 命中空壳 → ModuleNotFoundError（ImportError
    子类）→ 被 trl 自己的 try/except 捕获 → vllm 相关补丁全部安静跳过。
    必须在 ``from trl import ...`` 之前调用（所有训练入口已遵守此约定）。
    """
    if os.environ.get("AA_RL_BLOCK_VLLM") != "1":
        return False
    import sys
    import importlib.util

    if importlib.util.find_spec("vllm") is None or "vllm" in sys.modules:
        return False
    stub_root = tempfile.mkdtemp(prefix="aa-vllm-block-")
    os.makedirs(os.path.join(stub_root, "vllm"), exist_ok=True)
    with open(os.path.join(stub_root, "vllm", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("# AA_RL_BLOCK_VLLM=1: vllm 已按 docs/edge-vlm-posttrain.md 屏蔽\n")
    sys.path.insert(0, stub_root)
    logger.warning("AA_RL_BLOCK_VLLM=1：已屏蔽 vllm（空壳包置于 sys.path[0]）")
    return True


def ensure_fsdp_compat() -> bool:
    """在缺 FSDPModule 时注入占位类，返回是否真的注入了兜底。"""
    import importlib

    try:
        fsdp = importlib.import_module(_ATTACH_TARGET)
    except ImportError:
        # torch 太老连 fsdp 模块都没有，直接放弃兜底，让后续 import 报它自己的错
        return False

    if hasattr(fsdp, "FSDPModule"):
        return False  # torch>=2.6，什么都不用做

    class _FSDPModulePlaceholder:
        """仅用于让 trl 的 isinstance / 类型标注通过的最小占位。"""

        def __init__(self, *args, **kwargs):
            pass

    setattr(fsdp, "FSDPModule", _FSDPModulePlaceholder)
    logger.warning(
        "torch<2.6 未提供 FSDPModule，已注入单卡兼容占位。"
        "本仓库的单卡训练不需要真实 FSDP；若你需要多卡 FSDP，请升级到 torch>=2.6。"
    )
    return True


# 模块导入即生效：任何训练脚本 import 本模块后，再 import trl 就不会崩
from rl.torch24_compat import ensure_torch24_tensor_facade  # noqa: E402

ensure_torch24_tensor_facade()
ensure_fsdp_compat()
ensure_vllm_block()
