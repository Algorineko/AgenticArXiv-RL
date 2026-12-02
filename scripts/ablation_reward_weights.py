#!/usr/bin/env python3
"""多粒度奖励权重消融实验脚本

从同一个起点模型（默认 outputs/sft/final）出发，系统性验证五分量奖励权重
配置对 GRPO 训练效果的影响。实验设计遵循单变量控制原则，每次仅改变一个维度。

实验组设计：
1. Baseline：当前默认权重 (format=1, tool=3, argument=2, process=1, outcome=3)
2. Uniform：均匀权重 (1, 1, 1, 1, 1) - 验证差异化权重的必要性
3. OutcomeOnly：仅保留最终目标 (0, 0, 0, 0, 3) - 对比稀疏奖励
4. NoOutcome：移除最终目标 (1, 3, 2, 1, 0) - 验证 outcome 的重要性
5. StrongFormat：增强格式正确性 (3, 3, 2, 1, 3) - 强化结构化行为
6. ToolFocus：工具序列为主 (1, 5, 1, 1, 3) - 强化工具选择准确性
7. ArgumentFocus：参数匹配为主 (1, 3, 4, 1, 3) - 强化参数传递准确性
8. ProcessRich：密集过程反馈 (1, 3, 2, 3, 3) - 强化中间步骤质量
9. NoCurriculum：无课程学习 (1, 3, 2, 1, 3, curriculum_steps=0)

用法：
    python scripts/ablation_reward_weights.py --base_model outputs/sft/final
    python scripts/ablation_reward_weights.py --quick_test  # 快速测试（10 steps）
    python scripts/ablation_reward_weights.py --dry_run    # 仅生成配置并打印命令，不训练
    python scripts/ablation_reward_weights.py --seed 43 --output_dir artifacts/ablation_reward_weights/s43
    python scripts/ablation_reward_weights.py --summarize_only  # 只汇总已有评测结果

评测口径与 docs/rl_paradigm_comparison.md 一致：regex agent、transformers 后端、
离线快照、每任务 3 次（strict pass^3），评测种子 45；四个切分各写一份
<output_dir>/<实验名>/eval/<切分名>/summary.json。
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "AgenticArxiv"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


@dataclass
class RewardWeightConfig:
    """奖励权重配置"""
    name: str
    description: str
    format: float
    tool: float
    argument: float
    process: float
    outcome: float
    curriculum_steps: int = 30

    def to_config_dict(self) -> Dict:
        """生成完整的配置字典，包含 weights 子字段"""
        return {
            **asdict(self),
            "weights": {
                "format": self.format,
                "tool": self.tool,
                "argument": self.argument,
                "process": self.process,
                "outcome": self.outcome,
            }
        }


# 定义消融实验组
ABLATION_CONFIGS = [
    RewardWeightConfig(
        name="baseline",
        description="当前默认配置（基线）",
        format=1.0, tool=3.0, argument=2.0, process=1.0, outcome=3.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="uniform",
        description="均匀权重 - 验证差异化权重的必要性",
        format=1.0, tool=1.0, argument=1.0, process=1.0, outcome=1.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="outcome_only",
        description="仅保留最终目标 - 对比稀疏奖励",
        format=0.0, tool=0.0, argument=0.0, process=0.0, outcome=3.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="no_outcome",
        description="移除最终目标 - 验证 outcome 的重要性",
        format=1.0, tool=3.0, argument=2.0, process=1.0, outcome=0.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="strong_format",
        description="增强格式正确性 - 强化结构化行为",
        format=3.0, tool=3.0, argument=2.0, process=1.0, outcome=3.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="tool_focus",
        description="工具序列为主 - 强化工具选择准确性",
        format=1.0, tool=5.0, argument=1.0, process=1.0, outcome=3.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="argument_focus",
        description="参数匹配为主 - 强化参数传递准确性",
        format=1.0, tool=3.0, argument=4.0, process=1.0, outcome=3.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="process_rich",
        description="密集过程反馈 - 强化中间步骤质量",
        format=1.0, tool=3.0, argument=2.0, process=3.0, outcome=3.0,
        curriculum_steps=30
    ),
    RewardWeightConfig(
        name="no_curriculum",
        description="无课程学习 - 验证课程学习的必要性",
        format=1.0, tool=3.0, argument=2.0, process=1.0, outcome=3.0,
        curriculum_steps=0
    ),
]


# 训练切分：与已发布 GRPO 及 docs/rl_paradigm_comparison.md 相同的冻结信号任务
DEFAULT_TRAIN_SPLIT = "data/splits/v6_grpo_train.json:rl_train"
# 评测切分：与 docs/rl_paradigm_comparison.md 的四切分表相同
DEFAULT_EVAL_SPLITS = (
    "data/splits/v6_grpo_train.json:rl_train",
    "data/splits/v3_81.json:dev",
    "data/splits/v3_81.json:iid_test",
    "data/splits/v3_81.json:ood_test",
)
DEFAULT_EVAL_REPEAT = 3
DEFAULT_EVAL_SEED = 45
EVAL_AGENT = "regex"
PASS_K = 3


def split_label(spec: str) -> str:
    """`FILE:NAME` 或 `NAME` → 输出目录名 NAME。"""
    return spec.rpartition(":")[2]


def _abs_if_exists(value: Optional[str]) -> Optional[str]:
    """把当前目录下存在的相对路径转成绝对路径。

    子进程在仓库根目录运行；不转换的话，从别的目录启动时相对路径会指错地方。
    不存在的值（如 Hub 模型名）原样保留。
    """
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute() and path.exists():
        return str(path.resolve())
    return value


def build_train_command(
    config: RewardWeightConfig,
    *,
    base_model: str,
    exp_dir: Path,
    config_path: Path,
    num_steps: int,
    num_generations: int,
    task_set: str,
    split: str,
    seed: int,
    snapshot: Optional[str] = None,
    extra_train_args: Sequence[str] = (),
) -> List[str]:
    """一组消融的 GRPO 训练命令（参数名必须与 rl/train_grpo.py 的 CLI 一致）。"""
    cmd = [
        sys.executable, "-m", "AgenticArxiv.rl.train_grpo",
        "--model", base_model,
        "--output_dir", str(exp_dir),
        "--max_steps", str(num_steps),
        "--num_generations", str(num_generations),
        "--reward_curriculum_steps", str(config.curriculum_steps),
        "--reward_config", str(config_path),
        "--task_set", task_set,
        "--split", split,
        "--seed", str(seed),
    ]
    if snapshot:
        cmd += ["--snapshot", snapshot]
    cmd += list(extra_train_args)
    return cmd


def build_eval_command(
    *,
    model_dir: Path,
    output_dir: Path,
    task_set: str,
    split: str,
    repeat: int = DEFAULT_EVAL_REPEAT,
    seed: int = DEFAULT_EVAL_SEED,
    snapshot: Optional[str] = None,
) -> List[str]:
    """在一个切分上评测训练产物（参数名必须与 benchmark/run_benchmark.py 的 CLI 一致）。"""
    cmd = [
        sys.executable, "-m", "AgenticArxiv.benchmark.run_benchmark",
        "--model", str(model_dir),
        "--backend", "transformers",
        "--agents", EVAL_AGENT,
        "--task-set", task_set,
        "--split", split,
        "--repeat", str(repeat),
        "--seed", str(seed),
        "--offline",
        "--output", str(output_dir),
        "--save-traces",
    ]
    if snapshot:
        cmd += ["--snapshot", snapshot]
    return cmd


def _run_logged(cmd: List[str], log_path: Path, timeout: Optional[float]) -> Optional[int]:
    """运行子进程并把输出写入日志；超时返回 None。"""
    print(f"🚀 {shlex.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(
            f"=== TIMEOUT after {timeout}s ===\n{exc.stdout or ''}\n{exc.stderr or ''}\n",
            encoding="utf-8",
        )
        return None
    log_path.write_text(
        f"=== COMMAND ===\n{shlex.join(cmd)}\n\n"
        f"=== STDOUT ===\n{result.stdout}\n\n"
        f"=== STDERR ===\n{result.stderr}\n\n"
        f"=== RETURN CODE: {result.returncode} ===\n",
        encoding="utf-8",
    )
    return result.returncode


def run_single_experiment(
    config: RewardWeightConfig,
    base_model: str,
    output_dir: Path,
    num_steps: int = 100,
    num_generations: int = 4,
    task_set: str = "expanded",
    split: str = DEFAULT_TRAIN_SPLIT,
    eval_splits: Sequence[str] = DEFAULT_EVAL_SPLITS,
    seed: int = 42,
    eval_repeat: int = DEFAULT_EVAL_REPEAT,
    eval_seed: int = DEFAULT_EVAL_SEED,
    snapshot: Optional[str] = None,
    extra_train_args: Sequence[str] = (),
    timeout: Optional[float] = None,
    dry_run: bool = False,
) -> Dict:
    """训练一组消融配置，并在每个评测切分上评测。"""
    exp_dir = output_dir / config.name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置（weights 子字段供 train_grpo.py --reward_config 读取）
    config_path = exp_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config.to_config_dict(), f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"实验组: {config.name}")
    print(f"描述: {config.description}")
    print(f"权重: format={config.format}, tool={config.tool}, argument={config.argument}, "
          f"process={config.process}, outcome={config.outcome}")
    print(f"课程学习步数: {config.curriculum_steps}")
    print(f"输出目录: {exp_dir}")
    print(f"{'='*60}")

    train_cmd = build_train_command(
        config,
        base_model=base_model,
        exp_dir=exp_dir,
        config_path=config_path,
        num_steps=num_steps,
        num_generations=num_generations,
        task_set=task_set,
        split=split,
        seed=seed,
        snapshot=snapshot,
        extra_train_args=extra_train_args,
    )
    model_dir = exp_dir / "final"
    eval_cmds = {
        split_label(spec): build_eval_command(
            model_dir=model_dir,
            output_dir=exp_dir / "eval" / split_label(spec),
            task_set=task_set,
            split=spec,
            repeat=eval_repeat,
            seed=eval_seed,
            snapshot=snapshot,
        )
        for spec in eval_splits
    }
    record = {
        "config": asdict(config),
        "config_path": str(config_path),
        "train_command": train_cmd,
        "eval_commands": eval_cmds,
    }

    if dry_run:
        print(f"🔍 Dry run，训练命令:\n   {shlex.join(train_cmd)}")
        for label, cmd in eval_cmds.items():
            print(f"   评测 {label}: {shlex.join(cmd)}")
        return {**record, "status": "dry_run"}

    returncode = _run_logged(train_cmd, exp_dir / "training.log", timeout)
    if returncode != 0:
        status = "train_timeout" if returncode is None else "train_failed"
        print(f"❌ 训练失败（{status}），详见 {exp_dir / 'training.log'}")
        return {**record, "status": status, "returncode": returncode}
    print("✅ 训练完成")

    eval_status = {}
    for label, cmd in eval_cmds.items():
        print(f"📊 评测 {label} ...")
        (exp_dir / "eval" / label).mkdir(parents=True, exist_ok=True)
        rc = _run_logged(cmd, exp_dir / "eval" / label / "eval.log", timeout)
        eval_status[label] = "ok" if rc == 0 else ("timeout" if rc is None else f"failed({rc})")
        if rc != 0:
            print(f"⚠️  评测 {label} 未成功: {eval_status[label]}")
    status = "completed" if all(v == "ok" for v in eval_status.values()) else "eval_incomplete"
    return {**record, "status": status, "eval_status": eval_status}


def summarize_eval(summary: Dict) -> Dict:
    """从 run_benchmark 的 summary.json 取出单一 agent 的指标与 strict pass^3。"""
    from rl.self_evolve import pass_k  # 纯 JSON 计算，不加载模型

    by_agent = summary.get("summary_by_agent") or {}
    if EVAL_AGENT not in by_agent:
        raise ValueError(f"summary.json 缺少 agent {EVAL_AGENT!r}，现有 {sorted(by_agent)}")
    agent = by_agent[EVAL_AGENT]
    keys = ("strict_success_rate", "completion_rate", "tool_accuracy",
            "arg_accuracy", "false_finish_rate", "avg_tokens", "count")
    return {f"pass^{PASS_K}": pass_k(summary, PASS_K), **{k: agent.get(k) for k in keys}}


def _fmt(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def summarize_results(
    output_dir: Path,
    configs: Sequence[RewardWeightConfig] = ABLATION_CONFIGS,
    eval_splits: Sequence[str] = DEFAULT_EVAL_SPLITS,
) -> List[Dict]:
    """汇总所有实验组在各评测切分上的结果，写 ablation_summary.json。"""
    print(f"\n{'='*60}")
    print("📊 汇总实验结果")
    print(f"{'='*60}\n")

    labels = [split_label(spec) for spec in eval_splits]
    summary = []
    for config in configs:
        splits = {}
        for label in labels:
            path = output_dir / config.name / "eval" / label / "summary.json"
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                splits[label] = summarize_eval(json.load(f))
        if not splits:
            print(f"⚠️  {config.name}: 无评测结果")
            continue
        summary.append({
            "name": config.name,
            "description": config.description,
            "weights": config.to_config_dict()["weights"],
            "curriculum_steps": config.curriculum_steps,
            "splits": splits,
        })
        cells = " | ".join(
            f"{label} {_fmt(splits.get(label, {}).get(f'pass^{PASS_K}'))}" for label in labels
        )
        print(f"✅ {config.name}: strict pass^{PASS_K}  {cells}")

    summary_path = output_dir / "ablation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n📝 汇总已保存至: {summary_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="多粒度奖励权重消融实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--base_model", type=str, default="outputs/sft/final",
                        help="起点模型路径（默认: outputs/sft/final）")
    parser.add_argument("--output_dir", type=Path,
                        default=Path("artifacts/ablation_reward_weights"),
                        help="实验输出目录（默认: artifacts/ablation_reward_weights）")
    parser.add_argument("--num_steps", type=int, default=100, help="每组训练步数（默认: 100）")
    parser.add_argument("--num_generations", type=int, default=4, help="每个 prompt 的生成数（默认: 4）")
    parser.add_argument("--task_set", choices=["default", "expanded"], default="expanded",
                        help="任务集（默认: expanded）")
    parser.add_argument("--split", type=str, default=DEFAULT_TRAIN_SPLIT,
                        help=f"训练切分（默认: {DEFAULT_TRAIN_SPLIT}）")
    parser.add_argument("--eval_splits", nargs="+", default=list(DEFAULT_EVAL_SPLITS),
                        metavar="[FILE:]NAME", help="评测切分，可多个（默认: 四切分）")
    parser.add_argument("--seed", type=int, default=42,
                        help="训练种子；多种子实验请为每个种子用不同的 --output_dir")
    parser.add_argument("--eval_repeat", type=int, default=DEFAULT_EVAL_REPEAT,
                        help="每个任务评测次数，pass^3 需要 ≥3（默认: 3）")
    parser.add_argument("--eval_seed", type=int, default=DEFAULT_EVAL_SEED, help="评测种子（默认: 45）")
    parser.add_argument("--snapshot", type=str, default=None,
                        help="离线快照路径（默认由训练与评测脚本各自取 data/mock_arxiv_snapshot.json）")
    parser.add_argument("--train_args", type=str, default="",
                        help='原样追加给 train_grpo 的参数，如 "--lr 5e-6 --beta 0.1 --max_turns 6"')
    parser.add_argument("--timeout", type=float, default=0,
                        help="单次训练或评测的超时秒数，0 表示不限（默认: 0）")
    parser.add_argument("--experiments", type=str, nargs="+",
                        help="指定要运行的实验组（默认: 全部）")
    parser.add_argument("--quick_test", action="store_true", help="快速测试模式（10 steps）")
    parser.add_argument("--dry_run", action="store_true", help="只生成配置并打印命令，不训练")
    parser.add_argument("--summarize_only", action="store_true",
                        help="不训练不评测，只汇总 output_dir 下已有的评测结果")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.quick_test:
        args.num_steps = 10
        print("⚡ 快速测试模式：10 steps")
    if args.eval_repeat < PASS_K:
        print(f"⚠️  --eval_repeat={args.eval_repeat} < {PASS_K}，pass^{PASS_K} 将无法计算")

    experiments = ABLATION_CONFIGS
    if args.experiments:
        experiments = [c for c in ABLATION_CONFIGS if c.name in args.experiments]
        unknown = sorted(set(args.experiments) - {c.name for c in experiments})
        if unknown:
            print(f"❌ 未找到指定的实验: {unknown}")
            print(f"可用实验: {[c.name for c in ABLATION_CONFIGS]}")
            return 1

    # 子进程在仓库根目录运行，先把当前目录下的相对路径固定为绝对路径
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        summarize_results(output_dir, experiments, args.eval_splits)
        return 0

    print(f"🔬 将运行 {len(experiments)} 个实验组")
    print(f"📁 输出目录: {output_dir}")

    results = []
    for config in experiments:
        results.append(run_single_experiment(
            config=config,
            base_model=_abs_if_exists(args.base_model),
            output_dir=output_dir,
            num_steps=args.num_steps,
            num_generations=args.num_generations,
            task_set=args.task_set,
            split=args.split,
            eval_splits=args.eval_splits,
            seed=args.seed,
            eval_repeat=args.eval_repeat,
            eval_seed=args.eval_seed,
            snapshot=_abs_if_exists(args.snapshot),
            extra_train_args=shlex.split(args.train_args),
            timeout=args.timeout or None,
            dry_run=args.dry_run,
        ))

    meta_path = output_dir / "experiments_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "total": len(experiments),
            "experiments": [c.to_config_dict() for c in experiments],
            "results": results,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }, f, indent=2, ensure_ascii=False)
    print(f"\n📝 实验元信息已保存至: {meta_path}")

    if not args.dry_run:
        summarize_results(output_dir, experiments, args.eval_splits)

    failed = [r["config"]["name"] for r in results if r["status"] not in ("completed", "dry_run")]
    print(f"\n{'='*60}")
    if failed:
        print(f"⚠️  未完成的实验组: {failed}")
    else:
        print("✅ 所有实验完成")
    print(f"{'='*60}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
