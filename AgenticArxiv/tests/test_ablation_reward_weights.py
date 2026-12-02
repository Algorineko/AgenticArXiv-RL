"""奖励权重消融脚本与它调用的两个 CLI 之间的契约。

消融脚本把训练与评测拼成子进程命令。参数名一旦与 train_grpo /
run_benchmark 的 CLI 对不上，每一组都会在 argparse 阶段以退出码 2 失败；
这些测试把脚本拼出的命令交给真实的解析器，不需要 GPU、模型或快照。
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "AgenticArxiv"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ablation_reward_weights as ablation  # noqa: E402
from benchmark.run_benchmark import build_parser as benchmark_parser  # noqa: E402
from benchmark.splits import load_split  # noqa: E402
from rl.train_grpo import build_parser as grpo_parser  # noqa: E402
from rl.train_grpo import load_reward_config  # noqa: E402

MODULE_PREFIX = 3  # [python, "-m", module]


def _train_cmd(config, tmp: Path, **overrides):
    kwargs = dict(
        base_model="outputs/sft/final",
        exp_dir=tmp / config.name,
        config_path=tmp / config.name / "config.json",
        num_steps=100,
        num_generations=4,
        task_set="expanded",
        split=ablation.DEFAULT_TRAIN_SPLIT,
        seed=42,
    )
    kwargs.update(overrides)
    return ablation.build_train_command(config, **kwargs)


class TestTrainCommandMatchesCli(unittest.TestCase):
    def test_every_config_parses_with_train_grpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            for config in ablation.ABLATION_CONFIGS:
                cmd = _train_cmd(config, Path(tmp))
                self.assertEqual(cmd[1:MODULE_PREFIX], ["-m", "AgenticArxiv.rl.train_grpo"])
                args = grpo_parser().parse_args(cmd[MODULE_PREFIX:])
                self.assertEqual(args.reward_config, str(Path(tmp) / config.name / "config.json"))
                self.assertEqual(args.reward_curriculum_steps, config.curriculum_steps)
                self.assertEqual(args.max_steps, 100)
                self.assertEqual(args.seed, 42)
                self.assertEqual(args.task_set, "expanded")

    def test_snapshot_and_extra_args_are_forwarded(self):
        config = ablation.ABLATION_CONFIGS[0]
        with tempfile.TemporaryDirectory() as tmp:
            cmd = _train_cmd(
                config, Path(tmp), seed=43, snapshot="/data/snap.json",
                extra_train_args=["--lr", "5e-6", "--beta", "0.1", "--max_turns", "6"],
            )
            args = grpo_parser().parse_args(cmd[MODULE_PREFIX:])
        self.assertEqual(args.snapshot, "/data/snap.json")
        self.assertEqual((args.lr, args.beta, args.max_turns, args.seed), (5e-6, 0.1, 6, 43))

    def test_default_train_split_resolves(self):
        self.assertEqual(len(load_split(ablation.DEFAULT_TRAIN_SPLIT)), 33)


class TestEvalCommandMatchesCli(unittest.TestCase):
    def test_eval_command_parses_and_targets_the_trained_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "baseline" / "final"
            for spec in ablation.DEFAULT_EVAL_SPLITS:
                out = Path(tmp) / "baseline" / "eval" / ablation.split_label(spec)
                cmd = ablation.build_eval_command(
                    model_dir=model_dir, output_dir=out, task_set="expanded", split=spec,
                )
                self.assertEqual(cmd[1:MODULE_PREFIX], ["-m", "AgenticArxiv.benchmark.run_benchmark"])
                args = benchmark_parser().parse_args(cmd[MODULE_PREFIX:])
                self.assertEqual(args.model, str(model_dir))
                self.assertEqual(args.backend, "transformers")
                self.assertEqual(args.agents, ["regex"])  # pass^k 要求单一 agent
                self.assertEqual(args.task_set, "expanded")
                self.assertEqual(args.split, spec)
                self.assertEqual(args.repeat, 3)
                self.assertEqual(args.seed, 45)
                self.assertTrue(args.offline)
                self.assertEqual(args.output, str(out))

    def test_default_eval_splits_resolve_with_expected_sizes(self):
        sizes = {ablation.split_label(s): len(load_split(s)) for s in ablation.DEFAULT_EVAL_SPLITS}
        # 与 docs/rl_paradigm_comparison.md 的四切分表一致（任务数 × 3 次）
        self.assertEqual(sizes, {"rl_train": 33, "dev": 8, "iid_test": 18, "ood_test": 4})


class TestDryRun(unittest.TestCase):
    def test_dry_run_writes_configs_and_commands_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ablation"
            rc = ablation.main(["--dry_run", "--output_dir", str(out),
                                "--experiments", "baseline", "no_curriculum"])
            self.assertEqual(rc, 0)
            meta = json.loads((out / "experiments_meta.json").read_text(encoding="utf-8"))
            self.assertEqual([r["status"] for r in meta["results"]], ["dry_run", "dry_run"])
            for result in meta["results"]:
                grpo_parser().parse_args(result["train_command"][MODULE_PREFIX:])
                for cmd in result["eval_commands"].values():
                    benchmark_parser().parse_args(cmd[MODULE_PREFIX:])
            # 生成的 config.json 能被 train_grpo 读回同样的权重
            path, weights = load_reward_config(str(out / "no_curriculum" / "config.json"))
            self.assertEqual(weights, {"format": 1.0, "tool": 3.0, "argument": 2.0,
                                       "process": 1.0, "outcome": 3.0})

    def test_unknown_experiment_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                ablation.main(["--dry_run", "--output_dir", tmp, "--experiments", "nope"]), 1
            )


class TestLoadRewardConfig(unittest.TestCase):
    def _write(self, tmp: str, payload) -> str:
        path = Path(tmp) / "config.json"
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload),
                        encoding="utf-8")
        return str(path)

    def test_partial_weights_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, weights = load_reward_config(self._write(tmp, {"weights": {"tool": 5}}))
        self.assertEqual(weights, {"tool": 5.0})

    def test_outcome_only_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, weights = load_reward_config(self._write(tmp, {"weights": {
                "format": 0, "tool": 0, "argument": 0, "process": 0, "outcome": 3}}))
        self.assertEqual(weights["outcome"], 3.0)

    def test_invalid_configs_fail_loudly(self):
        cases = {
            "missing weights": {"name": "x"},
            "empty weights": {"weights": {}},
            "unknown component": {"weights": {"tool": 1, "speed": 1}},
            "negative": {"weights": {"tool": -1}},
            "non-numeric": {"weights": {"tool": "3"}},
            "boolean": {"weights": {"tool": True}},
            "all zero": {"weights": {k: 0 for k in
                                     ("format", "tool", "argument", "process", "outcome")}},
            "not json": "{weights",
            "not an object": [1, 2],
        }
        for label, payload in cases.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(SystemExit):
                    load_reward_config(self._write(tmp, payload))

    def test_missing_file_fails(self):
        with self.assertRaises(SystemExit):
            load_reward_config("/nonexistent/config.json")


def _summary(trials):
    """trials: {task_id: [strict_success_bool, ...]} → 最小可用的 summary.json。"""
    details = []
    for task_id, outcomes in trials.items():
        for ok in outcomes:
            details.append({
                "agent_type": "regex", "task_id": task_id, "completed": ok,
                "tool_accurate": ok, "false_finish": False,
                "arg_score": 1.0, "arg_applicable": True,
                "ref_score": 1.0, "ref_applicable": False,
                "terminal_semantics_score": 1.0, "terminal_semantics_applicable": False,
            })
    n = len(details)
    return {
        "summary_by_agent": {"regex": {
            "count": n, "strict_success_rate": sum(r["completed"] for r in details) / n,
            "completion_rate": 1.0, "tool_accuracy": 1.0, "arg_accuracy": 1.0,
            "false_finish_rate": 0.0, "avg_tokens": 100.0,
        }},
        "details": details,
    }


class TestSummarize(unittest.TestCase):
    def test_reads_nested_agent_metrics_and_pass3(self):
        # 一个任务 3/3 成功（pass^3=1），一个 2/3（pass^3=0）→ 平均 0.5
        summary = _summary({"a": [True, True, True], "b": [True, True, False]})
        row = ablation.summarize_eval(summary)
        self.assertAlmostEqual(row["pass^3"], 0.5)
        self.assertAlmostEqual(row["strict_success_rate"], 5 / 6)
        self.assertEqual(row["arg_accuracy"], 1.0)

    def test_missing_agent_is_an_error(self):
        with self.assertRaises(ValueError):
            ablation.summarize_eval({"summary_by_agent": {"mcp": {}}, "details": []})

    def test_summarize_results_collects_per_split(self):
        config = ablation.ABLATION_CONFIGS[0]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            split_dir = out / config.name / "eval" / "iid_test"
            split_dir.mkdir(parents=True)
            (split_dir / "summary.json").write_text(
                json.dumps(_summary({"a": [True, True, True]})), encoding="utf-8"
            )
            rows = ablation.summarize_results(out, [config], ablation.DEFAULT_EVAL_SPLITS)
            saved = json.loads((out / "ablation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(rows, saved)
        self.assertEqual(list(rows[0]["splits"]), ["iid_test"])
        self.assertEqual(rows[0]["splits"]["iid_test"]["pass^3"], 1.0)


if __name__ == "__main__":
    unittest.main()
