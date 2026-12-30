"""云端冻结 SFT 筛选 33 + 15 + 40 道题。项目根目录运行 python -m expansion.probe_88。"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AgenticArxiv"))
os.environ.setdefault("STORE_BACKEND", "memory")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from expansion.chart_eval import append_checkpoint, file_sha256, load_checkpoint
from expansion.chartqa import PROMPT
from expansion.train_chart_grpo import chart_reward, load_chart_rows
from rl.paper_tasks import PaperEnv, load

DATA = Path("local_run/grpo_local/pilot")
SNAPSHOT = DATA / "mock_arxiv_snapshot.json"
SPLIT = Path("data/splits/v6_grpo_train.json")
FAULT = DATA / "fault_grpo_22.jsonl"
CHART = DATA / "chart_grpo_40.jsonl"


def pool():
    from benchmark.task_io import load_tasks
    from benchmark.semantic_oracle import attach_expected_paper_ids
    from tools.bootstrap import require_all_tools

    require_all_tools("88 题筛选")
    tools = load_tasks("expanded", f"{SPLIT}:rl_train")
    tools = attach_expected_paper_ids(tools, SNAPSHOT)
    faults = load(FAULT)
    old = faults[:7]
    if any(not t["id"].startswith("weak-") for t in faults[7:]) or any(
        t["id"].startswith("weak-") for t in old
    ):
        raise ValueError("故障题顺序与 pilot 数据不符")
    verified = DATA.parent / "cloud_qualified.jsonl"
    if verified.exists() and load(verified) != old:
        raise ValueError("旧 7 题与云端已通过记录不一致")
    charts = load(CHART)
    load_chart_rows(CHART)
    tasks = {"tool": tools, "fault": faults[7:], "chart": charts}
    ids = {t["id"] for rows in tasks.values() for t in rows}
    if list(map(len, tasks.values())) != [33, 15, 40] or len(ids) != 88 or len(old) != 7:
        raise ValueError("请检查 pilot 数据数量或重复 ID")
    print("已检查工具题 33、新故障题 15、图片题 40，另保留旧故障题 7。")
    return tasks, old


class Sampler:
    def __init__(self, args, tasks):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from rl.grpo_reward import build_prompt_dataset, make_grpo_reward_fn, make_multiturn_rollout_func
        from rl.multiturn_env import make_environment_factory
        from rl.reward import RewardCalculator

        self.processor = AutoProcessor.from_pretrained(args.base, max_pixels=1024**2, local_files_only=True)
        self.processing_class = self.processor.tokenizer
        self.processing_class.padding_side = "left"
        base = AutoModelForImageTextToText.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True
        )
        self.model = PeftModel.from_pretrained(base, args.model, local_files_only=True).eval()
        self.max_completion_length = 2048
        self.prompts = {}
        self.rollouts = {}
        self.rewards = {}
        paper = {t["id"]: t for t in tasks["fault"]}
        factories = {"fault": lambda: PaperEnv(paper)}
        if tasks.get("tool"):
            factories["tool"] = make_environment_factory(SNAPSHOT)
        for kind, factory in factories.items():
            definitions = {t["id"]: t for t in tasks[kind]}
            for row in build_prompt_dataset(tasks[kind]):
                self.prompts[row["task_id"]] = row["prompt"]
            self.rollouts[kind] = make_multiturn_rollout_func(factory, 9, tasks_by_id=definitions)
            self.rewards[kind] = make_grpo_reward_fn(definitions, reward_calc=RewardCalculator(curriculum_steps=0))

    def generate(self, inputs, limit, **kwargs):
        inputs = inputs.to(self.model.device)
        output = self.model.generate(
            **inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
            max_new_tokens=limit, pad_token_id=self.processing_class.pad_token_id, **kwargs
        )
        return output[:, inputs.input_ids.shape[1]:]

    def _generate_single_turn(self, sequences, images, extras):
        # 项目多轮 rollout 每次仅传入仍在做题的样本。
        tok = self.processing_class
        batch = tok.pad({"input_ids": sequences}, padding=True, return_tensors="pt")
        tokens = self.generate(batch, 2048, stop_strings=["Observation:"], tokenizer=tok)
        eos = self.model.generation_config.eos_token_id
        stops = {eos} if isinstance(eos, int) else set(eos or [])
        turns = []
        for row in tokens.tolist():
            end = next((i + 1 for i, token in enumerate(row) if token in stops), len(row))
            turns.append(row[:end])
        return turns, None, None

    def chart(self, task):
        from PIL import Image

        content = [{"type": "image"}, {"type": "text", "text": task["question"].strip() + PROMPT}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        with Image.open(task["image"]) as image:
            inputs = self.processor(text=[prompt] * 4, images=[image.convert("RGB")] * 4, return_tensors="pt")
        answers = self.processor.batch_decode(self.generate(inputs, 32), skip_special_tokens=True)
        return chart_reward(answers, [task["answer"].strip()] * 4)

    def sample(self, kind, task):
        if kind == "chart":
            return self.chart(task)
        tid = task["id"]
        result = self.rollouts[kind]([self.prompts[tid]] * 4, self)
        texts = self.processing_class.batch_decode(result["completion_ids"], skip_special_tokens=True)
        return self.rewards[kind](completions=texts, task_id=tid, trajectory_results=result["trajectory_results"])


def save(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
    tmp.replace(path)


def export(out, tasks, old, counts):
    summary = {}
    for kind, rows in tasks.items():
        picked = [t for t in rows if counts[t["id"]] >= 2]
        summary[kind] = len(picked)
        if kind == "tool":
            save(out / "tool.json", [{"task_set": "expanded", "split": {"rl_train": [t["id"] for t in picked]}}])
        else:
            save(out / f"{kind}.jsonl", picked)
            if kind == "fault":
                save(out / "fault_with_previous.jsonl", old + picked)
    summary["selected_88"] = sum(summary.values())
    summary["including_previous_7"] = summary["selected_88"] + len(old)
    save(out / "summary.json", [summary])
    print(f"工具 {summary['tool']}/33，新故障 {summary['fault']}/15，图片 {summary['chart']}/40，"
          f"本次入选 {summary['selected_88']}/88，含旧题共 {summary['including_previous_7']} 道。结果在 {out}")


def sample_groups(args, tasks, inputs):
    from transformers import set_seed
    from rl.grpo_reward import require_rollout_func_support

    require_rollout_func_support()
    files = [*inputs, args.model / "adapter_config.json",
             args.model / "adapter_model.safetensors", args.base / "config.json"]
    files.extend(Path(t["image"]) for t in tasks["chart"])
    identity = {"groups": args.groups, "base": str(args.base.resolve()), "model": str(args.model.resolve()),
                "inputs": {str(p): file_sha256(p) for p in files}}
    jobs = [(kind, t) for kind, rows in tasks.items() for t in rows]
    scores_by_id = {}
    passed = 0
    sampler = None
    for n, (kind, task) in enumerate(jobs, 1):
        tid = task["id"]
        batches = scores_by_id[tid] = []
        varied = 0
        dest = args.output / "groups" / f"{n:02d}_{kind}.jsonl"
        keys = [f"{tid}:{g}" for g in range(args.groups)]
        previous = load_checkpoint(dest, identity, keys)
        for group in range(args.groups):
            key = f"{tid}:{group}"
            if group < len(previous):
                row = previous[group]
            else:
                if sampler is None:
                    sampler = Sampler(args, tasks)
                set_seed(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
                scores = sampler.sample(kind, task)
                row = {"id": key, "task_id": tid, "kind": kind, "group": group, "scores": scores}
            scores = row["scores"]
            if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
                raise ValueError(f"无效分数 {key}: {scores}")
            if group >= len(previous):
                append_checkpoint(dest, identity, row)
            batches.append(scores)
            varied += int(max(scores) > min(scores))
            if varied >= 2:
                passed += 1
            print(f"[{n}/{len(jobs)}] {tid} 第 {group+1} 组 {scores} 差异组 {varied}，"
                  f"累计通过 {passed}", flush=True)
            if varied >= 2:
                break
    return scores_by_id


def run(args, tasks, old):
    scores = sample_groups(args, tasks, [SPLIT, SNAPSHOT, FAULT, CHART])
    counts = {tid: sum(max(g) > min(g) for g in batches) for tid, batches in scores.items()}
    export(args.output, tasks, old, counts)


def main(prepare=pool, execute=run, output="outputs/probe_88", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base", type=Path, default=Path("local_run/Qwen3-VL-4B-Instruct"))
    parser.add_argument("--model", type=Path, default=Path("outputs/paper_4b_v2_sft/final"))
    parser.add_argument("--output", type=Path, default=Path(output))
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--check", action="store_true", help="只检查数据和图片")
    parser.add_argument("--no-shutdown", action="store_true", help="筛选完成后保持云端实例运行")
    args = parser.parse_args()
    if args.groups < 2:
        parser.error("--groups 至少为 2")
    os.chdir(ROOT)
    shutdown = sys.platform == "linux" and not args.check and not args.no_shutdown
    if shutdown:
        print("筛选成功后将自动关机。如需保持运行，请用 --no-shutdown 重新启动。", flush=True)
    # 每次 reset 会恢复工具目录，用空目录避免反复复制原项目中的 PDF。
    with tempfile.TemporaryDirectory() as scratch:
        for key in ("PDF_RAW_PATH", "PDF_TRANSLATED_PATH", "PDF_FIGURES_PATH"):
            os.environ[key] = str(Path(scratch) / key)
        tasks, old = prepare()
        if not args.check:
            import torch
            with torch.inference_mode():
                execute(args, tasks, old)

    if shutdown:
        print("筛选结果已保存，60 秒后关闭实例。按 Ctrl+C 取消关机。", flush=True)
        try:
            time.sleep(60)
        except KeyboardInterrupt:
            print("已取消关机。")
            return
        # AutoDL 的关机入口可能是无 shebang 的脚本，交给 Bash 处理。
        command = ["/bin/bash", "-c", "/usr/bin/shutdown"]
        if os.geteuid() != 0:
            command = ["sudo", "-n", *command]
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"筛选结果已保存，自动关机失败，请立即到 AutoDL 控制台手动关机。{exc}")


if __name__ == "__main__":
    main()

