"""单卡训练 probe_140/full 的 62 道题，三个阶段依次续接 LoRA 权重。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from expansion import probe_88 as probe

POOL = Path("outputs/probe_140")
DATA = POOL / "full"
EXPECTED = {"tool": 21, "fault": 18, "chart": 23}
BASE = Path("local_run/Qwen3-VL-4B-Instruct")
SFT = Path("outputs/paper_4b_v2_sft/final")
OUT = Path("outputs/grpo_62")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_data(*, return_tasks=False):
    from benchmark.semantic_oracle import attach_expected_paper_ids
    from benchmark.task_io import load_tasks
    from rl.paper_tasks import expert, load, score
    from tools.bootstrap import require_all_tools

    require_all_tools("GRPO 62")
    if read(POOL / "summary.json")["full"] != {**EXPECTED, "total": 62}:
        raise ValueError("请核对 outputs/probe_140/summary.json 中的 full 统计")
    tools = load_tasks("expanded", f"{DATA}/tool.json:rl_train")
    tools = attach_expected_paper_ids(tools, probe.SNAPSHOT)
    faults = load(DATA / "fault.jsonl")
    for t in faults:
        if score(t, {"history": expert(t)}) != 1:
            raise ValueError(f"故障题回放失败 {t['id']}")
    charts = probe.load_chart_rows(DATA / "chart.jsonl")
    ids = {"tool": [t["id"] for t in tools], "fault": [t["id"] for t in faults],
           "chart": [t["task_id"] for t in charts]}
    unique_ids = {tid for rows in ids.values() for tid in rows}
    if {k: len(v) for k, v in ids.items()} != EXPECTED or len(unique_ids) != 62:
        raise ValueError("full 题库数量不符或有重复题目")
    selected = {r["id"]: r["kind"] for r in load(POOL / "scores.jsonl") if r["tier"] != "rejected"}
    if selected != {tid: kind for kind, rows in ids.items() for tid in rows}:
        raise ValueError("筛选分数记录和 full 训练题不一致")
    print("已核对 21 道工具题、18 道故障题和 23 道图片题，共 62 道。", flush=True)
    if return_tasks:
        return {'tool': tools, 'fault': faults, 'chart': charts}
    return ids


def command(kind, adapter, folder, steps, checkpoint=None):
    cmd = [sys.executable, "-u", "-m"]
    if kind == "chart":
        cmd += ["expansion.train_chart_grpo", "--model", str(adapter), "--base-model", str(BASE),
                "--data", str(DATA / "chart.jsonl"), "--output-dir", str(folder),
                "--max-steps", str(steps), "--save-steps", "5", "--report-to", "none"]
        if checkpoint:
            cmd += ["--resume", str(checkpoint)]
        return cmd

    cmd += ["AgenticArxiv.rl.train_grpo", "--model", str(adapter), "--base_model", str(BASE),
            "--output_dir", str(folder), "--no-qlora", "--batch_size", "4", "--grad_accum", "1",
            "--num_generations", "4", "--max_turns", "9", "--max_completion_length", "2048",
            "--max_steps", str(steps), "--lr", "5e-6", "--beta", "0.1", "--temperature", "1.0",
            "--reward_curriculum_steps", "0", "--canary_steps", "0", "--no-verify", "--report_to", "none",
            "--save_steps", "5", "--save_total_limit", "2", "--save_rollout_traces", "--allow_zero_variance"]
    if kind == "tool":
        cmd += ["--task_set", "expanded", "--split", f"{DATA}/tool.json:rl_train",
                "--snapshot", str(probe.SNAPSHOT)]
    else:
        cmd += ["--task_set", "paper", "--split", str(DATA / "fault.jsonl")]
    if checkpoint:
        cmd += ["--resume_from_checkpoint", str(checkpoint)]
    return cmd


def latest(folder):
    candidates = []
    for state in folder.glob("checkpoint-*/trainer_state.json"):
        checkpoint = state.parent
        if all((checkpoint / f).is_file() for f in
               ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth")):
            candidates.append(checkpoint)
    return max(candidates, key=lambda p: int(p.name.split("-")[-1]), default=None)


def audit(folder, kind, ids, source):
    weights = folder / "final/adapter_model.safetensors"
    if not (folder / "final/adapter_config.json").is_file() or not weights.is_file():
        raise RuntimeError(f"{kind} 阶段缺少 LoRA 权重")
    if probe.file_sha256(weights) == probe.file_sha256(source / "adapter_model.safetensors"):
        raise RuntimeError(f"{kind} 权重未变化，请检查奖励和梯度")
    batches = defaultdict(list)
    trace = "chart_scores.jsonl" if kind == "chart" else "rollout_traces.jsonl"
    for line in (folder / trace).read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        batches[row["task_id"]].append(row["reward"])
    if set(batches) != set(ids) or any(len(vals) != 4 for vals in batches.values()):
        raise RuntimeError(f"{kind} 实际采样与计划不一致，请检查 {folder / trace}")
    useful = sum(max(vals) > min(vals) for vals in batches.values())
    if not useful:
        raise RuntimeError(f"{kind} 全部同组同分，暂停后续训练")
    print(f"{kind} 完成，{len(ids)} 道题均已采样，其中 {useful} 道组内有分差。", flush=True)
    return {"tasks": len(ids), "varied": useful, "samples": 4 * len(ids)}


def run_stage(kind, adapter, folder, steps):
    checkpoint_dir = folder / "checkpoints" if kind == "chart" else folder
    checkpoint = latest(checkpoint_dir)
    start = int(checkpoint.name.split("-")[-1]) if checkpoint else 0
    if not start and folder.exists() and any(folder.iterdir()):
        # 首次存盘前中断，保留旧日志并重新开始当前阶段。
        backup = tempfile.mkdtemp(prefix=f"{kind}_interrupted_", dir=folder.parent)
        shutil.move(str(folder), backup)
        print(f"首个检查点前中断，旧日志保留在 {backup}")
    cmd = command(kind, adapter, folder, steps, checkpoint)
    print(f"开始 {kind}，从 {adapter} 接着训练，进度 {start}/{steps}", flush=True)
    if kind == "chart":
        if checkpoint:
            truncate_trace(folder / "chart_scores.jsonl", start)
        subprocess.run(cmd, check=True)
        return

    # 工具训练器启动就清空指定的轨迹文件，续跑部分单独写，保留断点之前的记录。
    trace = folder / "rollout_traces.jsonl"
    segment = folder / "new_traces.jsonl"
    if checkpoint and segment.exists():
        join_trace(trace, segment)
    if checkpoint:
        truncate_trace(trace, start)
        cmd += ["--rollout_trace_path", str(segment.resolve())]
    subprocess.run(cmd, check=True)
    if checkpoint and segment.exists():
        join_trace(trace, segment)


def truncate_trace(trace, start):
    lines = trace.read_bytes().splitlines(keepends=True)[:4 * start]
    if len(lines) != 4 * start:
        raise ValueError(f"断点的采样记录不完整 {trace}")
    trace.write_bytes(b"".join(lines))


def join_trace(trace, segment):
    with trace.open("ab") as stream:
        stream.write(segment.read_bytes())
    segment.unlink()


def train(ids):

    adapter = SFT
    report = {}
    for kind, task_ids in ids.items():
        folder = OUT / kind
        done = folder / "completed.json"
        if done.is_file():
            report[kind] = read(done)
            print(f"{kind} 已完成，直接使用已保存的权重。", flush=True)
        else:
            run_stage(kind, adapter, folder, len(task_ids))
            result = audit(folder, kind, task_ids, adapter)
            probe.save(done, [result])
            report[kind] = result
        adapter = folder / "final"
    probe.save(OUT / "summary.json", [report])
    print(f"三阶段完成。最终 LoRA 保存在 {adapter}，请用相同测试集对比 SFT。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只检查本地训练数据和训练入口")
    args = parser.parse_args()
    os.chdir(probe.ROOT)
    with tempfile.TemporaryDirectory() as scratch:
        for key in ("PDF_RAW_PATH", "PDF_TRANSLATED_PATH", "PDF_FIGURES_PATH"):
            os.environ[key] = str(Path(scratch) / key)
        ids = check_data()
        import torch
        from rl.grpo_reward import require_rollout_func_support

        from AgenticArxiv.rl.train_grpo import build_parser

        require_rollout_func_support()
        for kind in ("tool", "fault"):
            build_parser().parse_args(command(kind, SFT, OUT / kind, EXPECTED[kind])[4:])
        for file in (BASE / "config.json", SFT / "adapter_config.json", SFT / "adapter_model.safetensors"):
            if not file.is_file():
                raise FileNotFoundError(file)
        if args.check:
            print(f"训练入口和模型文件检查通过。CUDA 可用：{torch.cuda.is_available()}")
            return
        if not torch.cuda.is_available():
            raise RuntimeError("需要一张可用的 CUDA 显卡")
        OUT.mkdir(parents=True, exist_ok=True)
        files = [DATA / "tool.json", DATA / "fault.jsonl", DATA / "chart.jsonl", probe.SNAPSHOT,
                 SFT / "adapter_model.safetensors", BASE / "config.json"]
        inputs = {str(f): probe.file_sha256(f) for f in files}
        manifest = OUT / "inputs.json"
        if manifest.is_file() and read(manifest) != inputs:
            raise ValueError("数据或初始模型发生变化，请使用独立输出目录")
        probe.save(manifest, [inputs])
        train(ids)


if __name__ == "__main__":
    main()
