"""Train, evaluate and run the offline benchmark, or resume only the benchmark."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = Path("outputs/grpo_62x3")
DEST = TRAIN / "eval"
DATA = Path("local_run/release_4b_v2")
BASE = Path("local_run/Qwen3-VL-4B-Instruct").resolve()
MODELS = {"base": BASE, "sft": Path("outputs/paper_4b_v2_sft/final"), "grpo": TRAIN / "final"}


def run(module, *args):
    print(f"执行 {module} {' '.join(map(str, args))}", flush=True)
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def evaluate():
    # 上轮的基座和 SFT 测试结果通过题目、模型、顺序校验才复用。
    for name in ("test.jsonl", "chart_val.jsonl", "chart_test.jsonl"):
        src = DATA / name
        dst = DEST / name
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise ValueError(f"测试集发生变化 {src}")
        shutil.copyfile(src, dst)
    test = [json.loads(line) for line in (DEST / "test.jsonl").read_text(encoding="utf8").splitlines()]
    if len(test) != 200:
        raise ValueError("自建测试集应有 200 道题")
    for stage in ("grpo", "sft", "base"):
        model = MODELS[stage]
        os.environ["VLM_ADAPTER_PATH"] = "" if stage == "base" else str(model.resolve())
        for suffix in ("", "_repeat"):
            name = stage + suffix + ".jsonl"
            path = DEST / name
            if stage != "grpo" and not path.exists() and (DATA / name).exists():
                path = DATA / name
            rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
            if len(rows) == len(test) and all(
                r["id"] == t["id"] and r["task"] == t["task"] and
                Path(r["checkpoint"]).resolve() == model.resolve() for r, t in zip(rows, test)
            ):
                if path != DEST / name:
                    shutil.copyfile(path, DEST / name)
                print(f"复用 {name} 的 200 条结果")
                continue
            flags = ["--repeat-eval"] if suffix else []
            run("expansion.evaluate", stage, "--model", model, "--base-model", BASE, "--data", DEST, *flags)
        for split in ("val", "test"):
            name = f"chart_{split}_{stage}.json"
            adapter = ["--adapter", model] if stage != "base" else []
            source = DATA / name
            target = DEST / name
            if stage != "grpo" and source.is_file() and not target.exists():
                result = json.loads(source.read_text(encoding="utf8"))
                rows = result["results"]
                labels = [json.loads(line) for line in (DEST / f"chart_{split}.jsonl").read_text(encoding="utf8").splitlines()]
                expected = str(model.resolve()) if adapter else None
                if (result["adapter"] == expected and result["base"] == str(BASE)
                        and len(rows) == len(labels) and all(all(row.get(k) == v for k, v in r.items()) for r, row in zip(labels, rows))):
                    shutil.copyfile(source, target)
                    continue
            run("expansion.chart_eval", "--base", BASE, *adapter, "--data", DEST / f"chart_{split}.jsonl",
                "--output", target)
    run("expansion.evaluate", "report", "--data", DEST)
    print(f"三模型对比报告已保存至 {DEST / 'report.md'}", flush=True)


def benchmark():
    snapshot = Path("local_run/grpo_local/pilot/mock_arxiv_snapshot.json")
    if not snapshot.is_file():
        snapshot = Path("data/mock_arxiv_snapshot.json")
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    # 先用正式 benchmark 的离线标准流程检查整套题；用临时目录隔离回放产物。
    with tempfile.TemporaryDirectory() as scratch:
        for key in ("PDF_RAW_PATH", "PDF_TRANSLATED_PATH", "PDF_FIGURES_PATH"):
            os.environ[key] = str(Path(scratch) / key)
        from benchmark.semantic_oracle import attach_expected_paper_ids
        from benchmark.tasks_expanded import get_expanded_tasks
        from tools.bootstrap import require_all_tools

        require_all_tools("离线 benchmark")
        tasks = get_expanded_tasks()
        print(f"正在检查 {len(tasks)} 道题的离线工具记录：{snapshot}", flush=True)
        checked = attach_expected_paper_ids(tasks, snapshot)
        if len(checked) != len(tasks):
            raise RuntimeError("离线工具回放题数异常")
        print(f"离线标准流程检查通过 {len(checked)}/{len(tasks)}", flush=True)
    with snapshot.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    root = DEST / ("offline_" + digest[:12])
    root.mkdir(parents=True, exist_ok=True)
    (root / "snapshot.sha256").write_text(digest, encoding="utf8")
    print(f"基准结果目录 {root}", flush=True)
    os.environ["AA_EVAL_GREEDY"] = "1"
    for stage, model in MODELS.items():
        os.environ["VLM_ADAPTER_PATH"] = "" if stage == "base" else str(model.resolve())
        for trial in (1, 2):
            folder = root / f"bench_{stage}_{trial}"
            if (folder / "completed").is_file():
                continue
            folder.mkdir(exist_ok=True)
            manifest = Path(str(snapshot) + ".manifest.json")
            if manifest.is_file():
                shutil.copyfile(manifest, folder / "snapshot_manifest.json")
            run("AgenticArxiv.benchmark.run_benchmark", "--model", BASE, "--task-set", "expanded",
                "--offline", "--snapshot", snapshot, "--backend", "transformers", "--agents", "regex",
                "--repeat", 1, "--output", folder)
            if not (folder / "summary.json").is_file():
                raise RuntimeError(f"缺少 benchmark 结果 {folder}")
            if (folder / "errors.csv").is_file():
                raise RuntimeError(f"存在异常，请检查 {folder}/errors.csv")
            (folder / "completed").write_text(str(snapshot), encoding="utf8")


def main():
    os.chdir(ROOT)
    TRAIN.mkdir(parents=True, exist_ok=True)
    with (TRAIN / "after.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1:] == ["--benchmark-only"]:
            if not (DEST / "report.md").is_file():
                raise FileNotFoundError(DEST / "report.md")
            print("复用已完成的训练和主评测，仅补跑离线基准测试。", flush=True)
        else:
            run("expansion.train_grpo_62x3", *sys.argv[1:])
        if "--check" in sys.argv or "--help" in sys.argv or "-h" in sys.argv:
            return
        result = json.loads((TRAIN / "summary.json").read_text(encoding="utf8"))
        if result["steps"] != 93 or result["samples"] != 744:
            raise RuntimeError("训练覆盖检查未通过，停止评测")
        DEST.mkdir(exist_ok=True)
        files = [m / "adapter_model.safetensors" for m in list(MODELS.values())[1:]]
        inputs = {}
        for path in files:
            with path.open("rb") as stream:
                inputs[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        stamp = DEST / "inputs.json"
        if stamp.exists() and json.loads(stamp.read_text()) != inputs:
            raise ValueError("评测权重发生变化，请先将原 eval 目录另存")
        stamp.write_text(json.dumps(inputs), encoding="utf8")
        if "--benchmark-only" not in sys.argv:
            evaluate()
        benchmark()
        print(f"训练后评测和基准测试已结束，结果在 {DEST}，云端保持开机。")


if __name__ == "__main__":
    main()
