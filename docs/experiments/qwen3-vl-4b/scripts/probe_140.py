"""只采样新增 60 道故障题、80 道图片题，合并第一轮合格题。"""

import json
import math
import tarfile
from collections import Counter
from pathlib import Path

from expansion import probe_88 as probe

from rl.paper_tasks import expert, load, score  # isort: skip

DATA = probe.DATA.parent / "probe_140"
FAULT = DATA / "fault_60.jsonl"
CHART = DATA / "chart_80.jsonl"
PREVIOUS = Path("outputs/probe_88")
SCENARIOS = ("retry_once", "retry_twice", "switch_on_failure", "permanent_fallback", "retry_exhausted")


def candidates():
    faults, charts = load(FAULT), load(CHART)
    pilot_faults, pilot_charts = load(probe.FAULT), load(probe.CHART)
    ids = [t["id"] for t in faults + charts + pilot_faults + pilot_charts]
    if len(set(ids)) != len(ids):
        raise ValueError("候选 ID 重复或与上轮重叠")
    if Counter(t["scenario"] for t in faults) != Counter({name: 12 for name in SCENARIOS}):
        raise ValueError("故障题需要 5 类各 12 道")
    contexts = {t["prompt_text"].split("用户要求：")[0] for t in pilot_faults}
    for task in faults:
        context = task["prompt_text"].split("用户要求：")[0]
        if context in contexts or score(task, {"history": expert(task)}) != 1:
            raise ValueError(f"题目上下文重复或专家回放失败 {task['id']}")
        contexts.add(context)
    if Counter(t["answer_type"] for t in charts) != {"numeric": 60, "text": 20}:
        raise ValueError("需要 60 道数字题和 20 道文字题")
    images = {Path(t["image"]).stem for t in charts + pilot_charts}
    if len(images) != 120 or any(t["source_split"] != "train" for t in charts):
        raise ValueError("图表重复或来自留出集")
    probe.load_chart_rows(CHART)
    return {"fault": faults, "chart": charts}


def classify(kind, task, groups, source):
    varied = 0
    mixed = 0
    for scores in groups:
        if len(scores) != 4 or not all(math.isfinite(s) and -1 <= s <= 1 for s in scores):
            raise ValueError(f"非法分数 {task['id']}: {scores}")
        if max(scores) > min(scores):
            varied += 1
            if max(scores) == 1:
                mixed += 1
    tier = "rejected"
    if varied >= 2:
        tier = "priority" if mixed else "partial"
    return {"id": task["id"], "kind": kind, "source": source, "tier": tier, "varied": varied,
                "mixed": mixed, "scenario": task.get("scenario"), "answer_type": task.get("answer_type"), "scores": groups}


def read_previous():
    # 重新核对旧 7 题和上轮选中题的逐组得分，不重复运行模型。
    previous, old = probe.pool()
    records = []
    legacy = {t["id"]: t["scores"] for t in load(DATA / "previous_7.jsonl")}
    if set(legacy) != {t["id"] for t in old}:
        raise ValueError("旧 7 道故障题 ID 不一致")
    for task in old:
        records.append((task, classify("fault", task, legacy[task["id"]], "legacy")))
    original = json.loads((PREVIOUS / "summary.json").read_text(encoding="utf8"))
    split = json.loads((PREVIOUS / "tool.json").read_text(encoding="utf8"))
    selected = {"tool": split["split"]["rl_train"],
                "fault": [t["id"] for t in load(PREVIOUS / "fault.jsonl")],
                "chart": [t["id"] for t in load(PREVIOUS / "chart.jsonl")]}
    n = 0
    for kind, tasks in previous.items():
        verified = []
        for task in tasks:
            n += 1
            tid = task["id"]
            if tid not in selected[kind]:
                continue
            path = PREVIOUS / "groups" / f"{n:02d}_{kind}.jsonl.progress.jsonl"
            batches = []
            for line in path.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                if row["id"] != f"{tid}:{len(batches)}" or row["kind"] != kind:
                    raise ValueError(f"旧题采样记录不匹配 {path}")
                batches.append(row["scores"])
            records.append((task, classify(kind, task, batches, "probe_88")))
            verified.append(tid)
        if verified != selected[kind] or len(verified) != original[kind]:
            raise ValueError(f"上一轮 {kind} 题目与统计不一致")
    if len(records) != original["including_previous_7"] or any(r["tier"] == "rejected" for _, r in records):
        raise ValueError("上轮分数未达到原入选门槛")
    print(f"上轮通过记录已核对 {len(records)} 道。", flush=True)
    return records


def prepare():
    if not (PREVIOUS / "summary.json").is_file():
        raise FileNotFoundError(f"请保留上轮结果目录 {PREVIOUS}，需要其中的 groups 和入选文件")
    tasks = candidates()
    old = read_previous()
    probe.load_chart_rows(PREVIOUS / "chart.jsonl")
    print("新增故障题 60、图片题 80，已检查题目和图片。", flush=True)
    return tasks, old


def write_set(folder, selected):
    folder.mkdir(parents=True, exist_ok=True)
    tools = [t["id"] for t, r in selected if r["kind"] == "tool"]
    probe.save(folder / "tool.json", [{"task_set": "expanded", "split": {"rl_train": tools}}])
    for kind in ("fault", "chart"):
        probe.save(folder / f"{kind}.jsonl", [t for t, r in selected if r["kind"] == kind])
    return {"tool": len(tools), "fault": sum(r["kind"] == "fault" for _, r in selected),
            "chart": sum(r["kind"] == "chart" for _, r in selected), "total": len(selected)}


def export(out, old, tasks, scores):
    records = list(old)
    for kind, rows in tasks.items():
        for t in rows:
            records.append((t, classify(kind, t, scores[t["id"]], "probe_140")))
    if len({r["id"] for _, r in records}) != len(records):
        raise ValueError("合并时发现重复 ID")
    selected = [(t, r) for t, r in records if r["tier"] != "rejected"]
    summary = {"previous": len(old), "new": len(selected) - len(old)}
    for tier in ("full", "priority", "partial"):
        subset = selected if tier == "full" else [(t, r) for t, r in selected if r["tier"] == tier]
        summary[tier] = write_set(out / tier, subset)
    fresh = [r for _, r in selected if r["source"] == "probe_140"]
    summary["new_faults"] = dict(Counter(r["scenario"] for r in fresh if r["kind"] == "fault"))
    summary["new_charts"] = dict(Counter(r["answer_type"] for r in fresh if r["kind"] == "chart"))
    probe.save(out / "scores.jsonl", [r for _, r in records])
    probe.save(out / "summary.json", [summary])
    # 包含训练所用的图片，按项目相对路径还原，工具题使用原项目题库。
    package = out / "grpo_dataset.tar.gz"
    tmp = package.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as archive:
        for name in ("full", "priority", "partial", "summary.json", "scores.jsonl"):
            archive.add(out / name, arcname=f"outputs/probe_140/{name}")
        for task, row in selected:
            if row["kind"] == "chart":
                archive.add(task["image"])
        archive.add(probe.SNAPSHOT)
    tmp.replace(package)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"完整入选集和优先训练集已保存到 {out}，下载 {package}", flush=True)


def run(args, tasks, old):
    if args.output.resolve().is_relative_to(PREVIOUS.resolve()):
        raise ValueError("请使用独立的第二轮输出目录")
    model_file = args.model / "adapter_model.safetensors"
    meta = PREVIOUS / "groups/01_tool.jsonl.resume.json"
    inputs = json.loads(meta.read_text(encoding="utf8"))["inputs"]
    digests = [digest for path, digest in inputs.items() if Path(path).name == model_file.name]
    if digests != [probe.file_sha256(model_file)]:
        raise ValueError("SFT 权重与第一轮不一致，请使用第一轮的 --model")
    scores = probe.sample_groups(args, tasks, [FAULT, CHART])
    export(args.output, old, tasks, scores)


if __name__ == "__main__":
    probe.main(prepare, run, "outputs/probe_140", __doc__)
