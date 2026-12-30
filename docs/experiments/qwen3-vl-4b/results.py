"""Recompute the three evaluation tables from compact per-task flags."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name: str, size: int, repeats: int = 1) -> dict:
    """Require complete, paired runs and binary flags."""
    groups = {}
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.pop("stage"), int(row.pop("run", 1))
            tid = row.pop("id")
            group = groups.setdefault(key, {})
            if not tid or tid in group or any(v not in ("0", "1", "") for v in row.values()):
                raise ValueError((name, key, tid))
            group[tid] = row
    expected = {(stage, i+1) for stage in ("base", "sft", "grpo") for i in range(repeats)}
    ids = set(groups["base", 1])
    if set(groups) != expected or len(ids) != size or any(set(g) != ids for g in groups.values()):
        raise ValueError(f"Unpaired or incomplete data in {name}")
    return groups


def rate(rows: list, field: str) -> str:
    """Count correct answers on the applicable subset."""
    values = [int(item[field]) for item in rows if item[field] != ""]
    return f"{sum(values)}/{len(values)} ({sum(values)/len(values):.2%})"


def selected_prompts() -> dict[str, str]:
    """Recover the 62 accepted IDs from the available screening records."""
    accepted = {}
    seen = set()
    sources = Counter()
    with (ROOT / "screening.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            tid = row["id"]
            groups = row["scores"]
            if tid in seen or not 2 <= len(groups) <= 8:
                raise ValueError(tid)
            seen.add(tid)
            sources[row["source"]] += 1
            varied = 0
            perfect = False
            for scores in groups:
                if len(scores) != 4 or not all(-1 <= v <= 1 for v in scores):
                    raise ValueError(tid)
                if max(scores) > min(scores):
                    varied += 1
                    perfect |= max(scores) == 1
            tier = "rejected"
            if varied >= 2:
                tier = "priority" if perfect else "partial"
                accepted[tid] = row["kind"]
            if row["tier"] != tier:
                raise ValueError(f"Wrong tier for {tid}")
    if sources != {"legacy": 7, "probe_88": 88, "probe_140": 140}:
        raise ValueError("Incomplete screening records")
    return accepted


def audit_groups() -> set[str]:
    """Check group rewards and recover the training IDs without model weights."""
    with (ROOT / "groups.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_kind = {"tool": 21, "fault": 18, "chart": 23}
    prompts = {}
    epochs = []
    if len(rows) != 186:
        raise ValueError("Expected 186 groups")
    for i, row in enumerate(rows):
        epoch = i // 62 + 1
        if int(row["epoch"]) != epoch or int(row["step"]) != i // 2 + 1:
            raise ValueError(f"Unexpected schedule at group {i + 1}")
        if i % 62 == 0:
            epochs.append({"epoch": epoch, "groups": 62, "varied": 0})
        rewards = [float(row[f"r{j}"]) for j in range(1, 5)]
        if not all(math.isfinite(v) for v in rewards):
            raise ValueError(row["id"])
        varied = int(max(rewards) > min(rewards))
        epochs[-1]["varied"] += varied
        tid, kind = row["id"], row["kind"]
        if not tid or prompts.setdefault(tid, kind) != kind:
            raise ValueError(tid)
    if Counter(prompts.values()) != by_kind or prompts != selected_prompts():
        raise ValueError("Unexpected task mix")
    for start in range(0, len(rows), 62):
        if {r["id"] for r in rows[start:start + 62]} != set(prompts):
            raise ValueError("Repeated or missing task in epoch")
    summary = json.loads((ROOT / "training_summary.json").read_text())
    if summary["steps"] != 93 or summary["samples"] != 744 or summary["epochs"] != epochs:
        raise ValueError("Unexpected training schedule")
    return {tid for tid, kind in prompts.items() if kind == "tool"}


def main() -> None:
    """Print stage results and separate the training overlap."""
    tools = load("tools.csv", 200)
    charts = load("charts.csv", 400)
    expanded = load("expanded.csv", 86, 2)
    trained = audit_groups()
    for key, tasks in tools.items():
        rows = list(tasks.values())
        print(key[0], "success", rate(rows, "success"), "fault", rate(rows, "fault"),
              "false finish", rate(rows, "false_finish"),
              "ChartQA", rate(list(charts[key].values()), "correct"))
    for key, tasks in sorted(expanded.items()):
        subset = [row for row in tasks.values() if row["grpo_overlap"] == "0"]
        if {tid for tid, row in tasks.items() if row["grpo_overlap"] == "1"} != trained or len(subset) != 65:
            raise ValueError("Expected 21 overlapping task IDs")
        print(*key, "expanded", rate(list(tasks.values()), "strict"),
              "excluding GRPO tool IDs", rate(subset, "strict"))


if __name__ == "__main__":
    main()
