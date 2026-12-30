"""Summarize the completed portion of the fixed test set without estimating unfinished questions."""

import json
from pathlib import Path


def summary(folder):
    rows = [
        json.loads(row)
        for row in (folder / "base.jsonl").read_text(encoding="utf8").splitlines()
        if row.strip()
    ]
    expected = [
        json.loads(row)
        for row in (folder / "test.jsonl").read_text(encoding="utf8").splitlines()
    ]
    if len(rows) > len(expected) or any(
        t["id"] != r["id"] for t, r in zip(expected, rows)
    ):
        raise ValueError("基座题序与数据集不匹配")
    lines = [
        f"# 基座评测 {rows[0].get('checkpoint', '') if rows else ''}",
        "",
        f"已记录 {len(rows)}/{len(expected)} 题。按固定题目顺序生成，每题只取一次。",
        "",
        "|题组|已测|总计|严格通过|",
        "|---|---:|---:|---:|",
    ]
    for split, label in [
        ("iid", "同分布"),
        ("new", "新论文"),
        ("new_combo", "新工具组合"),
        ("state", "新环境状态"),
    ]:
        completed = [t for t in rows if t["id"].startswith(split + "-")]
        count = sum(t["id"].startswith(split + "-") for t in expected)
        hits = sum(t["success"] for t in completed)
        lines.append(f"|{label}|{len(completed)}|{count}|{hits}|")
    lines += [
        "",
        "## 逐题记录",
        "",
        "|题号|请求|成功|调用次数|Token|",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        request = r["task"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"|{r['id']}|{request}|{r['success']}|{r['calls']}|{r['tokens']}|")
    tmp = folder / "base-progress.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf8")
    tmp.replace(folder / "base-progress.md")


if __name__ == "__main__":
    summary(Path("local_run/release"))
