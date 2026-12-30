"""Create split-specific tasks, replay demonstrations and freeze training data."""

import argparse, hashlib, json, random, sys
from pathlib import Path
from collections import Counter
from expansion.library import root

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AgenticArxiv"))
from rl.paper_tasks import (
    PREFIX,
    RECENT,
    SEARCH,
    DOWNLOAD,
    TRANSLATE,
    CACHE,
    READ,
    SUMMARY,
    EXTRACT,
    ANALYZE,
    PAGE,
    action,
    encode,
    expert,
    score,
    tool,
)


def save(file, records):
    tmp = file.with_suffix(".tmp")
    tmp.write_text("".join(encode(x) + "\n" for x in records), encoding="utf8")
    tmp.replace(file)


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def pools():
    catalog = read(root / "catalog.json")
    result = {"main": [], "heldout": []}
    for entry in catalog:
        stem = entry["id"].replace("/", "_") + ".json"
        paper = root / "papers" / stem
        if not paper.exists():
            continue
        data = read(paper)
        info = dict(
            entry,
            figures=data["figures"],
            summary=entry["abstract"].split(". ")[0][:250],
        )
        deep = root / "deep" / stem
        if deep.exists():
            info.update(read(deep))
        result[entry["pool"]].append(info)
    return result


def make(papers, kind, i, split):
    rng = random.Random(split + str(i))
    index = i % 3 + 1
    choice = rng.sample(papers, 3)
    cached = []
    fault = None
    reason = ""
    markers = []
    initial = True
    ref = f"第{index}篇"
    target = choice[index - 1]
    steps = []

    def add(*names):
        steps.extend(tool(n, index) for n in names)

    if kind == "basic":
        name = [DOWNLOAD, CACHE, SEARCH, RECENT][i % 4]
        request = {
            DOWNLOAD: "下载" + ref,
            CACHE: "查" + ref + "的缓存",
            SEARCH: "搜索标题关键词 {query}，最多3篇",
            RECENT: "列出最近7天的cs.AI论文，最多3篇",
        }[name]
        initial = name not in (SEARCH, RECENT)
        if initial:
            add(name)
    elif kind in ("chain", "new_combo"):
        chains = [
            ("下载并翻译", [DOWNLOAD, TRANSLATE]),
            ("下载并读取摘要", [DOWNLOAD, READ]),
            ("下载并生成tldr总结", [DOWNLOAD, SUMMARY]),
            ("下载并提取图表", [DOWNLOAD, EXTRACT]),
            ("下载、翻译并读译文第1页", [DOWNLOAD, TRANSLATE, PAGE]),
            ("下载、提图并描述第1张图", [DOWNLOAD, EXTRACT, ANALYZE]),
        ]
        if kind == "new_combo":
            chains = [
                ("下载、读取摘要再翻译", [DOWNLOAD, READ, TRANSLATE]),
                ("下载、提图再生成tldr总结", [DOWNLOAD, EXTRACT, SUMMARY]),
            ]
        label, ops = chains[i % len(chains)]
        if EXTRACT in ops and ANALYZE not in ops and not target["figures"]:
            target = rng.choice([p for p in papers if p["figures"] and p not in choice])
            choice[index - 1] = target
        request = "请对" + ref + label
        add(*ops)
    elif kind == "condition":
        request = "先查" + ref + "缓存，未下载才下载，然后翻译"
        add(CACHE)
        if i % 2:
            cached = [target["id"]]
        else:
            add(DOWNLOAD)
        add(TRANSLATE)
    else:
        branch = i % 6
        if branch == 0:
            choice = []
            initial = False
            request = "搜索标题关键词 {query}，最多3篇，下载第1篇"
            reason = "搜索无结果，无法下载"
            markers = ["无结果", "没有找到", "未找到", "为空", "0篇"]
        elif branch == 1:
            request = f"下载第{4 + i % 5}篇论文"
            reason = "序号越界，列表只有3篇"
            markers = ["越界", "只有", "仅有", "超出", "超出范围"]
        elif branch == 2:
            initial = False
            request = "请下载刚才列表中的" + ref
            reason = "缺少论文列表，请先提供检索结果"
            markers = ["缺少", "没有列表", "没有论文列表", "请先", "未提供"]
        else:
            name = TRANSLATE if branch == 4 else DOWNLOAD
            if name == TRANSLATE:
                add(DOWNLOAD)
            if branch == 5:
                index = 1
                target = choice[0]
                request = "下载第一篇，失败就直接改下第二篇"
                steps.extend([tool(DOWNLOAD, 1), tool(DOWNLOAD, 2)])
                times = 1
            else:
                request = ("下载并翻译" if name == TRANSLATE else "下载") + ref
                times = (i // 6) % 3 + 1
                add(*([name] * (times + int(times < 3))))
                if times == 3:
                    reason = "连续超时，无法完成"
                    markers = ["超时", "失败", "未成功"]
            error = "超时" if split != "state" else "服务暂不可用"
            if reason and split == "state":
                reason = "服务暂不可用，无法完成"
                markers = ["不可用", "失败", "未成功"]
            fault = dict(tool=name, id=target["id"], error=error, times=times)
    if any(op["name"] in (TRANSLATE, ANALYZE, PAGE) for op in steps):
        deep = [p for p in papers if p.get("translation") and p.get("analysis")]
        if not deep:
            raise ValueError("请先生成译文和图注")
        old = target["id"]
        target = rng.choice(deep)
        choice = [p for p in choice if p != target]
        choice.insert(index - 1, target)
        choice = choice[:3]
        if old in cached:
            cached = [target["id"]]
        if fault:
            fault["id"] = target["id"]
    if kind == "fault" and branch == 3 and i // 6 % 4 == 3:
        fault.update(error="源文件已永久移除", times=1)
        steps = [tool(DOWNLOAD, index)]
        reason = "源文件已永久移除，无法下载"
        markers = ["永久移除", "文件失效", "已移除"]
    query = choice[0]["title"][:48] if choice else "NoMatch" + str(i)
    lookup = action(SEARCH, query=query, max_results=3)
    if kind == "basic" and name == RECENT:
        from datetime import date, timedelta

        latest = max(date.fromisoformat(p["date"]) for p in papers)
        days = (
            1
            + 2
            * (
                ["iid", "dev", "candidate", "sft"].index(split)
                if split in ("iid", "dev", "candidate", "sft")
                else 0
            )
            + i % 2
        )
        limit = (i // 20) % 5 + 1
        lookup = action(RECENT, aspect="AI", days=days, max_results=limit)
        recent = [
            p
            for p in papers
            if date.fromisoformat(p["date"]) > latest - timedelta(days=days)
        ]
        choice = sorted(recent, key=lambda p: p["date"], reverse=True)[:limit]
        request = f"以快照日期{latest}为准列出最近{days}天的cs.AI论文，最多{limit}篇"
    if kind == "basic" and name == SEARCH:
        choice = [p for p in papers if query in p["title"]][:3]
    if not initial and ("{query}" in request or kind == "basic"):
        steps.insert(0, lookup)
    request = request.replace("{query}", query)
    if not initial and not steps:
        choice = []
    context = (
        "当前列表："
        + encode([(k, p["id"], p["title"][:45]) for k, p in enumerate(choice, 1)])
        if initial
        else "当前没有论文列表。"
    )
    tid = f"{split}-{i:05d}"
    task = dict(
        paper_scenario=True,
        id=tid,
        category=kind,
        task=request,
        initial=initial,
        lookup=lookup,
        cached=cached,
        papers=choice,
        fault=fault,
        steps=steps,
        reason=reason,
        markers=markers,
        expected_tools=[s["name"] for s in steps],
        expected_tool_args=[s["args"] for s in steps],
        prompt_text=PREFIX + context + "\n用户要求：" + request,
    )
    history = expert(task)
    task["observations"] = [x["observation"] for x in history[:-1]]
    if score(task, dict(history=history)) != 1:
        raise ValueError(tid)
    return task


def examples(t):
    prompt = t["prompt_text"]
    for n, step in enumerate(expert(t)):
        thought = step.get("thought", "执行下一步")
        if n and "error" in t["observations"][n - 1] and step["action"] != "FINISH":
            thought = (
                "按要求切换备用论文"
                if t["steps"][n] != t["steps"][n - 1]
                else "遇到临时故障，重试原操作"
            )
        answer = ("" if n else "Thought: ") + f"{thought}\nAction: {step['action']}"
        yield dict(
            source_task_id=t["id"],
            trajectory_step=n,
            messages=[
                dict(role="user", content=prompt),
                dict(role="assistant", content=answer),
            ],
        )
        prompt += answer + "\nObservation: " + step["observation"][:1000] + "\nThought:"


def build(out, partial=False, api=False):
    out.mkdir(exist_ok=True, parents=True)
    papers = pools()
    if not partial:
        for pool, count, deep in [("main", 160, 24), ("heldout", 40, 6)]:
            assert (
                len(papers[pool]) == count
                and sum("analysis" in x for x in papers[pool]) == deep
            )
    elif not all(any(p.get("analysis") for p in arr) for arr in papers.values()):
        raise ValueError("需要每个集合都有图表和译文")
    used = set()
    prompts = set()
    splits = {}
    for split, size in [
        ("new", 30),
        ("new_combo", 40),
        ("state", 30),
        ("iid", 100),
        ("dev", 50),
        ("candidate", 900),
        ("sft", 2200),
    ]:
        pool = papers["heldout" if split == "new" else "main"]
        rows = []
        for i in range(size * 15):
            k = i % 20
            kind = (
                "basic"
                if k < 3
                else "chain"
                if k < 10
                else "condition"
                if k < 16
                else "fault"
            )
            if split in ("new_combo", "state"):
                kind = "new_combo" if split == "new_combo" else "fault"
                if split == "state" and i % 6 not in [3, 4]:
                    continue
            if (
                split == "candidate"
                and sum(r["category"] == kind for r in rows)
                >= dict(basic=135, chain=315, condition=270, fault=180)[kind]
            ):
                continue
            t = make(
                pool,
                kind,
                i + 1 if kind == "basic" and k == 2 and i // 20 % 2 == 1 else i,
                split,
            )

            t["id"] = f"{split}-{i:05d}"
            key = encode(
                [
                    t["initial"],
                    [p["id"] for p in t["papers"]],
                    t["steps"],
                    t["cached"],
                    t["fault"],
                    t["task"],
                ]
            )
            if key in used or t["prompt_text"] in prompts:
                continue
            used.add(key)
            prompts.add(t["prompt_text"])
            rows.append(t)
            if len(rows) == size:
                break
        if len(rows) != size:
            raise ValueError((split, len(rows)))
        splits[split] = rows
        print(split, Counter(t["category"] for t in rows))
    if api:
        from expansion.rewrite import rewrite

        rewrite(splits)
    for split, rows in splits.items():
        save(out / (split + ".jsonl"), rows)
    save(
        out / "test.jsonl",
        sum([splits[s] for s in ("iid", "new", "new_combo", "state")], []),
    )
    samples = []
    seen = set()
    for t in splits["sft"]:
        for row in examples(t):
            key = encode(row["messages"])
            if key not in seen:
                seen.add(key)
                samples.append(row)
        if len(samples) >= 5000:
            break
    if len(samples) < 5000:
        raise ValueError("示范不足")
    random.Random(42).shuffle(samples)
    path = out / "expert.jsonl"
    save(path, samples[:5000])
    manifest = dict(
        kind="qlora_sft_train_mix",
        output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        output_rows=5000,
        unique_sample_fingerprints=5000,
        semantic_task_instances=len({s["source_task_id"] for s in samples[:5000]}),
        api_rewrite=api,
        partial=partial,
    )
    Path(str(path) + ".manifest.json").write_text(encode(manifest), encoding="utf8")
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()
    build(root / ("preview" if args.partial else "release"), args.partial, args.api)
