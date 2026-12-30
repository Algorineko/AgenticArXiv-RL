"""Replay every expert action through the training dispatcher and validate the frozen splits."""

import argparse
import hashlib
from collections import Counter
from expansion.generate import root, read, save, examples
from rl.grpo_reward import _dispatch_environment_tool, parse_react_action
from rl.paper_tasks import PaperEnv, TOOLS, encode, load, score


def audit(folder, tokenizer=None):
    held = {x["id"] for x in read(root / "catalog.json") if x["pool"] == "heldout"}
    assert len(held) == 400
    data = {
        key: load(folder / (key + ".jsonl"))
        for key in ["candidate", "dev", "iid", "new", "new_combo", "state", "sft"]
    }
    assert [len(x) for x in data.values()] == [900, 50, 100, 30, 40, 30, 2200]
    assert load(folder / "test.jsonl") == sum(
        [data[s] for s in ["iid", "new", "new_combo", "state"]], []
    )
    samples = load_samples(folder)
    all_tasks = {}
    contexts = set()
    tools = Counter()
    for group, rows in data.items():
        for t in rows:
            if t["id"] in all_tasks or t["prompt_text"] in contexts:
                raise ValueError("跨集重复 " + t["id"])
            contexts.add(t["prompt_text"])
            all_tasks[t["id"]] = t
            assert all((p["id"] in held) == (group == "new") for p in t["papers"])
            if group not in ("new_combo", "state"):
                assert t["category"] != "new_combo"
                assert not t["fault"] or t["fault"]["error"] != "服务暂不可用"
    scenarios = set()
    for task in all_tasks.values():
        fingerprint = encode(
            [
                task["initial"],
                [p["id"] for p in task["papers"]],
                task["steps"],
                task["cached"],
                task["fault"],
                task.get("original", task["task"]),
            ]
        )
        if fingerprint in scenarios:
            raise ValueError("语义场景重复 " + task["id"])
        scenarios.add(fingerprint)
    assert Counter(t["category"] for t in data["candidate"]) == dict(
        basic=135, chain=315, condition=270, fault=180
    )
    env = PaperEnv(all_tasks)
    largest = 0
    longest = []
    for tid, t in all_tasks.items():
        env.reset(tid)
        history = []
        replay = ""
        for row in examples(t):
            response = row["messages"][-1]["content"]
            kind, action = parse_react_action(response)
            replay += response
            if kind == "finish":
                history.append(
                    dict(action="FINISH", thought=response.split("\nAction:")[0])
                )
                continue
            assert kind == "call", tid
            observation = str(
                _dispatch_environment_tool(env, action["name"], action["args"])
            )
            history.append(dict(action=encode(action), observation=observation))
            replay += "\nObservation: " + observation[:1000] + "\nThought:"
            if tid.startswith(("candidate-", "sft-")):
                tools[action["name"]] += 1
        if score(t, dict(history=history)) != 1:
            raise ValueError(tid)
        if tid.startswith("candidate-"):
            length = (
                len(tokenizer.encode(replay, add_special_tokens=False))
                if tokenizer
                else len(replay)
            )
            longest.append((length, tid))
            largest = max(largest, length)
    candidate_ids = {t["id"] for t in data["candidate"]}
    if (folder / "selected.jsonl").exists():
        chosen = load(folder / "selected.jsonl")
        assert len(chosen) == 300
        assert {t["id"] for t in chosen} <= candidate_ids
        assert all(all_tasks[t["id"]] == t for t in chosen)
        assert Counter(t["category"] for t in chosen) == dict(
            basic=45, chain=105, condition=90, fault=60
        )
    assert set(tools) == set(TOOLS), tools
    assert max(len(t["steps"]) + 1 for t in all_tasks.values()) <= 9
    assert (
        len(samples) == 5000 and len({encode(s["messages"]) for s in samples}) == 5000
    )
    for s in samples:
        t = all_tasks[s["source_task_id"]]
        if (
            not t["id"].startswith("sft-")
            or s != list(examples(t))[s["trajectory_step"]]
        ):
            raise ValueError(s["source_task_id"])
    print(
        "replay",
        len(all_tasks),
        "tools",
        tools,
        "longest",
        largest,
        "tokens" if tokenizer else "chars",
    )
    if tokenizer and largest > 2048:
        raise ValueError("增加 GRPO 和评测的生成长度")
    save(
        folder / "long.jsonl",
        [all_tasks[tid] for _, tid in sorted(longest, reverse=True)[:8]],
    )


def load_samples(folder):
    import json

    file = folder / "expert.jsonl"
    manifest = read(folder / "expert.jsonl.manifest.json")
    assert manifest["output_sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    return [json.loads(x) for x in file.read_text(encoding="utf8").splitlines()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--v2",action="store_true")
    options = parser.parse_args()
    tok = None
    if options.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(options.tokenizer)
    audit(root / ("release_v2" if options.v2 else "preview" if options.partial else "release"), tok)
