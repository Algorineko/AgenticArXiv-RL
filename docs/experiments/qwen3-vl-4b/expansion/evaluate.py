"""Evaluate checkpoints and collect grouped samples for GRPO eligibility."""

import argparse
import os
import json
import random
from pathlib import Path
from collections import defaultdict
from expansion.generate import root, save
from rl.grpo_reward import parse_react_action, _thought_of
from rl.paper_tasks import PaperEnv, encode, load, score
from benchmark.metrics import extract_metrics

QUOTA = dict(basic=45, chain=105, condition=90, fault=60)


def select(tasks, probe, output):
    by_id = {t["id"]: t for t in tasks}
    groups = defaultdict(list)
    seen = set()
    for row in probe:
        if (row["id"], row["group"]) in seen:
            raise ValueError("重复采样组")
        seen.add((row["id"], row["group"]))
        if row["id"] not in by_id or len(row["scores"]) != 4:
            raise ValueError(row["id"])
        groups[row["id"]].append(row["scores"])
    choices = defaultdict(list)
    for tid, batches in groups.items():
        if sum(max(scores) > min(scores) for scores in batches) >= 2:
            choices[by_id[tid]["category"]].append(by_id[tid])
    picked = []
    rng = random.Random(43)
    for category, n in QUOTA.items():
        if len(choices[category]) < n:
            raise ValueError(
                f"{category}: {len(choices[category])}/{n}，请增加候选题并继续筛选"
            )
        # Round-robin within each quota to prevent a frequent route dominating.
        buckets = defaultdict(list)
        for task in choices[category]:
            signature = tuple(task["expected_tools"])
            buckets[signature].append(task)
        for items in buckets.values():
            rng.shuffle(items)
        routes = list(buckets)
        rng.shuffle(routes)
        for _ in range(n):
            route = routes.pop(0)
            picked.append(buckets[route].pop())
            if buckets[route]:
                routes.append(route)
    rng.shuffle(picked)
    save(output, picked)


def rollout(task, env, model, tok, sample, max_turns=9, budget=2048):
    import torch

    env.reset(task["id"])
    prompt = tok.apply_chat_template(
        [dict(role="user", content=task["prompt_text"])],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    ids = prompt if isinstance(prompt, torch.Tensor) else prompt["input_ids"]
    ids = ids.to(model.device)
    history = []
    generated = 0
    used = 0
    start = ids.shape[-1]
    for _ in range(max_turns):
        if used >= budget:
            break
        output = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=sample,
            temperature=1.0 if sample else None,
            top_p=1.0 if sample else None,
            top_k=0 if sample else None,
            max_new_tokens=budget - used,
            pad_token_id=tok.eos_token_id,
            stop_strings=["Observation:"],
            tokenizer=tok,
        )
        tokens = output[0, ids.shape[-1] :]
        generated += len(tokens)
        used += len(tokens)
        raw = tok.decode(tokens, skip_special_tokens=True).split("Observation:")[0]
        kind, act = parse_react_action(raw)
        thought = _thought_of(raw)
        if kind != "call":
            history.append(
                dict(
                    thought=thought,
                    action="FINISH" if kind == "finish" else "PARSE_ERROR",
                    observation="",
                    raw=raw,
                )
            )
            break
        try:
            obs = str(env.execute(act["name"], **act["args"]))
        except (TypeError, ValueError) as err:
            obs = "工具执行失败: " + str(err)
        history.append(
            dict(thought=thought, action=encode(act), observation=obs, raw=raw)
        )
        suffix = tok(
            raw + "\nObservation: " + obs[:1000] + "\nThought:",
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(model.device)
        ids = torch.cat([ids, suffix], dim=-1)
        used = ids.shape[-1] - start
    result = dict(history=history, token_usage=dict(total_tokens=generated + start))
    return result


def report(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ["base", "sft", "grpo"]
    sets = [load(folder / (m + ".jsonl")) for m in models]
    assert len(sets[0]) == 200 and all(
        [r["id"] for r in s] == [r["id"] for r in sets[0]] for s in sets
    )
    metrics = [
        "success",
        "tools",
        "args",
        "chain",
        "condition",
        "fault",
        "false_finish",
        "calls",
        "tokens",
    ]
    lines = ["# AgenticArXiv-RL", "", "|Metric|Base|SFT|GRPO|", "|---|---:|---:|---:|"]
    manifest = Path("data/mock_arxiv_snapshot.json.manifest.json")
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf8")).get("translation") == "simulated":
        lines[1:1] = ["", "论文 benchmark 的译文页为模拟内容，结果仅用于工具调用和参数评测。", ""]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    for ax, key in zip(axes.flat, metrics):
        values = []
        for group in sets:
            data = [r[key] for r in group if r[key] is not None]
            values.append(round(sum(data) / len(data), 4) if data else None)
        lines.append("|" + key + "|" + "|".join(map(str, values)) + "|")
        ax.bar(
            models, [v or 0 for v in values], color=["#52657a", "#15847a", "#e49a44"]
        )
        ax.set_title(key)
    fig.savefig(folder / "metrics.png", dpi=160)
    lines.extend(["", "![metrics](metrics.png)", ""])
    for split in ["iid", "new", "new_combo", "state"]:
        lines.append("### " + split + "\n")
        for m, rows in zip(models, sets):
            hits = [r["success"] for r in rows if r["id"].startswith(split + "-")]
            lines.append(f"- {m} {sum(hits)}/{len(hits)}")
        lines.append("")
    lines.append("## SFT → GRPO\n")
    for old, new in zip(*sets[1:]):
        if old["success"] != new["success"]:
            lines.append(
                f"- {new['id']} {old['success']} → {new['success']} {new['task']}"
            )
    if (folder / "chart_test_base.json").is_file():
        lines.extend(["## ChartQA subset", "",
                      "|Split|Stage|Group|N|Accuracy|Blank|Gap|Exact|",
                      "|---|---|---|---:|---:|---:|---:|---:|"])
        for split in ("val", "test"):
            for stage in models:
                path = folder / f"chart_{split}_{stage}.json"
                summary = json.loads(path.read_text(encoding="utf8"))["summary"]
                for group, values in summary.items():
                    scores = "|".join(f"{values[k]:.2%}" for k in
                                      ("correct", "blank_correct", "gap", "exact"))
                    lines.append(f"|{split}|{stage}|{group}|{values['n']}|{scores}|")
    (folder / "report.md").write_text("\n".join(lines), encoding="utf8")


def evaluate(t, res):
    history = res["history"]
    completed = score(t, res) == 1
    metrics = extract_metrics(t, res, "offline", 0)
    return dict(
        id=t["id"],
        task=t["task"],
        pool=t["category"],
        success=int(completed),
        tools=int(metrics.tool_call_accurate),
        args=metrics.arg_score if t["steps"] else None,
        false_finish=int(
            bool(history and history[-1]["action"] == "FINISH" and not completed)
        ),
        calls=sum(h["action"] not in ("FINISH", "PARSE_ERROR") for h in history),
        tokens=res["token_usage"]["total_tokens"],
        history=history,
        **{
            key: int(completed) if t["category"] == key else None
            for key in ("chain", "condition", "fault")
        },
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["probe", "base", "sft", "grpo", "report", "dev"]
    )
    parser.add_argument("--model")
    parser.add_argument("--base-model", help="Local base model for a relocated adapter")
    parser.add_argument("--repeat-eval", action="store_true")
    parser.add_argument("--device", choices=["cpu","cuda","auto"], default="auto")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--data", type=Path, default=root / "release")
    args = parser.parse_args()
    folder = args.data
    if args.stage == "report":
        return report(folder)
    if not args.model or args.limit < 0:
        parser.error("provide --model and a non-negative --limit")
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, AutoConfig, set_seed
    from peft import PeftConfig, PeftModel
    import torch

    set_seed(43)
    probe = args.stage == "probe"
    name = "candidate" if probe else "dev" if args.stage == "dev" else "test"
    tasks = load(folder / (name + ".jsonl"))
    if args.limit:
        tasks = tasks[:args.limit]
    env = PaperEnv({t["id"]: t for t in tasks})
    adapter = Path(args.model) / "adapter_config.json"
    base = args.model
    if adapter.exists():
        base = args.base_model or PeftConfig.from_pretrained(args.model).base_model_name_or_path
    config = AutoConfig.from_pretrained(base)
    vlm = getattr(config, "model_type", "").startswith("qwen3_vl")
    tok = AutoTokenizer.from_pretrained(base)
    model_cls = AutoModelForImageTextToText if vlm else AutoModelForCausalLM
    model = model_cls.from_pretrained(base, torch_dtype=torch.bfloat16, device_map=args.device if args.device == "auto" else None)
    if args.device != "auto":
        model = model.to(args.device)
    if adapter.exists():
        model = PeftModel.from_pretrained(model, args.model)
    model.eval()
    # dev.jsonl is the input task pool. Keep its predictions separate.
    output_name = "dev_results" if args.stage == "dev" else args.stage
    dest = folder / (output_name + ("_repeat" if args.repeat_eval else "") + ".jsonl")
    previous = []
    if probe and (folder / "selected.jsonl").exists():
        raise ValueError("已有筛选结果，请将新模型置于另一份数据目录")
    if dest.is_file() and dest.stat().st_size:
        with dest.open("rb+") as stream:
            content = stream.read()
            if not content.endswith(b"\n"):
                tail = content.rsplit(b"\n",1)[-1]
                try:
                    json.loads(tail)
                except (ValueError, UnicodeError):
                    stream.truncate(len(content)-len(tail))
                else:
                    stream.write(b"\n")
    samples = defaultdict(list)
    if probe and dest.exists():
        for line in dest.read_text(encoding="utf8").splitlines():
            entry = json.loads(line)
            if (
                entry["id"] not in env.tasks
                or entry["checkpoint"] != args.model
                or len(samples[entry["id"]]) != entry["group"]
            ):
                raise ValueError("候选题、模型或分组顺序已更改")
            samples[entry["id"]].append(entry["scores"])
    if dest.exists() and dest.stat().st_size and not probe:
        previous = load(dest)
        if len(previous) > len(tasks) or any(
            t["id"] != r["id"]
            or t["task"] != r["task"]
            or r.get("checkpoint") != args.model
            for t, r in zip(tasks, previous)
        ):
            raise ValueError("已有记录属于其他评测，请指定新的数据目录")
    with dest.open("a" if previous or samples else "w", encoding="utf8") as f:
        for t in tasks[len(previous) :]:
            if probe:
                groups = samples[t["id"]]
                informative = sum(int(max(values) > min(values)) for values in groups)
                if informative >= 2:
                    continue
                for group in range(len(groups), 8):
                    set_seed(43 + int(t["id"].split("-")[-1]) * 8 + group)
                    scores = [
                        score(t, rollout(t, env, model, tok, True)) for _ in range(4)
                    ]
                    f.write(
                        encode(
                            dict(
                                id=t["id"],
                                checkpoint=args.model,
                                group=group,
                                scores=scores,
                            )
                        )
                        + "\n"
                    )
                    f.flush()
                    informative += int(max(scores) > min(scores))
                    if informative >= 2:
                        break
            else:
                row = evaluate(t, rollout(t, env, model, tok, False))
                row["checkpoint"] = args.model
                f.write(encode(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if args.stage == "base" and not args.repeat_eval:
                from expansion.progress import summary

                summary(folder)
    if probe:
        select(
            tasks,
            [json.loads(x) for x in dest.read_text(encoding="utf8").splitlines()],
            folder / "selected.jsonl",
        )


if __name__ == "__main__":
    run()
