"""Model-assisted wording with protected parameters and deterministic validation."""

import json
import random
import re
from expansion.enrich import generate, root


# Keep the action order and constraints intact. The API supplies natural request wrappers.
def variants():
    cache = root / "wording.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf8"))
    prefixes = [
        "麻烦你",
        "帮我",
        "请帮我",
        "能不能帮我",
        "请",
        "劳烦你",
        "我想让你",
        "请你",
        "能帮我",
        "能否帮忙",
        "麻烦帮我",
        "帮忙",
    ]
    ends = ["", "。", "，谢谢", "，多谢", "可以吗？", "好吗？", "，辛苦了"]
    prompt = "用中文写出12种“请帮我下载第一篇论文”的礼貌说法，每行一条。必须原样包含“下载第一篇论文”。例如：麻烦你下载第一篇论文，谢谢。"
    text = generate(prompt)
    (root / "wording.raw.txt").write_text(text, encoding="utf8")
    accepted = []
    for line in text.splitlines():
        item = re.sub(r"^[-*\d.、)\s]+", "", line).strip(' “”。"')
        if item.count("下载第一篇论文") != 1:
            continue
        left, right = item.split("下载第一篇论文")
        if left in prefixes and right in ends:
            pattern = left + "{任务}" + right
            if pattern not in accepted:
                accepted.append(pattern)
    if not accepted:
        raise ValueError("改写校验失败，查看 wording.raw.txt")
    cache.write_text(json.dumps(accepted, ensure_ascii=False), encoding="utf8")
    return accepted


def rewrite(splits):
    forms = variants()
    rng = random.Random(723)
    for split, tasks in splits.items():
        for t in tasks:
            old = t["task"]
            new = rng.choice(forms).replace("{任务}", old.removeprefix("请"))
            if old.removeprefix("请") not in new:
                raise ValueError(t["id"])
            t["original"] = old
            t["task"] = new
            t["prompt_text"] = t["prompt_text"][: -len(old)] + new
    for split, rows in splits.items():
        for t in rows:
            if t["prompt_text"].count(t["task"]) < 1:
                raise ValueError(t["id"])
