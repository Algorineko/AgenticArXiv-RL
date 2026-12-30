"""GPU batched local translation and caption interpretation. Save by paper for restart."""

import json, os, re
from expansion.enrich import root, local


def batch(prompts, limit):
    tok, model = local()
    tok.padding_side = "left"
    texts = [
        tok.apply_chat_template(
            [dict(role="user", content=p)],
            enable_thinking=False,
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        model.device
    )
    y = model.generate(
        **x, max_new_tokens=limit, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return tok.batch_decode(y[:, x.input_ids.size(1) :], skip_special_tokens=True)


def main():
    dest = root / "deep"
    dest.mkdir(exist_ok=True)
    needs = {"main": 24, "heldout": 6}
    existing = {
        json.loads(f.read_text(encoding="utf8"))["id"] for f in dest.glob("*.json")
    }
    for paper in json.loads((root / "catalog.json").read_text(encoding="utf8")):
        if paper["id"] in existing:
            needs[paper["pool"]] -= 1
    if min(needs.values()) < 0:
        raise ValueError(needs)
    rejected = set()
    for log in (root / "batch.log", root / "retry.log", root / "more.log"):
        if log.exists():
            rejected.update(
                re.findall(
                    r"需重做 (\S+)", log.read_text(encoding="utf8", errors="ignore")
                )
            )
    items = []
    for p in json.loads((root / "catalog.json").read_text(encoding="utf8")):
        pool = p["pool"]
        name = p["id"].replace("/", "_") + ".json"
        path = root / "papers" / name
        if p["id"] in rejected or needs[pool] == 0 or not path.exists():
            continue
        if (dest / name).exists():
            continue
        doc = json.loads(path.read_text(encoding="utf8"))
        match = re.search(
            r"(?im)^(?:fig\.?|figure)\s*1[.: ]+(.{10,500})", " ".join(doc["pages"])
        )
        if doc["figures"] and match and len(doc["pages"][0]) > 700:
            items.append((dest / name, p["id"], doc["pages"][0], match[1], pool))
            needs[pool] -= 1
    items.sort(key=lambda a: len(a[2]))
    for n in range(0, len(items), 6):
        chunk = items[n : n + 6]
        captions = batch(
            [
                "把这段论文图1的图注概括为一句中文。只给出简短的中文描述。\n" + i[3]
                for i in chunk
            ],
            110,
        )
        pages = batch(
            [
                "请将论文第一页逐段翻译成中文，保留术语和数字。只输出译文。\n" + i[2]
                for i in chunk
            ],
            1550,
        )
        for (target, pid, page, caption, pool), trans, analysis in zip(
            chunk, pages, captions
        ):
            if not all(re.search("[一-鿿]", s) for s in (trans, analysis)):
                print("需重做", pid, flush=True)
                continue
            target.write_text(
                json.dumps(
                    dict(
                        id=pid,
                        translation=trans.strip(),
                        analysis=analysis.strip(),
                        caption=caption,
                        method="caption",
                        model=os.environ["LOCAL_QWEN"],
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf8",
            )
            print(pid, pool, len(trans), len(analysis), flush=True)
    counts = {"main": 0, "heldout": 0}
    for paper in json.loads((root / "catalog.json").read_text(encoding="utf8")):
        if (dest / (paper["id"].replace("/", "_") + ".json")).exists():
            counts[paper["pool"]] += 1
    print(counts)
    if counts != {"main": 24, "heldout": 6}:
        raise ValueError("译文或图注不全，请补录")


if __name__ == "__main__":
    main()
