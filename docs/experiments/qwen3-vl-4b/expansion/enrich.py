"""Cache translations of page 1 and descriptions of the first caption via compatible API or local Qwen."""

import json, re, os, sys
from pathlib import Path
from functools import lru_cache
import requests

root = Path("local_run")


@lru_cache(maxsize=1)
def local():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = os.environ["LOCAL_QWEN"]
    return AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(
        path, device_map="auto", dtype="auto", max_memory={0: "5GiB", "cpu": "9GiB"}
    )


def generate(prompt):
    messages = [dict(role="user", content=prompt)]
    if os.getenv("CHAT_URL"):
        response = requests.post(
            os.environ["CHAT_URL"],
            headers={"Authorization": "Bearer " + os.getenv("CHAT_KEY", "")},
            json=dict(
                model=os.environ["CHAT_MODEL"],
                messages=messages,
                temperature=0.2,
                max_tokens=1500,
            ),
            timeout=160,
        )
        response.raise_for_status()
        return (
            response.json()["choices"][0]["message"]["content"]
            .split("</think>")[-1]
            .strip()
        )
    tok, model = local()
    ids = tok.apply_chat_template(
        messages,
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    out = model.generate(
        ids, max_new_tokens=1500, do_sample=False, pad_token_id=tok.eos_token_id
    )
    return tok.decode(out[0, len(ids[0]) :], skip_special_tokens=True).strip()


def enrich():
    folder = root / "deep"
    folder.mkdir(exist_ok=True)
    counts = {"main": 0, "heldout": 0}
    for paper in json.loads((root / "catalog.json").read_text(encoding="utf8")):
        pool = paper["pool"]
        if counts[pool] >= dict(main=24, heldout=6)[pool]:
            continue
        stem = paper["id"].replace("/", "_")
        source = root / "papers" / (stem + ".json")
        dest = folder / (stem + ".json")
        if not source.exists():
            continue
        if not dest.exists():
            doc = json.loads(source.read_text(encoding="utf8"))
            if not doc["figures"]:
                continue
            match = re.search(
                r"(?im)^(?:fig\.?|figure)\s*1[.: ]+(.{10,500})",
                " ".join(doc["pages"]).replace("\r", ""),
            )
            if not match:
                continue
            caption = match[1]
            translation = generate(
                "仅输出以下论文第一页的中文翻译，保留数字和术语。\n" + doc["pages"][0]
            )
            analysis = generate(
                "仅依据下列论文图1的图注，用一句中文概括图中展示的内容。\n" + caption
            )
            if not all(re.search("[一-鿿]", s) for s in [translation, analysis]):
                raise ValueError("译文或图注描述缺少中文")
            dest.write_text(
                json.dumps(
                    dict(
                        id=paper["id"],
                        translation=translation,
                        analysis=analysis,
                        caption=caption,
                        method="caption",
                        model=os.getenv("CHAT_MODEL") or os.environ["LOCAL_QWEN"],
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf8",
            )
        counts[pool] += 1
        print(counts, stem, flush=True)
    if counts != dict(main=24, heldout=6):
        sys.exit("需补齐有图注的论文")


if __name__ == "__main__":
    enrich()
