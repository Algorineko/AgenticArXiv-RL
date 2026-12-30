"""Mix expanded decisions and ChartQA with held-out image checks."""
import json
import hashlib
import random
import shutil
from pathlib import Path
from PIL import Image

SOURCE = Path("local_run/release_v2")
DEST = Path("local_run/release_4b_v2")
def read(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]

def main():
    from expansion.chartqa import ROOT, PROMPT
    from expansion.audit import load_samples
    expert = load_samples(SOURCE)
    rows = [{"messages": r["messages"], "images": [], "source": "expanded"} for r in expert]
    seen = set()
    for split, count in [("test",400),("val",200),("train",2000)]:
        items = read(ROOT / f"{split}.jsonl")
        if len(items) != count:
            raise ValueError(split)
        for item in items:
            image = Path(item["image"])
            if (image.parent != ROOT / split or image.stem in seen
                    or image.resolve().parent != (ROOT / split).resolve()
                    or not item["question"].strip() or not item["answer"].strip()):
                raise ValueError(image)
            with Image.open(image) as im:
                rgb = im.convert("RGB")
                digest = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                if digest != image.stem:
                    raise ValueError(f"image content mismatch: {image}")
            seen.add(image.stem)
            if split == "train":
                rows.append({"source":"chartqa","images":[image.as_posix()],
                             "messages":[{"role":"user","content":[{"type":"image"},
                                 {"type":"text","text":item["question"]+PROMPT}]},
                                 {"role":"assistant","content":[{"type":"text","text":item["answer"]}]}]})
    image_count = len(rows)-len(expert)
    if len(expert)!=5000:
        raise ValueError(len(expert))
    DEST.mkdir(parents=True, exist_ok=True)
    random.Random(42).shuffle(rows)
    sample = next(r for r in rows if r["images"])
    smoke = [sample, next(r for r in rows if not r["images"])]
    (DEST / "smoke.jsonl").write_text("".join(json.dumps(r)+"\n" for r in smoke),encoding="utf8")
    for split in ["val","test"]:
        shutil.copy2(ROOT / f"{split}.jsonl", DEST / f"chart_{split}.jsonl")
    for name in ("candidate.jsonl", "dev.jsonl", "test.jsonl", "long.jsonl"):
        shutil.copy2(SOURCE / name, DEST / name)
    with (DEST / "mixed.jsonl").open("w", encoding="utf8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"文本决策 {len(expert)} 行，图表 {image_count} 行，混合 {len(rows)} 行")

if __name__ == "__main__":
    main()
