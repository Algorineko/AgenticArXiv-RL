"""Freeze a deterministic ChartQA subset. Only this build step needs PyArrow."""
import hashlib
import io
import json
import random
from pathlib import Path
from PIL import Image

ROOT = Path("local_run/chartqa")
REV = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
FILES = dict(train="train-00000-of-00003-49492f364babfa44",
             val="val-00000-of-00001-0f11003c77497969",
             test="test-00000-of-00001-e2cd0b7a0f9eb20d")
PROMPT = "\nAnswer with only the short answer. Use the number alone for numeric answers."

def build():
    import pyarrow.parquet as pq
    ROOT.mkdir(parents=True, exist_ok=True)
    used = set()
    manifest = dict(dataset="HuggingFaceM4/ChartQA", revision=REV, license="GPL-3.0", splits={})
    for split, quotas in [('test', (200,200)), ('val', (100,100)), ('train', (1500,500))]:
        file = ROOT / (split + ".parquet")
        if not file.exists():
            import subprocess
            url = f"https://huggingface.co/datasets/HuggingFaceM4/ChartQA/resolve/{REV}/data/{FILES[split]}.parquet"
            tmp = file.with_suffix(".part")
            subprocess.run(["curl","-fsSL","--retry","2",url,"-o",str(tmp)],check=True)
            tmp.replace(file)
        data = pq.ParquetFile(file)
        labels = data.read(columns=["human_or_machine"])[0].to_pylist()
        rng = random.Random(42)
        ranks = list(range(len(labels)))
        rng.shuffle(ranks)
        table = data.read()
        folder = ROOT / split
        folder.mkdir(exist_ok=True)
        rows = []
        for source, n in enumerate(quotas):
            for i in ranks:
                if labels[i] != source:
                    continue
                item = table.slice(i,1).to_pylist()[0]
                if not item["query"].strip() or len(item["label"]) != 1 or not item["label"][0].strip():
                    continue
                with Image.open(io.BytesIO(item["image"]["bytes"])) as im:
                    rgb = im.convert("RGB")
                key = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                if key in used:
                    continue
                used.add(key)
                path = folder / (key+".png")
                rgb.save(path,compress_level=1)
                rows.append(dict(id=f"{split}-{i}", image=path.as_posix(),
                                 question=item["query"].strip(), answer=item["label"][0].strip(),
                                 origin=["human","machine"][source]))
                n -= 1
                if not n:
                    break
            if n:
                raise ValueError((split,source,n))
        rng.shuffle(rows)
        (ROOT / (split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
        manifest["splits"][split] = dict(rows=len(rows), file=FILES[split], sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        print(split,len(rows),flush=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")

if __name__ == "__main__":
    build()
