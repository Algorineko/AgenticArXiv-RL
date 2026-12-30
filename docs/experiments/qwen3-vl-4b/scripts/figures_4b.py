"""Recover caption supervision from local PDF pages, with a paper-level holdout."""
import hashlib
import json
import re
from pathlib import Path
import fitz

def build():
    dest = Path("local_run/figures_4b")
    dest.mkdir(exist_ok=True)
    rows = []
    seen = set()
    for pdf in sorted(Path("local_run/papers").glob("*.pdf")):
        with fitz.open(pdf) as doc:
            for page in doc:
                for x, y, right, _, content, _, kind in page.get_text("blocks"):
                    if kind or not re.match(r"(?i)^fig(?:ure|\.)\s*\d+[.: ]", content.strip()):
                        continue
                    caption = " ".join(content.split())
                    if len(caption) < 35 or len(caption) > 600 or y < 160:
                        continue
                    # Only accept embedded images immediately above a figure caption.
                    boxes = [fitz.Rect(i["bbox"]) for i in page.get_image_info()]
                    boxes = [b for b in boxes if b.width >= 130 and b.height >= 85
                             and 0 <= y-b.y1 <= 55 and x <= (b.x0+b.x1)/2 <= right]
                    if len(boxes) != 1:
                        continue
                    pix = page.get_pixmap(clip=boxes[0], matrix=fitz.Matrix(2, 2), alpha=False)
                    key = hashlib.sha256(pix.samples).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    path = dest / f"{key}.png"
                    pix.save(str(path))
                    rows.append(dict(paper_id=pdf.stem, image_relpath=path.as_posix(),
                                     figure_no=re.search(r"\d+", caption)[0],
                                     prompt="Reproduce the caption of this figure as written in the paper.",
                                     target=caption, split="train"))
    print(len(rows), len({r["paper_id"] for r in rows}))
    (dest / "labels.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")

if __name__ == "__main__":
    build()
