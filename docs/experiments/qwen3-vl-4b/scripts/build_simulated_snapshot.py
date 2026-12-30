"""Export a completed paper checkpoint with clearly labelled simulated pages."""

import json
import os
import sqlite3
from pathlib import Path

import fitz

from rl.build_snapshot import _unique_snapshot_papers


def main():
    from types import SimpleNamespace

    output = Path("data/mock_arxiv_snapshot.json")
    checkpoint = Path(str(output) + ".progress.sqlite3")
    pdf_root = Path.home() / ".cache/agenticarxiv-snapshot/pdf_raw"
    with sqlite3.connect(f"file:{checkpoint.resolve().as_posix()}?mode=ro", uri=True) as db:
        pools = db.execute("SELECT value FROM metadata WHERE key='pools'").fetchone()
        if not pools:
            raise ValueError("断点缺少论文列表")
        snapshot = json.loads(pools[0])
        completed = set()
        for stage, paper_id, changes in db.execute(
            "SELECT stage, paper_id, changes FROM papers ORDER BY rowid"
        ):
            if stage != "content":
                continue
            completed.add(paper_id)
            for tool, entries in json.loads(changes).items():
                snapshot.setdefault(tool, {}).update(entries)

    env = SimpleNamespace(snapshot=snapshot)
    papers = _unique_snapshot_papers(env)
    missing = set(papers) - completed
    if missing:
        raise ValueError(f"正文尚未完成 {len(missing)} 篇，不能生成正式快照")

    translated = _unique_snapshot_papers(env, max_ref=1)
    pages = {}
    for paper_id, paper in translated.items():
        pdf = pdf_root / (paper_id + ".pdf")
        with fitz.open(pdf) as doc:
            total = doc.page_count
        if total < 1:
            raise ValueError(f"空 PDF: {pdf}")
        pages[paper_id] = total
        for page in range(1, total + 1):
            key = json.dumps({"paper_id": paper_id, "page": page}, sort_keys=True, ensure_ascii=False)
            snapshot.setdefault("get_translated_content", {})[key] = {
                "args": {"ref": 1, "page": page},
                "result": {
                    "paper_id": paper_id,
                    "title": paper.get("title", ""),
                    "page": page,
                    "total_pages": total,
                    "content": f"[模拟译文，非真实翻译] 论文 {paper_id} 的第 {page} 页。",
                },
            }
        print(f"模拟译文 {paper_id}: {total} 页", flush=True)

    temp = output.with_name(output.name + ".tmp")
    with temp.open("w", encoding="utf8") as stream:
        json.dump(snapshot, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, output)
    manifest = output.with_name(output.name + ".manifest.json")
    manifest.write_text(json.dumps({"translation": "simulated", "papers": pages,
        "purpose": "tool selection and arguments; not translation or reading comprehension"},
        ensure_ascii=False, indent=2), encoding="utf8")
    print(f"快照已保存：{output}，{len(pages)} 篇，{sum(pages.values())} 页")


if __name__ == "__main__":
    main()
