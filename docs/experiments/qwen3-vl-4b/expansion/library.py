"""Build a resumable, paper-disjoint corpus from the arXiv Atom feed."""

import json, time, subprocess, re
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path("local_run")


def prepare():
    root.mkdir(exist_ok=True)
    feed = root / "feed.xml"
    if not feed.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://export.arxiv.org/api/query?search_query=cat:cs.AI&max_results=2000",
                "-o",
                str(feed),
            ],
            check=True,
        )
    papers = {}
    for row in ET.parse(feed).findall("{*}entry"):
        pid = re.sub(r"v\d+$", "", row.findtext("{*}id").split("/abs/")[-1])
        if not re.fullmatch(r"[\w.-]+(?:/\d+)?", pid):
            raise ValueError(pid)
        papers[pid] = dict(
            id=pid,
            title=row.findtext("{*}title"),
            abstract=row.findtext("{*}summary"),
            date=row.findtext("{*}published")[:10],
            authors=[a.findtext("{*}name") for a in row.findall("{*}author")],
        )
    assert len(papers) == 2000
    catalog = list(papers.values())
    for i, p in enumerate(catalog):
        p["pool"] = "heldout" if i % 5 == 4 else "main"
    (root / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False), encoding="utf8"
    )
    return catalog


def download():
    import pymupdf

    catalog = prepare()
    folder = root / "papers"
    folder.mkdir(exist_ok=True)
    counts = {"main": 0, "heldout": 0}
    for paper in catalog:
        pool = paper["pool"]
        if counts[pool] >= dict(main=160, heldout=40)[pool]:
            continue
        pid = paper["id"]
        path = folder / pid.replace("/", "_")
        if not path.with_suffix(path.suffix + ".json").exists():
            pdf = Path(str(path) + ".pdf")
            try:
                time.sleep(3.1)
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--max-time",
                        "45",
                        "https://arxiv.org/pdf/" + pid,
                        "-o",
                        str(pdf),
                    ],
                    check=True,
                )
                with pymupdf.open(pdf) as doc:
                    pages = [page.get_text() for page in doc]
                    if len("".join(pages).strip()) < 500:
                        continue
                    figures = []
                    for page in doc:
                        for item in page.get_images():
                            if min(item[2:4]) < 120 or item[0] in figures:
                                continue
                            image = doc.extract_image(item[0])
                            figures.append(item[0])
                            Path(f"{path}-{len(figures)}.{image['ext']}").write_bytes(
                                image["image"]
                            )
                    Path(str(path) + ".json").write_text(
                        json.dumps(
                            dict(id=pid, pages=pages, figures=len(figures)),
                            ensure_ascii=False,
                        ),
                        encoding="utf8",
                    )
            except (
                OSError,
                RuntimeError,
                ValueError,
                subprocess.CalledProcessError,
            ) as exc:
                print(pid, exc, flush=True)
                continue
        counts[pool] += 1
        print(counts, pid, flush=True)


if __name__ == "__main__":
    download()
