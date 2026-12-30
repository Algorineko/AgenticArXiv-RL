"""Package a frozen release for single GPU training, omitting secrets and paper files."""

from pathlib import Path
import json
import zipfile
import subprocess
from expansion.generate import root


def package():
    folder = root / "release_v2"
    artifacts = [
        "expert.jsonl",
        "expert.jsonl.manifest.json",
        "candidate.jsonl",
        "dev.jsonl",
        "test.jsonl",
        "iid.jsonl",
        "new.jsonl",
        "new_combo.jsonl",
        "state.jsonl",
        "sft.jsonl",
        "long.jsonl",
    ]
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "AgenticArxiv",
                "scripts",
                "configs",
                "LICENSE",
                "data/splits",
            ]
        )
        .decode()
        .split("\0")
    )
    sources = {Path(k) for k in paths if k}
    sources.update(Path("expansion").glob("*.py"))
    sources.update(
        [
            Path("expansion/autodl.sh"),
            Path("expansion/autodl_4b.sh"),
            Path("expansion/README_4b.md"),
            Path("expansion/README.md"),
            Path("AgenticArxiv/rl/paper_tasks.py"),
            root / "catalog.json",
            root / "wording.json",
        ]
    )
    sources.update(folder / f for f in artifacts)
    chart = root / "chartqa"
    sources.add(chart / "manifest.json")
    for split in ("train","val","test"):
        labels = chart / (split + ".jsonl")
        sources.add(labels)
        for line in labels.read_text(encoding="utf8").splitlines():
            path = Path(json.loads(line)["image"])
            if path.parent != chart / split or path.suffix != ".png":
                raise ValueError(f"Invalid image in {labels}: {path}")
            sources.add(path)
    with zipfile.ZipFile(
        root / "autodl_chartqa_v2.tmp", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for p in sorted(sources):
            if p.resolve() != Path.cwd() / p or not p.resolve().is_relative_to(Path.cwd()):
                raise ValueError(f"Unexpected archive source: {p}")
            if p.name == ".env" or p.suffix in {".pdf", ".pem", ".key"}:
                raise ValueError(p)
            z.write(p)
    with zipfile.ZipFile(root / "autodl_chartqa_v2.tmp") as z:
        assert z.testzip() is None
    (root / "autodl_chartqa_v2.tmp").replace(root / "autodl_chartqa_v2.zip")


if __name__ == "__main__":
    package()
