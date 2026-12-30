"""Build an isolated checkout or check an existing run archive (Python 3.11+)."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISION = "c29e70272fc31d97269c55b913c49bbdea958604"


def prepare(target: Path) -> None:
    """Apply the experiment changes to a fresh local clone."""
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        tree = Path(tmp) / "run"
        subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout", str(ROOT), str(tree)], check=True)
        subprocess.run(["git", "checkout", "--detach", REVISION], cwd=tree, check=True)
        subprocess.run(["git", "apply", str(HERE / "core.patch")], cwd=tree, check=True)
        shutil.copytree(HERE / "expansion", tree / "expansion",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        tree.rename(target)


def verify(root: Path) -> None:
    """Report all absent or changed input files in one pass."""
    files = json.loads((HERE / "input_manifest.json").read_text(encoding="utf8"))
    # Resolve the actual image list from the frozen rows, not the entire dataset.
    for name in list(files):
        if not name.endswith(".jsonl") or not (root / name).is_file():
            continue
        with (root / name).open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                images = [row["image"]] if row.get("image") else row.get("images", [])
                for image in images:
                    if not (root / image).is_file():
                        raise FileNotFoundError(image)
    errors = []
    for name, record in files.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            errors.append(f"missing or wrong size: {name}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                errors.append(f"wrong digest: {name}")
    if errors:
        raise SystemExit("\n".join(errors[:15]) + f"\n{len(errors)} mismatches")
    run = root / "outputs/grpo_62x3"
    inputs = json.loads((run / "inputs.json").read_text(encoding="utf8"))
    for name, digest in inputs["files"].items():
        relative = name.split("/local_run/")[-1]
        if relative != name:
            name = "local_run/" + relative
        if not name.startswith(("outputs/", "local_run/")) or ".." in Path(name).parts:
            raise ValueError("Unexpected training input path")
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(name)
    records = [json.loads(line) for line in (run / "groups.jsonl").read_text().splitlines()]
    if [row["id"] for row in records] != inputs["schedule"] or len(records) != 186:
        raise ValueError("Schedule mismatch")
    for i, row in enumerate(records):
        if row["step"] != i // 2 + 1 or row["epoch"] != i // 62 + 1 or len(row["scores"]) != 4:
            raise ValueError(f"Invalid sample group {i}")
    print(f"Verified {len(files)} files and {len(records)} groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path, help="New directory outside the source tree")
    mode.add_argument("--verify", type=Path, help="Existing run archive")
    args = parser.parse_args()
    if args.prepare:
        target = args.prepare.resolve()
        if target.is_relative_to(ROOT):
            parser.error("Choose a destination outside the source tree")
        prepare(target)
    else:
        verify(args.verify)
