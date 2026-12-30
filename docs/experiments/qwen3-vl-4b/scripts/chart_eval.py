"""Short-answer accuracy and paired blank-image evaluation for ChartQA."""
import argparse
import hashlib

import json
import math
from pathlib import Path
from expansion.chartqa import PROMPT

def number(value):
    s = value.strip()
    try:
        n = float(s[:-1])/100 if s.endswith("%") else float(s)
        return n if math.isfinite(n) else None
    except ValueError:
        return None

def relaxed(target, prediction):
    t, p = number(target), number(prediction)
    if t is not None:
        return p is not None and math.isclose(t,p,rel_tol=0.0,abs_tol=abs(t)*0.05)
    return target.strip().casefold() == prediction.strip().casefold()

def summarize(rows):
    summary = {}
    for key in ["all","human","machine","numeric","text"]:
        subset = [r for r in rows if key in ("all",r["origin"],r["kind"])]
        if not subset:
            continue
        means = {k: sum(r[k] for r in subset)/len(subset)
                 for k in ("correct","blank_correct","exact")}
        summary[key] = dict(n=len(subset), **means, gap=means["correct"]-means["blank_correct"])
    return summary

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_paths(output):
    output = Path(output)
    return output.with_suffix(output.suffix + ".progress.jsonl"), output.with_suffix(output.suffix + ".resume.json")


def load_checkpoint(output, identity, expected_ids):
    progress_path, meta_path = checkpoint_paths(output)
    if not progress_path.exists() and not meta_path.exists():
        return []
    if not meta_path.is_file():
        raise ValueError("checkpoint files are incomplete; move both aside to start a fresh run")
    if json.loads(meta_path.read_text(encoding="utf8")) != identity:
        raise ValueError("checkpoint belongs to a different model, dataset, device, or limit")
    if not progress_path.exists():
        return []
    data = progress_path.read_bytes()
    # Preserve complete records even if the final newline was lost.
    if data and not data.endswith(b"\n"):
        tail = data.rsplit(b"\n", 1)[-1]
        try:
            json.loads(tail)
        except ValueError:
            data = data[:-len(tail)]
            with progress_path.open("rb+") as stream:
                stream.truncate(len(data))
        else:
            with progress_path.open("ab") as stream:
                stream.write(b"\n")
    rows = [json.loads(line) for line in data.splitlines() if line]
    if len(rows) > len(expected_ids) or [row.get("id") for row in rows] != expected_ids[:len(rows)]:
        raise ValueError("checkpoint rows do not match the requested dataset order")
    return rows


def append_checkpoint(output, identity, rows):
    progress_path, meta_path = checkpoint_paths(output)
    progress_path.parent.mkdir(exist_ok=True, parents=True)
    if not meta_path.exists():
        temp = meta_path.with_suffix(meta_path.suffix + ".tmp")
        temp.write_text(json.dumps(identity, sort_keys=True), encoding="utf8")
        temp.replace(meta_path)
    with progress_path.open("a", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(rows, ensure_ascii=False) + "\n")
        stream.flush()
        import os
        os.fsync(stream.fileno())


def run():
    import torch
    torch.set_num_threads(12)
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import PeftModel
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--limit",type=int,default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")
    lines = args.data.read_text(encoding="utf8").splitlines()
    if args.limit:
        lines = lines[:args.limit]
    source_rows = [json.loads(line) for line in lines]
    identity = dict(base=str(Path(args.base).resolve()),
                    adapter=str(Path(args.adapter).resolve()) if args.adapter else None,
                    data_sha256=file_sha256(args.data), device=args.device,
                    limit=args.limit, version=1)
    if args.adapter:
        folder = Path(args.adapter)
        identity["adapter_files"] = {f.name: file_sha256(f) for f in folder.glob("adapter*") if f.is_file()}
    previous = load_checkpoint(args.output, identity, [row["id"] for row in source_rows])
    print(f"Resume: {len(previous)}/{len(source_rows)} rows already saved", flush=True)
    processor = AutoProcessor.from_pretrained(args.base)
    model = AutoModelForImageTextToText.from_pretrained(args.base,torch_dtype=torch.bfloat16).to(args.device)
    if args.adapter:
        model = PeftModel.from_pretrained(model,args.adapter)
    model.eval()

    @torch.inference_mode()
    def predict(image, question):
        content = [{"type":"image"},{"type":"text","text":question+PROMPT}]
        text = processor.apply_chat_template([{"role":"user","content":content}],
                                             tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs = processor(text=[text],images=[image],return_tensors="pt").to(model.device)
        ids = model.generate(**inputs,do_sample=False,max_new_tokens=16)
        return processor.decode(ids[0,inputs.input_ids.size(1):],skip_special_tokens=True).strip()

    rows = list(previous)
    for row in source_rows[len(previous):]:
        with Image.open(row["image"]) as im:
            image = im.convert("RGB")
        image.thumbnail((1024,1024))
        answer = predict(image,row["question"])
        blank = predict(Image.new("RGB",image.size,"white"),row["question"])
        target = row["answer"]
        result = dict(row, prediction=answer, blank=blank,
                      kind="numeric" if number(target) is not None else "text",
                      correct=relaxed(target,answer), blank_correct=relaxed(target,blank),
                      exact=target.casefold()==answer.casefold())
        rows.append(result)
        append_checkpoint(args.output, identity, result)
        print(f"Saved {len(rows)}/{len(source_rows)}: {row['id']}", flush=True)
    if not rows:
        raise ValueError("empty evaluation")
    summary = summarize(rows)
    print(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(dict(base=args.base, adapter=args.adapter, device=args.device,
                                    summary=summary, results=rows),
                                ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(args.output)

if __name__ == "__main__":
    run()

