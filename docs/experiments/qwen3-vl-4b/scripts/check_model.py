"""Check actual weights, sequence budget and one supervised microbatch without saving weights."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path("AgenticArxiv").resolve()))
root = Path("local_run")
from expansion.evaluate import rollout, evaluate
from rl.paper_tasks import PaperEnv, load
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def check():
    base = root / "base"
    folder = root / "release"
    if not folder.exists():
        folder = root / "preview"
    tok = AutoTokenizer.from_pretrained(base)
    items = load(folder / "long.jsonl")
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    t = items[0]
    import json

    rows = [
        json.loads(x)
        for x in (folder / "expert.jsonl").read_text(encoding="utf8").splitlines()
    ]
    row = max(rows, key=lambda x: len(x["messages"][0]["content"]))
    turns = row["messages"]

    def tokenize(text):
        return tok.apply_chat_template(
            text, tokenize=True, add_generation_prompt=len(text) == 1
        )

    ids = torch.tensor([tokenize(turns)], device=model.device)
    labels = ids.clone()
    labels[:, : len(tokenize(turns[:1]))] = -100
    assert (labels != -100).any()
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    assert torch.isfinite(loss)
    print(
        "model",
        model.config.model_type,
        "tokens",
        ids.shape[-1],
        "loss",
        loss.item(),
        "peak MiB",
        torch.cuda.max_memory_allocated() // 2**20,
        flush=True,
    )
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    env = PaperEnv({t["id"]: t})
    with torch.inference_mode():
        result = rollout(t, env, model, tok, False, budget=220)
        print(
            t["id"], evaluate(t, result)["success"], result["token_usage"], flush=True
        )


if __name__ == "__main__":
    check()
