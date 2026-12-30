"""Offline integration test. Inject four controlled completions into TRL to test parameter updates."""

import json
from pathlib import Path
import sys


def prepare():
    from pathlib import Path
    import json, subprocess, os, hashlib
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    base = Path("local_run")
    folder = base / "trial"
    folder.mkdir(exist_ok=True, parents=True)
    model = folder / "stub"
    tok = AutoTokenizer.from_pretrained(base / "base")
    tok.save_pretrained(model)
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tok),
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    ).save_pretrained(model)

    def execute(stage, args):
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            PYTHONUTF8="1",
            STORE_BACKEND="memory",
            TOKENIZERS_PARALLELISM="false",
        )
        cmd = [
            sys.executable,
            "-m",
            "AgenticArxiv.rl.train_" + stage,
            "--no-qlora",
            "--no-verify",
            "--max_steps",
            "1",
            "--output_dir",
            str(folder / stage),
        ] + args
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, env=env, check=True)

    data = folder / "short.jsonl"
    rows = (
        (base / "release" / "expert.jsonl").read_text(encoding="utf8").splitlines()[:8]
    )
    data.write_text("\n".join(rows) + "\n", encoding="utf8")
    manifest = json.loads((base / "release" / "expert.jsonl.manifest.json").read_text())
    manifest.update(
        output_rows=len(rows),
        unique_sample_fingerprints=len(rows),
        output_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
    )
    Path(str(data) + ".manifest.json").write_text(json.dumps(manifest))
    execute(
        "sft",
        [
            "--model",
            str(model),
            "--data",
            str(data),
            "--batch_size",
            "1",
            "--grad_accum",
            "1",
            "--max_length",
            "2048",
        ],
    )


def smoke():
    from AgenticArxiv.rl import train_grpo
    from trl import GRPOTrainer
    from transformers import AutoTokenizer
    from safetensors.torch import load_file

    folder = Path("local_run/trial")
    model = folder / "sft" / "final"
    fixture = folder / "paired.jsonl"
    with Path("local_run/release/candidate.jsonl").open(encoding="utf8") as stream:
        task = next(
            t
            for t in map(json.loads, stream)
            if len(t["steps"]) == 1 and t["category"] == "basic"
        )
    fixture.write_text(json.dumps(task, ensure_ascii=False) + "\n", encoding="utf8")
    tokenizer = AutoTokenizer.from_pretrained(model)
    good = json.dumps(task["steps"][0], ensure_ascii=False)
    actions = iter([[good, "FINISH", good, "bad syntax"], ["FINISH", "FINISH"]])

    def controlled(self, prompts, images, extra):
        steps = next(actions)
        assert len(prompts) == len(steps)
        return (
            [
                tokenizer.encode(
                    "Thought: 执行\nAction: " + a, add_special_tokens=False
                )
                for a in steps
            ],
            None,
            {},
        )

    original = GRPOTrainer._generate_single_turn
    GRPOTrainer._generate_single_turn = controlled
    output = folder / "contrast"
    cli = [
        "--no-qlora",
        "--no-verify",
        "--max_steps",
        "1",
        "--output_dir",
        str(output),
        "--model",
        str(model),
        "--task_set",
        "paper",
        "--split",
        str(fixture),
        "--max_turns",
        "9",
        "--max_completion_length",
        "1024",
        "--batch_size",
        "4",
        "--num_generations",
        "4",
        "--lr",
        "0.00001",
    ]
    try:
        train_grpo.main(**vars(train_grpo.build_parser().parse_args(cli)))
    finally:
        GRPOTrainer._generate_single_turn = original
    before = load_file(model / "model.safetensors")
    after = load_file(output / "final" / "model.safetensors")
    delta = max((before[k] - after[k]).abs().max().item() for k in before)
    if not 0 < delta < 1:
        raise ValueError(delta)
    print("verified maximum absolute parameter change", delta)


if __name__ == "__main__":
    import os

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if not Path("local_run/trial/sft/final/model.safetensors").exists():
        prepare()
    smoke()
