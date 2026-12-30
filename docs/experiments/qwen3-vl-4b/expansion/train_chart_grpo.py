"""Short-answer multimodal GRPO using the existing ChartQA scoring rule."""

import argparse
import json
from pathlib import Path

from expansion.chart_eval import relaxed
from expansion.chartqa import PROMPT


def chart_reward(completions, answer, **kwargs):
    """One reward per answer; the reference answer is never part of the prompt."""
    if len(completions) != len(answer):
        raise ValueError("Mismatched completion and answer counts")
    rewards = []
    for completion, reference in zip(completions, answer):
        if isinstance(completion, list):
            text = "".join(
                part.get("content", "") for part in completion
                if isinstance(part, dict) and isinstance(part.get("content"), str)
            )
        else:
            text = completion if isinstance(completion, str) else ""
        rewards.append(float(relaxed(str(reference), text.strip())))
    return rewards


def load_chart_rows(path):
    from PIL import Image

    rows = []
    ids = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        task_id, question, answer = item["id"], item["question"].strip(), item["answer"].strip()
        image_path = Path(item["image"]).resolve()
        if not task_id or task_id in ids or not question or not answer or not image_path.is_file():
            raise ValueError(f"Invalid image task: {task_id}")
        with Image.open(image_path) as image:
            image.verify()
        ids.add(task_id)
        rows.append({"task_id": task_id, "prompt": [{"role": "user", "content": question + PROMPT}],
                     "image": str(image_path), "answer": answer})
    if not rows:
        raise ValueError("No image tasks")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Starting LoRA adapter")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-steps", type=int, default=1)
    parser.add_argument("--report-to", default="tensorboard")
    args = parser.parse_args()
    if min(args.max_steps, args.save_steps) < 1:
        parser.error("max-steps and save-steps must be positive")
    if args.resume and (args.resume.parent != args.output_dir / "checkpoints" or not args.resume.is_dir()):
        parser.error("Resume from a checkpoint in this run's checkpoints directory")
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    rows = load_chart_rows(args.data)

    import torch
    from datasets import Dataset
    from datasets import Image as DatasetImage
    from rl.precision import pin_single_gpu, precision_flags
    from transformers import AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    from AgenticArxiv.rl.train_grpo import _load_policy

    if not torch.cuda.is_available():
        raise RuntimeError("This pilot training entry requires a CUDA GPU")
    if not (Path(args.model) / "adapter_config.json").is_file():
        raise ValueError("--model must be an existing LoRA adapter")
    dataset = Dataset.from_list(rows).cast_column("image", DatasetImage())
    processor = AutoProcessor.from_pretrained(args.base_model, local_files_only=True, max_pixels=1024 * 1024)
    policy = _load_policy(args.model, qlora=False, base_model=args.base_model,
                          lora_r=16, lora_alpha=32, lora_dropout=0.05)
    config = GRPOConfig(
        output_dir=str(args.output_dir / "checkpoints"),
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        num_generations=4,
        max_completion_length=32,
        temperature=1.0,
        learning_rate=5e-6,
        beta=0.1,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to=args.report_to,
        run_name="chart_grpo_pilot",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        **precision_flags(),
    )
    pin_single_gpu(config)

    def audited_reward(completions, answer, task_id, trainer_state, **kwargs):
        rewards = chart_reward(completions, answer)
        with (args.output_dir / "chart_scores.jsonl").open("a", encoding="utf-8") as stream:
            for tid, reward in zip(task_id, rewards, strict=True):
                stream.write(json.dumps({"training_step": trainer_state.global_step,
                                         "task_id": tid, "reward": reward}) + "\n")
        return rewards

    trainer = GRPOTrainer(model=policy, reward_funcs=audited_reward, args=config,
                          train_dataset=dataset, processing_class=processor)
    print(f"图片 GRPO：{len(rows)} 道题，最多 {args.max_steps} 步；每步日志包含 frac_reward_zero_std。", flush=True)
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.state.global_step != args.max_steps:
        raise RuntimeError(f"图片阶段提前结束: {trainer.state.global_step}/{args.max_steps}")
    final = args.output_dir / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    (args.output_dir / "training_log.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"图片 GRPO 试训练完成：{final}", flush=True)


if __name__ == "__main__":
    main()
