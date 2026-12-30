"""在 full 的 62 题上训练三轮，每题一组，每两组更新一次权重。"""

import argparse
import json
import math
import os
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

from expansion import probe_88 as probe
from expansion.train_grpo_62 import BASE, DATA, EXPECTED, SFT, check_data, latest, read

OUT = Path("outputs/grpo_62x3")
EPOCHS = 3
PER_PROMPT = 4
ACCUM = 2
SIZE = sum(EXPECTED.values())
UPDATES = SIZE // ACCUM
TOTAL = UPDATES * EPOCHS
SEED = 42
TRACE = OUT / "groups.jsonl"


class EpochSampler:
    """按轮次固定乱序，续跑时也能按相同顺序跳过已训练的题。"""

    def __init__(self, size):
        if size % ACCUM:
            raise ValueError("题数必须能被每步题数整除")
        self.size = size
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        order = list(range(self.size))
        random.Random(SEED + self.epoch).shuffle(order)
        for index in order:
            for _ in range(PER_PROMPT):
                yield index

    def __len__(self):
        return self.size * PER_PROMPT


def make_rows(tasks):
    rows = []
    for kind in ("tool", "fault", "chart"):
        for t in tasks[kind]:
            tid = t["task_id"] if kind == "chart" else t["id"]
            rows.append({"task_id": tid, "kind": kind})
    return rows


def schedule(rows):
    ordered = []
    sampler = EpochSampler(len(rows))
    for epoch in range(EPOCHS):
        sampler.set_epoch(epoch)
        order = list(sampler)[::PER_PROMPT]
        ordered.extend(rows[i]["task_id"] for i in order)
    return ordered


def audit(rows, steps):
    expected = schedule(rows)
    records = TRACE.read_bytes().splitlines(keepends=True)[:steps * ACCUM] if TRACE.is_file() else []
    if not 0 <= steps <= TOTAL or len(records) != steps * ACCUM:
        raise ValueError(f"检查点步数与已完成的采样组数不一致：{steps} 步，{len(records)} 组")
    by_id = {row["task_id"]: row["kind"] for row in rows}
    stats = {k: {"tasks": n, "groups": 0, "samples": 0, "varied": 0} for k, n in EXPECTED.items()}
    epochs = [{"epoch": i + 1, "groups": 0, "varied": 0} for i in range(EPOCHS)]
    for i, line in enumerate(records):
        row = json.loads(line)
        if row["id"] != expected[i] or row["step"] != i // ACCUM + 1 or row["kind"] != by_id[expected[i]]:
            raise ValueError(f"采样顺序异常，组 {i+1} 应为 {expected[i]}")
        scores = row["scores"]
        if len(scores) != PER_PROMPT or not all(math.isfinite(s) for s in scores):
            raise ValueError(f"分数缺失或非有限值：{row}")
        level = stats[row["kind"]]
        level["samples"] += len(scores)
        for bucket in [level, epochs[i // SIZE]]:
            bucket["groups"] += 1
            bucket["varied"] += int(max(scores) > min(scores))
    if steps < TOTAL:
        if TRACE.exists():
            temp = TRACE.with_suffix(".tmp")
            temp.write_bytes(b"".join(records))
            temp.replace(TRACE)
    elif len(TRACE.read_bytes().splitlines()) != len(records):
        raise ValueError("出现多余的采样组")
    return {"steps": steps, "samples": len(records) * PER_PROMPT, "by_kind": stats, "epochs": epochs}


def training_config():
    from rl.precision import pin_single_gpu, precision_flags
    from trl import GRPOConfig

    config = GRPOConfig(
        output_dir=str(OUT / "checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=PER_PROMPT,
        gradient_accumulation_steps=ACCUM,
        # 一次只生成一题，防止 TRL 把两题的图片和文本合并再打散。
        steps_per_generation=1,
        num_generations=PER_PROMPT,
        num_iterations=1,
        max_completion_length=2048,
        temperature=1.0, learning_rate=5e-6, beta=0.1,
        seed=SEED, data_seed=SEED, logging_steps=1,
        save_strategy="steps", save_steps=5, save_total_limit=2,
        report_to="none", remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        **precision_flags(),
    )
    pin_single_gpu(config)
    if config.world_size != 1 or config.generation_batch_size != PER_PROMPT:
        raise ValueError("需要单进程、单卡，每批生成 4 条")
    return config


class TaskRunner:
    def __init__(self, tasks, rows, start):
        from rl.grpo_reward import (
            build_prompt_dataset,
            make_grpo_reward_fn,
            make_multiturn_rollout_func,
        )
        from rl.multiturn_env import make_environment_factory
        from rl.reward import RewardCalculator

        self.rows = {r["task_id"]: r for r in rows}
        self.order = schedule(rows)
        self.position = start * ACCUM
        self.prompts = {t["task_id"]: t for t in tasks["chart"]}
        self.rollouts = {}
        self.rewards = {}
        paper = {t["id"]: t for t in tasks["fault"]}
        factories = {"fault": lambda: probe.PaperEnv(paper)}
        if tasks.get("tool"):
            factories["tool"] = make_environment_factory(probe.SNAPSHOT)
        for kind, factory in factories.items():
            definitions = {t["id"]: t for t in tasks[kind]}
            for row in build_prompt_dataset(tasks[kind]):
                self.prompts[row["task_id"]] = row
            self.rollouts[kind] = make_multiturn_rollout_func(factory, 9, tasks_by_id=definitions)
            self.rewards[kind] = make_grpo_reward_fn(definitions, reward_calc=RewardCalculator(curriculum_steps=0))

    def reward(self, completions, task_id, trainer_state, **kwargs):
        tid = self.order[self.position]
        if task_id != [tid] * PER_PROMPT or trainer_state.global_step != self.position // ACCUM:
            raise RuntimeError(f"采样次序不符：预期 {tid}，收到 {task_id}，步数 {trainer_state.global_step}")
        kind = self.rows[tid]["kind"]
        if kind == "chart":
            scores = probe.chart_reward(completions, kwargs["answer"])
        else:
            scores = self.rewards[kind](completions=completions, task_id=task_id,
                                        trainer_state=trainer_state, **kwargs)
        if len(scores) != PER_PROMPT or not all(math.isfinite(s) for s in scores):
            raise ValueError(f"{tid} 奖励异常：{scores}")
        step = trainer_state.global_step + 1
        epoch = self.position // SIZE + 1
        record = {"epoch": epoch, "step": step, "id": tid, "kind": kind, "scores": scores}
        with TRACE.open("a", encoding="utf8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.position += 1
        print(f"[第 {epoch}/3 轮 第 {step}/93 步 题 {(self.position-1)%ACCUM+1}/2] {tid} {scores}", flush=True)
        return scores

def trainer_type():
    from PIL import Image
    from trl import GRPOTrainer

    class MixedGRPOTrainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            return EpochSampler(len(self.train_dataset if dataset is None else dataset))

        def _generate_and_score_completions(self, inputs, *args, **kwargs):
            # 同一题的 4 个回答必须一起归一化，第二题仅在反向传播时与第一题累积。
            tid = inputs[0]["task_id"]
            if len(inputs) != PER_PROMPT or any(row["task_id"] != tid for row in inputs):
                raise RuntimeError("生成批次必须只有同一道题的 4 个副本")
            kind = self.runner.rows[tid]["kind"]
            prompt = self.runner.prompts[tid]
            if kind == "chart":
                with Image.open(prompt["image"]) as im:
                    row = dict(prompt, image=im.convert("RGB"))
                self.rollout_func = None
                limit = 32
            else:
                row = prompt
                rollout = self.runner.rollouts[kind]

                def generate_tools(prompts, trainer):
                    # 多轮工具代码需要纯文本 tokenizer，图片分支仍使用完整的 VL processor。
                    ctx = SimpleNamespace(processing_class=trainer.processing_class.tokenizer,
                                          max_completion_length=trainer.max_completion_length,
                                          _generate_single_turn=trainer._generate_single_turn)
                    return rollout(prompts, ctx)

                self.rollout_func = generate_tools
                limit = 2048
            self.generation_config.max_new_tokens = limit
            self.generation_kwargs["max_new_tokens"] = limit
            try:
                return super()._generate_and_score_completions([dict(row) for _ in inputs], *args, **kwargs)
            finally:
                self.rollout_func = None

    return MixedGRPOTrainer


def train(tasks, rows, config):
    from transformers import AutoProcessor, set_seed

    from AgenticArxiv.rl.train_grpo import _load_policy

    model_file = SFT / "adapter_model.safetensors"
    inputs = [DATA / "tool.json", DATA / "fault.jsonl", DATA / "chart.jsonl", probe.SNAPSHOT, model_file,
              SFT / "adapter_config.json", BASE / "config.json"]
    inputs.extend(Path(t["image"]) for t in tasks["chart"])
    identity = {"files": {str(p): probe.file_sha256(p) for p in inputs}, "schedule": schedule(rows)}
    manifest = OUT / "inputs.json"
    if manifest.exists() and read(manifest) != identity:
        raise ValueError("训练数据、模型或采样顺序变更，拒绝混用断点")
    probe.save(manifest, [identity])
    summary = OUT / "summary.json"
    final = OUT / "final"
    if summary.is_file():
        if read(summary) != audit(rows, TOTAL) or not (final / "adapter_model.safetensors").is_file():
            raise ValueError("训练记录或权重不完整")
        print("三轮训练已完成，继续评测。")
        return

    checkpoint = latest(OUT / "checkpoints")
    start = read(checkpoint / "trainer_state.json")["global_step"] if checkpoint else 0
    audit(rows, start)
    print(f"训练进度 {start}/{TOTAL}，每轮 {UPDATES} 步，共 3 轮。", flush=True)
    set_seed(SEED)
    runner = TaskRunner(tasks, rows, start)
    processor = AutoProcessor.from_pretrained(BASE, local_files_only=True, max_pixels=1024**2)
    processor.tokenizer.padding_side = "left"
    policy = _load_policy(str(SFT), qlora=False, base_model=str(BASE),
                          lora_r=16, lora_alpha=32, lora_dropout=0.05)
    trainer = trainer_type()(model=policy, reward_funcs=runner.reward, args=config,
                             train_dataset=rows, processing_class=processor)
    trainer.runner = runner
    if len(trainer.get_train_dataloader()) != SIZE:
        raise RuntimeError("每轮训练必须有 62 个微批次")
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    if trainer.state.global_step != TOTAL or runner.position != EPOCHS * SIZE:
        raise RuntimeError(f"训练提前停止：{trainer.state.global_step}/{TOTAL}")
    report = audit(rows, TOTAL)
    if any(not epoch["varied"] for epoch in report["epochs"]):
        raise RuntimeError("存在一整轮没有组内分差，请检查 groups.jsonl")
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    weights = final / "adapter_model.safetensors"
    if probe.file_sha256(weights) == identity["files"][str(model_file)]:
        raise RuntimeError("权重未发生变化，请核对训练梯度")
    probe.save(OUT / "training_log.jsonl", trainer.state.log_history)
    probe.save(summary, [report])
    print(f"训练完成，{TOTAL} 步、{report['samples']} 条回答，LoRA 保存到 {final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只检查数据、模型文件和训练配置")
    args = parser.parse_args()
    os.chdir(probe.ROOT)
    with tempfile.TemporaryDirectory() as scratch:
        for key in ("PDF_RAW_PATH", "PDF_TRANSLATED_PATH", "PDF_FIGURES_PATH"):
            os.environ[key] = str(Path(scratch) / key)
        tasks = check_data(return_tasks=True)
        rows = make_rows(tasks)
        import torch
        from rl.grpo_reward import require_rollout_func_support

        from AgenticArxiv.rl import train_grpo  # noqa: F401

        require_rollout_func_support()
        for path in (BASE / "config.json", SFT / "adapter_config.json", SFT / "adapter_model.safetensors"):
            if not path.is_file():
                raise FileNotFoundError(path)
        OUT.mkdir(parents=True, exist_ok=True)
        config = training_config()
        print(f"单卡，3 轮 × 31 步，每步 2 题 × 4 次，共 744 条。CUDA 可用：{torch.cuda.is_available()}")
        if args.check:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("需要可用的 CUDA 显卡")
        train(tasks, rows, config)


if __name__ == "__main__":
    main()
