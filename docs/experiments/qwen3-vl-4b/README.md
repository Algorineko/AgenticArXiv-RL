# Qwen3-VL-4B-Instruct 的工具调用与图表问答实验

在同一个 4B 基座上先做 SFT，再用 62 道题做 GRPO。自建工具集上，GRPO 比 SFT 多完成 10 道任务，其中 8 道来自故障处理。ChartQA 测试集少答对 2 道。这里的题集和上游 8B 报告使用的题集不同，无法按这张表给两种模型排名。

## 核对结果

在仓库根目录运行 `python docs/experiments/qwen3-vl-4b/results.py`。只需要 Python 3.11 标准库。脚本按题号配对三个阶段，检查每轮题序覆盖、奖励、训练步数和重叠题号，再从逐题记录计算下表。

| 指标及含义 | Base | SFT | GRPO |
| --- | ---: | ---: | ---: |
| 工具任务成功，按项目环境判定完成目标 | 148/200 | 183/200 | 193/200 |
| 故障处理成功，限上面 200 道中的 51 道 | 25/51 | 36/51 | 44/51 |
| 未完成就报告结束，越低越好 | 52/200 | 16/200 | 7/200 |
| ChartQA 测试答对，数值答案允许 5% 相对误差 | 307/400 | 338/400 | 336/400 |
| expanded 离线严格成功，两次分别统计 | 52、52 / 86 | 39、39 / 86 | 55、55 / 86 |
| 去掉与 GRPO 工具训练题同 ID 的 21 题 | 39、39 / 65 | 32、32 / 65 | 44、43 / 65 |

[工具逐题结果](tools.csv)、[图表逐题结果](charts.csv)和[离线回放结果](expanded.csv)只保存评分标记。空白故障分表示该题不属于故障子集。主表用每阶段的首轮工具结果。[原始主报告](report.md)包含各分组、验证集和调用统计。译文页为模拟内容，衡量工具调用和参数选择。expanded 与训练和筛题过程有交集，排除已知 ID 后也可能有相似任务。这两次评测复用了同一份离线快照。

### 62 道题怎么选的

旧库保留 7 道故障题。第一轮筛 88 道，留下 35 道。第二轮新增 60 道故障题和 80 道图表题，留下 20 道。每题最多采样 8 组，每组 4 个回答。有至少两组出现组内分差才入选，其中至少一组同时出现满分和较低分就标为优先。最终用了全部 56 道优先题和 6 道部分得分题。

[筛题分数](screening.jsonl)收录旧库 7 题、首轮全部 88 题和第二轮全部 140 题，共 235 条。首轮淘汰了工具题 12 道、故障题 13 道、图表题 28 道。这 53 道题都采满了 8 组。脚本从评分重算每题的入选状态，并与实际训练题号逐一比对。

## 训练记录

- 单张 RTX 4090，Linux，Python 3.11.15。环境见 [系统信息](cloud_python.txt) 和 [云端包版本](cloud_packages.txt)。原环境使用 torch 2.8.0+cu128、transformers 4.57.6、peft 0.17.1、trl 0.29.1。包清单记录了云端环境，尚未在新机器上完整重装验证。
- SFT 使用 5,000 条专家决策和 2,000 条 ChartQA，训练两轮。单卡批量 1，梯度累积 8，学习率 3e-5，最大长度 4,096。两阶段 LoRA 的 r 为 32，alpha 为 64，dropout 为 0.05。
- GRPO 从 SFT 适配器继续训练。工具 21 题、故障 18 题、图表 23 题。每轮用种子 42 加轮次偏移打乱，每题生成 4 条，累积 2 题更新一次。共 3 轮、93 步、744 条回答。学习率 5e-6，beta 0.1，温度 1.0。
- [逐组奖励](groups.csv)里，同题 4 条回答得分有差异的组数从第一轮的 29 组降到 15 组、14 组。全对和全错都可能得到相同奖励。汇总见 [训练记录](training_summary.json)。

## 从上游代码准备独立目录

使用含基础提交 `c29e702` 的完整 Git 克隆。在仓库根目录执行以下命令。`prepare.py` 在新目录内检出固定版本、应用 [训练模块差异](core.patch)，再复制实验脚本。目标目录须尚未创建。

```bash
D=docs/experiments/qwen3-vl-4b
python "$D/prepare.py" --prepare ../run-4b
cd ../run-4b
export PYTHONPATH="$PWD/AgenticArxiv:$PWD"
export STORE_BACKEND=memory
python -m pytest AgenticArxiv/tests expansion
```

## 直接加载最终 GRPO 适配器

第 93 步的 [GRPO 适配器下载包](https://github.com/abcabl/AgenticArXiv-RL/releases/download/qwen3vl4b-grpo-62x3/qwen3vl4b-grpo-62x3.zip) 包含 LoRA 权重和[配置](grpo-adapter/adapter_config.json)。训练时继续更新了 SFT 适配器，推理时将最终适配器直接加载到 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 基座上，无需再叠加 SFT。分词器和图像处理器从基座读取。

在仓库根目录运行以下命令。压缩包由贡献者的 fork 托管，解压后权重大小为 271,920,992 字节。原始权重的 SHA-256 见 [输入清单](input_manifest.json) 中的 `outputs/grpo_62x3/final/adapter_model.safetensors`。

```bash
curl -fL 'https://github.com/abcabl/AgenticArXiv-RL/releases/download/qwen3vl4b-grpo-62x3/qwen3vl4b-grpo-62x3.zip' -o qwen3vl4b-grpo-62x3.zip
echo '7bacb24f57e6d11213a72a04b1923c7db8dbbd513258a639562e6bb2ed28f093  qwen3vl4b-grpo-62x3.zip' | sha256sum -c - && unzip -n qwen3vl4b-grpo-62x3.zip -d docs/experiments/qwen3-vl-4b
```

下面用一个短问题检查加载和生成。已下载基座时，可把 base 改为本地基座目录，并设置环境变量 `HF_HUB_OFFLINE=1` 离线运行。测试环境使用 torch 2.8.0、transformers 4.57.6、peft 0.17.1 和 accelerate 1.16.0。

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base = "Qwen/Qwen3-VL-4B-Instruct"
adapter = "docs/experiments/qwen3-vl-4b/grpo-adapter"
processor = AutoProcessor.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(
    base, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(model, adapter).eval()
messages = [
    {"role": "user", "content": [{"type": "text", "text": "What is 2+2? Answer with a single number."}]}
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
answer = output[:, inputs.input_ids.shape[1]:]
print(processor.batch_decode(answer, skip_special_tokens=True)[0])
```

上述示例只检查加载和单轮生成。运行论文工具任务还需按下文准备工具环境和离线快照。

## 使用已有实验档案

[文件清单](input_manifest.json)列出路径、长度和 SHA-256。需自行提供原始档案或获准使用的等价输入。此目录包含程序、逐题评分和汇总。基座、SFT 适配器、图片、离线工具快照及原始训练和评测文件需单独取得。含完整历史产物的档案可在原仓库根目录运行 `python docs/experiments/qwen3-vl-4b/prepare.py --verify /path/to/archive`。该命令会读取基座分片，核对引用图片是否存在，并检查云端保存的训练输入摘要和采样顺序。

重新运行时，在新目录中按下表放置输入。只复制输入文件，输出目录留给本次训练，以免复用历史评测或检查点。

| 相对路径 | 内容 |
| --- | --- |
| `local_run/Qwen3-VL-4B-Instruct/` | 基座模型、分词器和处理器 |
| `local_run/release_4b_v2/` | mixed.jsonl、test.jsonl、chart_val.jsonl、chart_test.jsonl |
| `local_run/chartqa/`、`local_run/grpo_local/supplement/images/` | JSONL 引用的图片，保留相对路径 |
| `local_run/grpo_local/pilot/mock_arxiv_snapshot.json` | 通过全部 86 道题预检的离线快照 |
| `data/mock_arxiv_snapshot.json` 和对应的 .manifest.json | 自建工具任务快照及模拟译文标记 |
| `outputs/probe_140/` | full 下的 tool.json、fault.jsonl、chart.jsonl，以及同级的 scores.jsonl 和 summary.json |
| `outputs/paper_4b_v2_sft/final/` | 如从已训练 SFT 开始，提供整个适配器目录 |

ChartQA 子集可用 `python -m expansion.chartqa` 按固定版本抽取，需 curl、PyArrow、Pillow 和数据访问权限。版本号、分片和抽样配额见 [chartqa.py](expansion/chartqa.py)。准备好 `local_run/release_v2/` 中的 expert.jsonl、配套 manifest、candidate/dev/test/long.jsonl 后，可执行 `python -m expansion.prepare_4b` 重建混合集。原始专家数据、离线快照和两轮筛选候选集仍依赖实验档案。

## 单卡运行

在准备好的新目录中使用 Linux、Bash、Python 3.11 和 CUDA。已具备 SFT 权重时直接从第二段开始。

```bash
python -m AgenticArxiv.rl.train_vlm_sft \
  --model local_run/Qwen3-VL-4B-Instruct --data local_run/release_4b_v2/mixed.jsonl \
  --image-root . --output_dir outputs/paper_4b_v2_sft --epochs 2 --batch_size 1 \
  --grad_accum 8 --max_length 4096 --lr 3e-5 --lora_r 32 --lora_alpha 64 \
  --settle_seconds 0 --report_to tensorboard
```

```bash
bash expansion/run_grpo_62x3.sh --check
bash expansion/run_grpo_62x3.sh
```

第一条检查题目和配置。第二条训练完成后自动评测三个阶段，结果写入 `outputs/grpo_62x3/eval/report.md` 和 `offline_*/bench_*`。如主报告已生成、仅需继续离线基准评测，运行 `bash expansion/run_grpo_62x3.sh --benchmark-only`。脚本结束后实例保持开机。

本次整理在 Windows 上校验了已保存的实验记录、离线输入和 CPU 测试。表中数据来自原云端实验。新目录的 CUDA 训练和完整模型推理仍需单独验证。


## 本地复核范围

干净检出目录执行上述 CPU 测试，947 项通过、7 项跳过。用原始专家记录和 ChartQA 重建的 mixed.jsonl 与归档逐字节一致。离线快照通过 86/86 题标准动作回放。自建工具测试集与专家数据、GRPO 训练记录的相同题号数均为 0。图表测试集与两阶段训练记录的相同图片文件名数为 0。这些检查覆盖题号和文件名，未做语义去重。
