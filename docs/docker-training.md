# Docker 训练主线（海光 DCU / DTK-25.04）

只为训练主线（SFT → DPO → GRPO）提供容器化启动；不含 Web UI。基础镜像
`image.sourcefind.cn:5000/dcu/admin/base/pytorch:2.4.1-ubuntu22.04-dtk25.04-py3.10`
自带 vendor torch 2.4.1+das 与全套 DTK 运行时；镜像构建时通过 constraints 锁死
vendor torch，再安装作者在 DCU 上验证过的栈：transformers 5.14.1 / trl 0.29.1 /
peft 0.21.2 / accelerate 1.12.0。

## 硬件与宿主要求

- 海光 DCU（K100/BW100 系，DTK-25.04 配套驱动 + `/opt/hyhal`）
- Docker ≥ 20.10（无需 compose / buildx）；`/dev/kfd` 与 `/dev/dri` 直通
- 宿主侧无需装任何 ROCm/DTK 用户态组件

## 快速开始

```bash
docker/train.sh build            # 构建镜像（首次 ~分钟级，基础镜像 5.4GB）
docker/train.sh smoke            # 端到端冒烟：快照 → SFT 数据 → SFT 30 步 → 校验产物
docker/train.sh shell            # 进入带 DCU 的交互 shell
```

`smoke` 会现场下载 `Qwen/Qwen2.5-0.5B-Instruct`（走 `HF_ENDPOINT=hf-mirror.com`，
已内置）并跑 30 步 SFT；冒烟通过后按阶段训练：

```bash
docker/train.sh sft   --data data/sft/sft_v3_train_mix.jsonl     # 正式数据需 manifest
docker/train.sh dpo   --model outputs/sft_qlora/final
docker/train.sh grpo  --model outputs/dpo/final --max_turns 4
```

`sft|dpo|grpo` 子命令自动前置 `--no-qlora`（DCU 上无 bitsandbytes；QLoRA 是
CUDA-only 路径），`sft` 另默认 `--optim adamw_torch`。其余参数原样透传。

## 数据与输出落盘

运行时目录在宿主 `.dcu-run/` 下（bind mount 进容器，产物直接落在宿主文件系统；
目录自动创建，data 首次运行自动从镜像内种子播种）：

| 宿主目录 | 容器路径 | 内容 |
| --- | --- | --- |
| `.dcu-run/data` | `/app/data` | 快照、生成的训练数据 |
| `.dcu-run/outputs` | `/app/outputs` | checkpoints / final / manifest |
| `.dcu-run/hf` | `/hf-cache` | HF 模型缓存 |

查看产物位置：

```bash
docker/train.sh export    # 输出 .dcu-run/outputs 的宿主路径
```

## 环境变量

- 选卡：`HIP_VISIBLE_DEVICES=0,1 docker/train.sh sft …`（海光选卡用 HIP，不是 CUDA）
- API key（仅 API rollout / benchmark api 后端需要，本地训练不需要）：
  已在宿主 shell 设置的 `LLM_API_KEY` / `LLM_BASE_URL` / `MODEL` / `TYPESAFE_API_KEY`
  会自动透传进容器

## 已知限制

- 无 QLoRA：bitsandbytes 仅支持 CUDA；DCU 路径为全参（`--no-qlora`）或 bf16 LoRA
- 无 vllm / flash-attn / DeepSpeed：das 构建不可用，attention 走 sdpa
- VLM 训练（`train_vlm_sft` 等）镜像内可用，但需自行挂载模型权重（大文件不入镜像）
- 多卡 DDP：`configs/accelerate/ddp_2gpu.yaml` 可用 `accelerate launch` 进入
  （`docker/train.sh run accelerate launch …`）；FSDP 需要 torch ≥ 2.6，DTK 2.4.1 不可用
- 镜像构建为密闭（hermetic）模式：全部依赖 wheels 存于 `docker/wheels/` 并离线安装，
  构建期不依赖任何网络；后续升级依赖时用 `docker/wheels/README.md` 里的命令重新下载
