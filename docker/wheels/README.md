# docker/wheels — 离线构建依赖(不入 git)

本目录存放 cp310 的依赖 wheels,使镜像构建**密闭化**(构建期不依赖网络)。
目录本体被 .gitignore 忽略;克隆后按需生成:

```bash
W="--only-binary=:all: -i https://mirrors.aliyun.com/pypi/simple/ \
   --python-version 3.10 --implementation cp --abi cp310 \
   --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --platform linux_x86_64"
# 镜像内 vendor torch 已满足 trl/peft/accelerate 的依赖,刻意不下载 torch 系:
pip3 download -d docker/wheels $W --no-deps \
  "transformers==5.14.1" "trl==0.29.1" "peft==0.21.2" "accelerate==1.12.0"
pip3 download -d docker/wheels $W \
  "datasets>=2.14.0" arxiv requests python-dotenv loguru "pydantic>=2.0" fire \
  "PyMuPDF>=1.24.0" Pillow pytest tensorboard
pip3 download -d docker/wheels $W --no-deps tokenizers safetensors regex pyyaml psutil
rm -f docker/wheels/torch-*.whl docker/wheels/nvidia_*.whl docker/wheels/triton-*.whl
```

有 wheels 时 Dockerfile 走 `--no-index` 离线安装;目录为空时自动回退在线安装
(标准 DCU 宿主可直接构建)。
