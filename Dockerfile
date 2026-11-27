# 训练主线镜像(海光 DCU / DTK-25.04)。
# 基础镜像自带 vendor torch 2.4.1+das 与全套 DTK 运行时,构建时严禁替换。
# DCU 上无 bitsandbytes(仅 CUDA),训练一律走 --no-qlora;入口统一由
# docker/train.sh 以 --entrypoint bash 绕过基础镜像的 docker-entrypoint.sh。
ARG BASE=image.sourcefind.cn:5000/dcu/admin/base/pytorch:2.4.1-ubuntu22.04-dtk25.04-py3.10
FROM ${BASE}

ENV PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    PYTHONUNBUFFERED=1 \
    STORE_BACKEND=memory \
    AA_RL_BLOCK_VLLM=1

WORKDIR /app
COPY . /app

# data/ 里被 gitignore 的运行时文件(快照、生成的 jsonl)需要在容器卷里持久化;
# 先存一份种子副本,train.sh 首次运行时播种到挂载卷
RUN cp -a /app/data /app/.data-seed

# 用镜像内 torch 版本生成约束文件,防止 pip 解析器替换 vendor torch;
# 版本组合为作者在 DCU 上验证过的栈(torch 2.4.1 / transformers 5.14.1 /
# trl 0.29.1 / peft 0.21.2 / accelerate 1.12.0)
# 依赖安装双模式:docker/wheels/ 有 wheels 则密闭离线安装(构建期零网络);
# 为空则回退在线安装(标准 DCU 宿主)。见 docker/wheels/README.md
RUN python3 -c "from importlib.metadata import version; print('torch=='+version('torch'))" > /tmp/constraints.txt
RUN PKGS="transformers==5.14.1 trl==0.29.1 peft==0.21.2 accelerate==1.12.0 \
      datasets>=2.14.0 arxiv requests python-dotenv loguru pydantic>=2.0 fire \
      PyMuPDF>=1.24.0 Pillow pytest tensorboard"; \
    if ls /app/docker/wheels/*.whl >/dev/null 2>&1; then \
      pip install --no-cache-dir --no-index --find-links=/app/docker/wheels \
        -c /tmp/constraints.txt $PKGS; \
    else \
      pip install --no-cache-dir -c /tmp/constraints.txt $PKGS \
        -i https://mirrors.aliyun.com/pypi/simple/ ; \
    fi
# vendor vllm 0.6.2 与 TRL 0.29 不兼容且本镜像用不到（docs/edge-vlm-posttrain.md），
# 卸载以保证 import trl 在无 GPU 环境也能通过（AA_RL_BLOCK_VLLM=1 为双保险）
RUN pip uninstall -y vllm 2>/dev/null || true
# torch 2.4 门面兼容:每个解释器启动时自动执行(仓内模块,镜像内 .pth 挂钩)
RUN printf 'import sys; sys.path.insert(0, "/app"); import AgenticArxiv.rl.torch24_compat as _aa24; _aa24.ensure_torch24_tensor_facade()\n' \
      > /usr/local/lib/python3.10/site-packages/zz-agenticarxiv-torch24.pth
RUN python3 -c "import torch, transformers, trl, peft, accelerate; \
      print('torch', torch.__version__, '| transformers', transformers.__version__, \
      '| trl', trl.__version__, '| peft', peft.__version__)"
