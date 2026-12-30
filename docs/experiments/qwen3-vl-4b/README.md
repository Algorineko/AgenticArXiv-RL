# Qwen3-VL-4B experiment results (draft)

This draft records a local experiment based on Qwen3-VL-4B-Instruct. The run used SFT followed by GRPO, without DPO. GRPO used 62 selected prompts (21 tool, 18 fault handling, 23 chart), 4 generations per prompt and 3 epochs: 93 optimizer steps and 744 generated responses.

`report.md` contains results on 200 simulated tool tasks and ChartQA subsets (200 validation and 400 test items). These are different evaluation sets from the repository's published 81-task 8B results. Simulated translated pages are used for tool and parameter evaluation, not real translation quality. Six `bench_*.json` files contain summaries of two runs on the expanded offline benchmark. These expanded tasks include training overlap and must not be treated as an independent held-out evaluation.

The `scripts/` directory preserves the experiment scripts for review; their imports and paths assume the original cloud project layout. Required changes to core modules, input datasets, snapshot, model weights, and exact environment are not included in this draft. The result cannot currently be reproduced from this directory. The complete experiment archive and dependencies need to be prepared before merging.
