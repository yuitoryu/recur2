# Recurrent Transformer on LLaMA-Factory

本仓库用 LLaMA-Factory 做因果语言模型的全参数预训练。模型代码支持普通循环、循环输出加权、Full AttnRes 和 Block AttnRes，训练前从 `model.json` 选择变体和结构。

## 安装

在 WSL 或云端 Ubuntu 的 Bash 终端使用 `uv` 安装。首次检出时运行以下命令。

```bash
git clone --recurse-submodules https://github.com/yuitoryu/recur2.git
cd recur2
bash scripts/setup-wsl.sh
```

已有云端副本时，在仓库根目录更新主仓库、同步子模块地址，再安装依赖。安装脚本会将两个子模块检出到主仓库记录的提交。

```bash
git pull --ff-only
git submodule sync --recursive
bash scripts/setup-wsl.sh
```

训练使用 LLaMA-Factory v0.9.5，benchmark 评测使用 LM Evaluation Harness v0.4.13。安装脚本从两个子模块以 editable 模式安装到同一个 `.venv`。环境使用 Python 3.11、PyTorch 2.8.0 + CUDA 12.8 和 Transformers 4.57.6，需要支持 CUDA 12.8 的 NVIDIA 驱动。可通过 `RECUR_PYTHON` 指定已有的 Python 3.11 路径，或通过 `UV_BIN` 指定 `uv`。

`requirements-wsl.lock` 记录 Ubuntu 26.04、Python 3.11.18 环境中的实际依赖版本。安装脚本会优先使用这个锁定文件。

仓库位于 Windows 挂载盘上时，如果 `uv` 解包遇到缓存重命名权限错误，可把下载缓存放到 WSL 原生文件系统，虚拟环境仍安装在仓库里。

```bash
UV_CACHE_DIR="$HOME/.cache/uv" UV_LINK_MODE=copy bash scripts/setup-wsl.sh
```

## 初始化和训练

从本仓库根目录下载 FineWeb-Edu 分片、转换数据并初始化模型。可换用自己的 `model.json`。

```bash
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_XET=1
.venv/bin/python -B scripts/download_data.py
.venv/bin/python -m recur_model.convert_data
.venv/bin/python -m recur_model.prepare configs/attnres-50m.json artifacts/attnres-50m --cutoff-len 2048
```

下载脚本默认将最多 20 亿训练 token 和 1000 万验证 token 分别写入 `data/train` 和 `data/valid`。用 `--tokens` 和 `--valid-tokens` 修改下载量，`--valid-tokens 0` 跳过验证集下载。转换脚本默认从 `data/` 读取分片，将结果写入 `artifact/data/fineweb-edu/`。

将以下配置保存为 `train.yaml`，再运行 `.venv/bin/python -m recur_model.train train.yaml`。只转换了训练集时，省略 `eval_dataset` 和 `do_eval`。

```yaml
model_name_or_path: artifacts/attnres-50m
trust_remote_code: true
train_from_scratch: true
stage: pt
finetuning_type: full
do_train: true
do_eval: true
dataset_dir: artifact/data/fineweb-edu
dataset: fineweb_edu_train
eval_dataset: fineweb_edu_valid
cutoff_len: 2048
output_dir: runs/attnres-50m
```

`prepare` 生成包含 `config.json`、模型代码和 GPT-2 tokenizer 的目录。它接受 `--tokenizer` 指定已有的本地 tokenizer。训练入口读取 LLaMA-Factory YAML 和 `key=value` 覆盖项，先校验 `cutoff_len`，再调用 LLaMA-Factory 的训练工作流。已生成的目录也可交给原生 `llamafactory-cli train`。

`recur_pattern` 每项为 `[独立层数, 执行次数]`。同一组的层权重跨轮共享，Full/Block AttnRes 的查询和归一化参数按轮独立。Block AttnRes 的 `block_size` 以 attention/FFN 子层为单位，块边界跨组连续计数。改变结构后，使用新的输出目录生成配置。

### 带残差缩放的普通循环模型（无 AttnRes）

`RecurrentTransformerScaled`（`variant: scaled_plain`）使用普通加法残差，不含 residual attention 或历史聚合。每层执行 `x = x + scale * Attention(LN(x))`，再执行 `x = x + scale * FFN(LN(x))`（保留 dropout）。缩放规则与下方 scaled Block AttnRes 相同：循环组使用 `residual_scale_base / (N_group * sqrt(L_group / residual_depth_base))`，执行一次的组系数为 1；每轮系数相同。

`RecurrentTransformerScaledRepeat` 是独立的模型类。在模型 JSON 中设置 `"use_model": "RecurrentTransformerScaledRepeat"` 和可选的正整数 `"loop_multiplier": 5`（默认 1）。模型构造时将每个循环组的轮数乘以倍率，单次组仍执行一次。r2 在倍率 5 下运行 10 轮，每轮仍使用按原始 2 轮计算的残差系数。lm-eval 加载该模型的 checkpoint 时可以覆盖倍率：

```bash
.venv/bin/lm-eval run --model hf --model_args "pretrained=$checkpoint,trust_remote_code=True,backend=causal,loop_multiplier=5" --tasks hellaswag
```

下面的基础版示例为 12 层、4 轮，attention 和 FFN 分支系数均为 1/4：

```bash
.venv/bin/python -m recur_model.prepare configs/scaled-plain.json artifacts/scaled-plain --cutoff-len 2048
```

将训练 YAML 的 `model_name_or_path` 设为 `artifacts/scaled-plain`，使用普通训练入口。这里只实现 Loop-μP 的分支缩放，未实现完整的初始化和优化器参数化。

### 带残差缩放的 Block AttnRes

新变体 `scaled_block_attnres`（JSON 中的 `use_model` 为 `RecurrentTransformerScaledBlockAttnRes`）保留 Block AttnRes 的历史聚合，按组缩放：仅对执行次数大于 1 的组，在每次 attention 和 FFN 输出加入历史、累加到块之前乘以 `a / (N_group * sqrt(L_group / L_base))`。`N_group` 和 `L_group` 是当前组的执行次数和独立层数，不使用全模型层数。`a` 和 `L_base` 分别由 `residual_scale_base`（默认 1）和 `residual_depth_base`（默认 12）设置。执行一次的组始终使用系数 1。每轮使用相同系数，不缩放初始 embedding，也不在循环边界重新缩放历史。

例如 `[[2,1],[6,3],[2,1]]` 配合 `residual_scale_base: 1.0`、`residual_depth_base: 6`，三个组的系数依次为 `1, 1/3, 1`。修改外层数量不会改变中间组的系数。此规则替代此前使用全模型深度的规则；旧目录已复制的代码不会自动更新，使用新代码重新 prepare 到新目录，并把 reference depth 改为目标循环组的参考层数。

示例配置为 12 层、4 轮，每个分支乘以 1/4：

```bash
.venv/bin/python -m recur_model.prepare configs/scaled-block-attnres.json artifacts/scaled-block-attnres --cutoff-len 2048
```

随后将训练 YAML 的 `model_name_or_path` 设为 `artifacts/scaled-block-attnres`。新变体使用普通训练入口；现有独立 Liger 实验入口仍只支持原始 `block_attnres`。

这是将 [Loop-μP](https://arxiv.org/abs/2606.18524) 的分支缩放应用到 Block AttnRes 的实验变体，未实现论文完整的初始化和优化器参数化，也不代表其理论保证适用于 AttnRes 或多组循环。原有模型变体不启用此缩放。

示例沿用 50,257 个 GPT-2 token，并复用 EOS 作为 padding。LLaMA-Factory v0.9.5 的 PT collator 会把所有与 pad ID 相同的目标标为忽略，因此此配置的 loss/PPL 不计 EOS。批量生成请使用左 padding 并传入 `attention_mask`。生成会重算完整上下文，使用 `use_cache=False`。

训练保存的 checkpoint 包含用于重建模型的配置和代码。用 `AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=True)` 直接载入模型。LLaMA-Factory 从 checkpoint 开始一项新训练时，使用 checkpoint 作为 `model_name_or_path` 并设 `train_from_scratch: false`。恢复同一项训练时，保留原 YAML 和训练计划，并用 `resume_from_checkpoint` 指定要恢复的 checkpoint。

## Benchmark 评测

在仓库根目录运行。将 `checkpoint` 指向含模型权重和 tokenizer 的训练输出目录。下面用 HellaSwag 的 5 道题验证 checkpoint 能否加载和评分。

```bash
export HF_HOME="$PWD/.cache/huggingface"
checkpoint="$PWD/runs/attnres-50m"

.venv/bin/lm-eval run \
  --model hf \
  --model_args "pretrained=$checkpoint,trust_remote_code=True,backend=causal,dtype=float32" \
  --tasks hellaswag \
  --num_fewshot 0 \
  --limit 5 \
  --batch_size 1 \
  --device cuda:0 \
  --output_path runs/lm-eval/hellaswag-smoke \
  --log_samples
```

lm-eval 会读取 checkpoint 的上下文上限，给每道题的四个续写选项计算对数似然。结果 JSON 包含准确率，样本 JSONL 保存每道题的输入、答案和分数。正式评测时去掉 `--limit 5` 并使用独立的输出目录。可以用 `--tasks mmlu ceval-valid cmmlu` 运行这些多选任务，按实验协议设置 few-shot 数。GSM8K 等生成任务需要另行适配，因为 lm-eval 的 HF 生成后端会启用本模型不支持的 KV cache。

### 批量评估最新 checkpoint

在 `scripts/eval_runs.sh` 顶部修改 `runs_dir`，然后在仓库根目录运行。

```bash
bash scripts/eval_runs.sh --dry-run
bash scripts/eval_runs.sh
```

脚本按数字步数选取各 run 下最大的 `checkpoint-<step>`。如果最终模型直接保存在 run 目录，也会识别。使用 `mmlu commonsense_qa hellaswag piqa arc_easy`，统一设为 1-shot、batch size 16、`cuda:0`、`float32` 并保存样本。结果写入 `<runs>/lm-eval/<run>/eval/`。遇到缺失 checkpoint 或评估失败时会继续处理其余 run，最后返回非零退出码。

### 提前退出模型的 benchmark

在 WSL 仓库根目录运行。项目入口注册 `recur-early-exit` 后端，并把 `exit_after_loop` 传入每次选项评分的 forward。下例用同一个六轮 checkpoint 比较零轮、三轮和六轮。

```bash
export HF_HOME="$PWD/.cache/lm-eval-hf"
checkpoint=/mnt/f/recur2/runs/neo_fsr6/checkpoint-25399
for r in 0 3 6; do
  .venv/bin/python -m recur_model.lm_eval_early_exit run \
    --model recur-early-exit \
    --model_args "pretrained=$checkpoint,exit_after_loop=$r,dtype=float32" \
    --tasks hellaswag --num_fewshot 0 --batch_size 1 --device cuda:0 \
    --output_path "runs/lm-eval/neo_fsr6/hellaswag-loop$r" --log_samples
done
```

快速检查可加 `--limit 5`。省略 `exit_after_loop` 时跑满 checkpoint 的轮数。适用于 `rx`、`neo_fsrx` 的多选和对数似然任务；不同轮数如启用 `--use_cache`，应指定不同的响应缓存路径。HellaSwag 可比较 `acc` 和按续写长度归一化的 `acc_norm`。

`exit_after_loop=0` 跳过所有 Transformer 层，以 token embedding 和位置 embedding 的和预测下一 token。Neo-FSR 的输出 AttnRes 此时只有一个来源，直接读出该表示。验证集 loss 和 perplexity 评估也支持 `python -m recur_model.evaluate_early_exit` 的 `--exit-after-loop 0`。

## R2 和 Neo-FSR2 逐倍率评测

在仓库根目录执行以下命令。脚本先跑 R2（batch 32），再跑 Neo-FSR2（batch 16），各自从 ×2 跑到 ×6。每个倍率独立加载模型，使用 lm-eval 的常规似然评分，完成后立即写入 `runs/lm-eval/<模型名>-repeat/5shot-seed0/x<倍率>/results_<时间戳>.json`。

```bash
.venv/bin/python -m recur_model.eval_repeat_serial
```

默认读取 `runs/r2` 和 `runs/neo_fsr2`。可用 `--r2 <目录> --neo-fsr2 <目录>` 指定 checkpoint。默认评测 MMLU、PIQA、CommonsenseQA、HellaSwag、ARC-Easy，使用 float32、5-shot、seed 0。添加 `--dry-run` 查看顺序。中断后可指定剩余组合，例如 `--models neo_fsr2 --multipliers 4 5 6`。使用 `--tasks piqa --limit 2` 做小样本检查时，结果单独存入 `5shot-seed0/limit-2/` 下。

## Neo-FSR 多倍率联合评测

在 Linux 或 WSL 仓库根目录运行，默认读取 `runs/neo_fsr2`、`runs/neo_fsr4` 或 `runs/neo_fsr6` 中的最终权重。云端若使用其他环境，设置 `RECUR_PYTHON=python` 使用当前环境。用 `--checkpoint /path/to/checkpoint-24880` 指定含权重、配置和 tokenizer 的目录。

```bash
bash scripts/eval_neo_repeat.sh neo_fsr2 1 2 3 4 5 6 --tasks piqa --limit 2
bash scripts/eval_neo_repeat.sh neo_fsr2 1 2 3 4 5 6
```

每批输入只跑到最大倍率。Neo-FSR2 在第 2、4、6、8、10、12 轮分别读出并打分，共执行 12 轮。每个周期按训练顺序复用 AttnRes 参数，保留全部历史和训练时的残差缩放。可只传所需倍率，如 `1 3 6`。

默认用 CUDA、float32、5-shot、seed 0 测试 MMLU、PIQA、CommonsenseQA、HellaSwag 和 ARC-Easy。默认 batch size 为 1，可用 `BATCH_SIZE=2` 或 `--batch-size 2` 调整。各倍率结果保存在 `runs/lm-eval/<模型名>-repeat/5shot-seed0/x<倍率>/`，小样本测试在倍率目录前另加 `limit-<数量>/`。

## 逐层与逐循环输出评估

在训练时使用的工作目录运行以下命令。两个位置参数分别指向训练配置目录（默认读取其中的 `train.yaml`）和 LLaMA-Factory 的 run 目录。脚本从步数最大的 `checkpoint-<step>` 加载模型结构、权重和 tokenizer，支持 `RecurrentTransformer`、`RecurrentTransformerScaled`、`RecurrentTransformerBlockAttnRes` 和 `RecurrentTransformerScaledBlockAttnRes`。

```bash
.venv/bin/python -m recur_model.evaluate_outputs configs/my-experiment runs/my-experiment \
  --layers --loops --batch-size 4 --output-dir runs/my-experiment/analysis
```

默认 batch size 为 1，验证集按 LLaMA-Factory 预训练规则 packing，每个打包序列算一个样本。`--no-packing` 按单条输入评估。`--train-yaml FILE` 指定训练配置，`--compile` 启用逐层编译。省略 `--output-dir` 时，结果写入 run 目录。

至少指定一项测量位置。单独传 `--layers` 测层间变化，文件名以 `-layers.jsonl` 结尾；单独传 `--loops` 测轮间变化，文件名以 `-loops.jsonl` 结尾。两项同时传入时使用 `output_differences-<step>.jsonl`。

`output_differences-<step>.jsonl` 每行包含一个样本的序号、数据集名、有效 token 数及比较结果。组、轮、层序号从 1 开始。每组内记录同一轮相邻层（`adjacent_layers`）、相邻轮末（`adjacent_loops`）和相对首轮末（`from_first_loop`）的变化。`tokenwise` 对每个有效 token 计算相对 L2 距离，`whole` 对整个有效序列计算相对 Frobenius 距离，两者均以较早输出的范数加 `1e-8` 作分母。

每条比较还使用同一对输出计算 FP32 余弦相似度。`tokenwise_cosine` 按顺序记录每个有效 token 的两个隐藏向量的余弦。`whole_cosine` 对单个样本的两个有效 token 矩阵计算 Frobenius 内积，再除以两矩阵的 Frobenius 范数乘积。任一范数为零时对应余弦记为 0。

使用 `--loops` 时，每组额外记录 `first_loop_input`，比较该组首轮实际输入与首轮结束的表示，仅输出两项余弦指标。这条记录的 `from_loop=0` 表示首轮输入，`to_loop=1` 表示首轮输出。两种轮间余弦图都使用这条记录作为 Loop 1 的值。用旧 JSONL 出图时，轮间余弦图从已有数据的轮次开始。

加上 `--cosine-only` 时只计算并输出两项余弦指标，文件名以 `-cosine.jsonl` 结尾。

`--even-ffn` 比较每轮相邻两个偶数层的 FFN 分支输出，包括模型实际应用的残差缩放。10 层时依次比较 2→4、4→6、6→8、8→10。在 Block AttnRes 的 `block_size=4` 配置中，每个采样点恰好对应一个 block 的收尾 FFN。该选项可单独运行，也可以和 `--layers --loops` 合用。结果记录为 `even_ffn`，默认同时包含距离与余弦指标。

两种 Block AttnRes 的评估要求 `recur_pattern=[[L,R]]`，每轮执行全部 L 层。`block_size` 必须为偶数，且 L 能被 `block_size / 2` 整除，确保每轮封闭完整的块。脚本在加载权重和验证集之前检查这三个条件。

逐层取写入历史的 FFN 分支张量，包含模型的残差缩放。逐轮取下一轮首层 `norm1` 的输入，即该层用自己的 AttnRes 查询读出的张量。最后一轮取 `final_norm` 的输入。`--compile` 在这两种模型上编译自注意力和 FFN 的线性层，采集点在编译区域外。

### 批量采集和绘图

在 WSL 的仓库根目录运行，依次传入 runs 目录和输出目录。

```bash
.venv/bin/python -m recur_model.collect_output_results /mnt/f/recur2/runs /mnt/f/recur2/output-comparison
```

脚本对 `r2`、`r4`、`r6`、`neo_fsr2`、`neo_fsr4`、`neo_fsr6` 各评测一次，使用各 run 中步数最大的 checkpoint，或直接保存在 run 目录里的最终模型。每组评测开启相邻层、轮间和偶数层 FFN 比较，同时记录逐 token 和整段序列的距离及余弦相似度。图保存到指定目录的 `png/<模型>/` 和 `svg/<模型>/`。脚本按模型依次处理，每个模型的图全部写入后，先删除本次评测的 JSONL，再开始下一个模型。绘图或保存失败时，批处理停止，当前模型的 JSONL 保留在 `jsonl/<模型>/run-*/` 供重新出图。加 `--no-compile` 可关闭编译。

加 `--no-even-ffn` 可跳过偶数层 FFN 的采集和绘图，只输出相邻层及轮间比较。

### Distance plot conventions

Generate the English distance figures from an existing evaluation file.

```bash
.venv/bin/python -m recur_model.plot_output_distances \
  /mnt/f/recur2/runs/neo_fsr6/output_differences-25399.jsonl \
  --output-dir runs/neo_fsr6/analysis/distance-plots-25399
```

By default, figures go in `analysis/<input stem>/` alongside the input file. Layer-only and loop-only inputs generate the corresponding figures. Runs with multiple recurrent groups write a figure set per group.

Token positions and loop numbers are one-based. All tokenwise distance and cosine figures display positions 2 through the penultimate token with their original numbering.

| Comparison | Tokenwise figure | Whole-sequence figure |
|---|---|---|
| Loop end vs. first loop end | One curve per later loop. | Plot the sample mean of `whole` against loop number. Loop 1 has self-distance zero. |
| Loop end vs. previous loop end | One curve per consecutive loop pair. | Plot the sample mean of `whole` against loop number. Use zero as the loop 1 reference point. The first measured pair ends at loop 2. |
| Adjacent layers within a loop | Use one panel per loop and one curve per adjacent layer pair. Scale each panel to the displayed values. | Plot the sample mean of `whole` against layer pair, with one curve per loop. |

For tokenwise means, group samples by comparison and token position, using only samples containing that position. For whole-sequence means, use each sample’s relative Frobenius distance over all valid tokens, including position 1. In each group, discard nonfinite values, compute quartiles on the finite values, and average the values at or below `Q3 + 3 × (Q3 − Q1)`.

Use Matplotlib with short English titles, English labels, solid lines and linear axes. Put the checkpoint on a separate line below the title. Export each figure as a 320 DPI PNG and an SVG.

## FlashAttention-2

在 WSL 安装与本项目 PyTorch 匹配的官方 wheel，然后在 LLaMA-Factory YAML 中设置 `flash_attn: fa2` 和 `bf16: true`。也可以在 CUDA 上使用 `fp16: true`。

```bash
bash scripts/setup-wsl.sh --fa2
.venv/bin/python -m recur_model.train train.yaml output_dir=runs/attnres-50m-fa2 flash_attn=fa2 bf16=true
```

四种模型的时序自注意力及循环加权的路由层都使用 Transformers 的 FA2 后端。带 padding 时用变长内核保留每条序列的边界，包含全 padding 行的批次回到带掩码的 PyTorch 实现。AttnRes 的跨层聚合沿用原来的计算。

如果模型目录是添加 FA2 前生成的，用原 `model.json` 和当前 `prepare` 生成一个新目录，再用它作为 `model_name_or_path`。继续同一项训练时，可通过 `resume_from_checkpoint` 读取旧 checkpoint 的权重和训练状态。
