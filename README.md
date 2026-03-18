# Cross-Family Latent Communication Scaffold

这个仓库是一个 HF backend、双模型、严格免训练的最小代码骨架，用来验证：

> 两个来自不同 family 的 decoder-only 模型，是否可以通过固定语义锚点 `anchor basis` 进行潜层通信。

当前已经实现：

- HF causal LM 封装
- anchor bank 与 basis 构建 / 缓存
- sender slot 选择
- sender `latent -> sparse anchor packet`
- receiver `packet -> communication embeddings`
- `soft prefix` 注入
- `probe gate`
- `NoComm / TextComm / LatentComm / Oracle`
- `anchor_shuffle / random_basis / zero_packet / random_slot` 负对照

配套方案文档见 [跨family潜层通信验证方案.md](./跨family潜层通信验证方案.md)。

## 环境要求

建议使用：

- Windows PowerShell
- Python `3.10` 到 `3.13`
- `torch`
- `transformers`
- `accelerate`

不要直接用 Python `3.14 alpha` 跑这套代码。当前 [pyproject.toml](./pyproject.toml) 已将目标环境限制为 `3.10-3.13`。

## 推荐的第一次运行配置

第一次 smoke test 的目标不是刷分，而是确认整条链路能跑通：

- basis 能成功构建
- slot 能选出来
- packet 能编码 / 解码
- soft prefix 不会把 receiver 直接打崩
- probe gate 能正常 accept / reject

因此第一次建议用更小、更容易加载的跨 family 模型对：

- Sender: `Qwen/Qwen2.5-0.5B-Instruct`
- Receiver: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

这组不是论文最终推荐组合，但很适合第一次 smoke test。

如果第一次 smoke test 跑通，再切到更有说服力的组合：

- Sender: `Qwen/Qwen2.5-1.5B-Instruct`
- Receiver: `google/gemma-2-2b-it`

注意：

- 第一次运行会从 Hugging Face 下载模型
- 如果模型需要你接受 license 或登录 HF，请先执行 `huggingface-cli login`
- 当前骨架还没有接入 4-bit / 8-bit 量化，因此如果显存紧张，优先先跑小模型对

## 指定 Hugging Face 下载目录

如果你不想把模型下载到默认缓存目录，推荐在运行前先设置环境变量。

PowerShell 当前会话里临时设置：

```powershell
$env:HF_HOME = "D:\hf_cache"
```

更细一点也可以只指定模型缓存目录：

```powershell
$env:HF_HUB_CACHE = "D:\hf_cache\hub"
```

如果后面会用到 `datasets` 库，也可以一起设置：

```powershell
$env:HF_DATASETS_CACHE = "D:\hf_cache\datasets"
```

如果你想让它以后都默认生效，可以执行：

```powershell
[System.Environment]::SetEnvironmentVariable("HF_HOME", "D:\hf_cache", "User")
```

然后重新打开一个 PowerShell 会话。

## 安装

PowerShell 下推荐这样建环境：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

如果你的机器没有 `py -3.12`，把它替换成你本机已经安装好的 Python `3.10-3.13` 可执行程序即可。

## 数据集选择

现在评测入口支持三种方式指定数据集：

1. 选择内置数据集名
2. 指定自定义数据集路径
3. 指定一个可下载数据集，让代码自动下载并转换后再使用

查看当前内置数据集：

```powershell
python -m src.eval.run_pairwise_anchor --list-datasets
```

查看当前支持下载的数据集：

```powershell
python -m src.eval.run_pairwise_anchor --list-downloadable-datasets
```

当前内置了一个 smoke test 用数据集：

- `privileged_qa_demo`

当前支持直接下载的数据集：

- `gsm8k`

如果你要使用内置数据集，直接写：

```powershell
--dataset privileged_qa_demo
```

如果你要使用自己的数据集，继续用：

```powershell
--dataset-path your_dataset.jsonl --dataset-type privileged_qa
```

如果你要让代码自动下载并使用一个支持的数据集，写：

```powershell
--download-dataset gsm8k --download-config main --download-split test
```

下载后的转换结果会默认缓存到：

```text
artifacts/downloaded_datasets
```

你也可以改成自己的目录：

```powershell
--downloaded-dataset-dir D:\experiment_datasets
```

约束是：

- `--dataset`、`--dataset-path`、`--download-dataset` 三选一
- 使用 `--dataset-path` 时，必须同时提供 `--dataset-type`

## 第一次 Smoke Test

第一次建议先只跑：

- `NoComm`
- `LatentComm`

先不跑 `TextComm`
先不跑 `Oracle`
先不加负对照

这样最省资源，也最适合验证工程链路。

PowerShell 命令如下：

```powershell
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --dataset privileged_qa_demo `
  --output-dir artifacts/runs/smoke_qwen_to_tinyllama `
  --basis-cache-dir artifacts/anchors `
  --max-samples 3 `
  --slot-count 4 `
  --slot-span 3 `
  --topk-anchor 8 `
  --l1-lambda 0.01 `
  --prefix-scale 0.5 `
  --probe-tau 0.0 `
  --max-new-tokens 24 `
  --skip-text-comm `
  --skip-oracle
```

如果你还想顺手指定模型下载目录，可以把环境变量和运行命令放在一起：

```powershell
$env:HF_HOME = "D:\hf_cache"
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --dataset privileged_qa_demo `
  --output-dir artifacts/runs/smoke_qwen_to_tinyllama `
  --basis-cache-dir artifacts/anchors `
  --max-samples 3 `
  --slot-count 4 `
  --slot-span 3 `
  --topk-anchor 8 `
  --l1-lambda 0.01 `
  --prefix-scale 0.5 `
  --probe-tau 0.0 `
  --max-new-tokens 24 `
  --skip-text-comm `
  --skip-oracle
```

## 跑通后建议的第二条命令

如果第一次 smoke test 没报错，第二步就应该把负对照打开：

```powershell
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --dataset privileged_qa_demo `
  --output-dir artifacts/runs/smoke_qwen_to_tinyllama_controls `
  --basis-cache-dir artifacts/anchors `
  --max-samples 3 `
  --slot-count 4 `
  --slot-span 3 `
  --topk-anchor 8 `
  --l1-lambda 0.01 `
  --prefix-scale 0.5 `
  --probe-tau 0.0 `
  --max-new-tokens 24 `
  --skip-text-comm `
  --skip-oracle `
  --negative-controls anchor_shuffle random_basis zero_packet random_slot
```

## 更有说服力的首轮实验配置

当小模型 smoke test 跑通后，可以切换到更接近论文首轮验证的配置：

```powershell
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-1.5B-Instruct `
  --receiver-model google/gemma-2-2b-it `
  --dataset privileged_qa_demo `
  --output-dir artifacts/runs/qwen15b_to_gemma2b `
  --basis-cache-dir artifacts/anchors `
  --max-samples 3 `
  --slot-count 4 `
  --slot-span 3 `
  --topk-anchor 8 `
  --l1-lambda 0.01 `
  --prefix-scale 0.5 `
  --probe-tau 0.0 `
  --max-new-tokens 24 `
  --negative-controls anchor_shuffle random_basis zero_packet random_slot
```

## 自定义数据集示例

如果你有自己的 `privileged_qa` 数据，可以这样运行：

```powershell
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --dataset-path data/my_privileged_qa.jsonl `
  --dataset-type privileged_qa `
  --output-dir artifacts/runs/custom_privileged_qa `
  --basis-cache-dir artifacts/anchors `
  --max-samples 20
```

## 下载并使用数据集示例

如果你希望像 LatentMAS 一样，直接指定一个要下载的数据集并立刻使用，当前可以这样跑 GSM8K：

```powershell
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --download-dataset gsm8k `
  --download-config main `
  --download-split test `
  --downloaded-dataset-dir artifacts/downloaded_datasets `
  --output-dir artifacts/runs/gsm8k_download_smoke `
  --basis-cache-dir artifacts/anchors `
  --max-samples 10 `
  --slot-count 4 `
  --slot-span 3 `
  --topk-anchor 8 `
  --l1-lambda 0.01 `
  --prefix-scale 0.5 `
  --probe-tau 0.0 `
  --max-new-tokens 24 `
  --skip-text-comm
```

这条命令会做两件事：

1. 从 Hugging Face 下载 `gsm8k/main`
2. 把它转换成当前实验框架使用的 `gsm8k_small` 风格 JSONL，再开始评测

目前下载型数据集支持还是第一版，当前先实现了：

- `gsm8k`

## 运行后会生成什么

每次运行结束后，`--output-dir` 下会至少出现：

- `basis_report.json`
- `records.jsonl`
- `summary.json`

其中：

- `basis_report.json`：anchor basis 的基础自检结果
- `records.jsonl`：每个样本、每种方法的详细输出
- `summary.json`：方法级平均分与 `negative_transfer_rate`

## 当前代码边界

这版骨架故意保持简单，目前还没有做：

- vLLM
- 多智能体大于 2
- learned projector
- learned gate
- KV cache 注入
- 量化加载
- 更强的日志可视化

如果你接下来要继续推进，最自然的顺序是：

1. 先把上面的第一条 smoke test 命令跑通
2. 再打开负对照
3. 再换到更强的跨 family 模型对
4. 再把 demo 数据换成 20 到 50 条你自己的 `privileged_qa` 数据
