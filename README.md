# Cross-Family Latent Communication Scaffold

这个仓库是一个 **HF backend、双模型、严格免训练** 的最小代码骨架，用来验证：

> 两个来自不同 family 的 decoder-only 模型，是否可以通过固定语义锚点 `anchor basis` 进行潜层通信。

当前代码已经实现：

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

- Python `3.10` 到 `3.13`
- `torch`
- `transformers`
- `accelerate`

不要直接用 Python `3.14 alpha` 跑这套代码。当前 `pyproject.toml` 已将目标环境限制为 `3.10-3.13`。

## 推荐的第一次运行配置

第一次 smoke test 的目标不是刷分，而是确认整条链路能跑通：

- basis 能成功构建
- slot 能选出来
- packet 能编码 / 解码
- soft prefix 不会把 receiver 直接打崩
- probe gate 能正常 accept / reject

因此第一次建议用 **更小、更容易加载** 的跨 family 模型对：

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

## 安装

```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

如果你的机器没有 `py -3.12`，把它替换成你本机已经安装好的 Python `3.10-3.13` 可执行程序即可。

## 第一次 Smoke Test

第一次建议先只跑：

- `NoComm`
- `LatentComm`

先不跑 `TextComm`
先不跑 `Oracle`
先不加负对照

这样最省资源，也最适合验证工程链路。

命令如下：

```
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --dataset-type privileged_qa `
  --dataset-path data/privileged_qa_demo.jsonl `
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

这条命令使用的是当前仓库自带的 demo 数据集 [privileged_qa_demo.jsonl](./data/privileged_qa_demo.jsonl)。

## 跑通后建议的第二条命令

如果第一次 smoke test 没报错，第二步就应该把负对照打开：

```
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-0.5B-Instruct `
  --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 `
  --dataset-type privileged_qa `
  --dataset-path data/privileged_qa_demo.jsonl `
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

```
python -m src.eval.run_pairwise_anchor `
  --sender-model Qwen/Qwen2.5-1.5B-Instruct `
  --receiver-model google/gemma-2-2b-it `
  --dataset-type privileged_qa `
  --dataset-path data/privileged_qa_demo.jsonl `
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
