# 浅层通信实验总结

## 目标
这轮工作不是追求 `LatentComm` 平均分领先，而是判断当前仓库的异构模型浅层通信链路是否真的存在，并把失败原因收敛到可解释范围内。

## 本轮实际做了什么
1. 修复了运行链路中的 GPU / mixed precision 问题，避免因为 dtype 和设备错误把实验结论污染掉。
2. 改造了 `privileged_qa` 提示词，让 receiver 明确扮演“继续 sender 隐藏选择”的角色，并改成 chat message 形式以匹配 instruct/chat 模型。
3. 增加了 4 组证据导向的数据集：
   - `data/latent_signal_probe.jsonl`：同一公开上下文，不同隐藏答案字段。
   - `data/latent_option_probe.jsonl`：把隐藏字段映射到 `A/B/C/D/E`。
   - `data/latent_pure_channel.jsonl`：只保留语义类型和固定映射，尽量隔离 latent channel。
   - `data/latent_option_semantic_probe.jsonl`：只保留字段语义，不在私有证据里显式写答案字母。
4. 对 receiver 做了最小服从性探针。`TinyLlama/TinyLlama-1.1B-Chat-v1.0` 连“只输出一个字母 B”都不稳定，因此不适合作为证据实验里的接收端。`HuggingFaceTB/SmolLM2-1.7B-Instruct` 能稳定 obey 简单 one-token 指令，因此后续证据实验主要改用它。
5. 除了最终 `records.jsonl`，还做了直接 next-token logit 分析，比较真实 latent prefix、zero packet、random basis 对正确候选字母概率的影响。

## 实验逻辑
1. 先跑 smoke test 和负对照，确认 `basis -> packet -> soft prefix -> generation` 整条链路可运行。
2. 再构造 paired probe：同一 `public_context`，只改变 `private_evidence` 中要求延续的隐藏字段；如果 `B` 的输出会随隐藏字段切换，才可能说明通信存在。
3. 再加 `TextComm` 和 `Oracle` 上界。如果这两条都不工作，说明任务或 receiver 本身有问题，不能拿来评估 latent 通信。
4. 最后绕开 greedy 输出，直接检查 `B` 对候选字母 `A/B/C/D/E` 的 next-token logprob 是否会被真实 latent packet 正向拉动。

## 关键结果
- `artifacts/runs/qwen_to_tinyllama_full_controls/`：工程链路跑通，但 `LatentComm` 与负对照都没有带来有效增益。
- `artifacts/runs/evidence_option_smol_sharp/`：这是本轮最有信息量的一组。`Oracle = 1.0`，`TextComm = 0.5`，`NoComm = 0.125`，`LatentComm = 0.125`。这说明任务本身有效，显式通信有效，但 latent 通信没有超出无通信基线。
- `artifacts/runs/optsem_smol_sharp/` 与 `artifacts/runs/optsem_smol_strong/`：paired probe 中 `NoComm` 和 `LatentComm` 的配对切换数都是 `0/4`，也就是同一公开上下文下，latent 没有让 receiver 跟着隐藏字段切换答案。
- 直接 logit 分析的结论更明确：真实 latent packet 对正确字母的平均 logprob 提升约为 `-0.094`，`zero packet` 约为 `-15.375`，`random basis` 约为 `+0.056`。这说明前缀注入会影响分布，但真实 latent packet 没有表现出比随机前缀更稳定的定向传信能力。

## 这轮实验对应的代码改动
- `src/bridges/anchor_basis.py`：修复 anchor bridge 在 BF16/FP32 下的 dtype mismatch。
- `src/agents/hf_causal_agent.py`：修复 `inputs_embeds` 和 embedding 统计的 dtype 问题。
- `src/inject/soft_prefix.py`：让通信 prefix 对齐到 receiver embedding dtype。
- `src/selection/slot_selector.py`：修复 GPU `randperm` / generator 设备不一致。
- `src/tasks/privileged_qa.py`：改成更适合“继续隐藏选择”的 chat prompt。

## 当前结论
当前仓库已经具备“可稳定复现的潜在通信实验平台”，但还没有拿到“异构模型已经发生浅层通信”的正证据。更准确地说，现在已经能证明：
- 链路能跑。
- 任务和 receiver 可以被显式通信牵引。
- 当前 latent-anchor 方案尚未把这种牵引迁移到隐式前缀通信上。
