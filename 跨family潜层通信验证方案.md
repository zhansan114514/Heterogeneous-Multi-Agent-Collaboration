# 跨 family 潜层通信验证方案（HF backend、双模型、严格免训练）

## 0. 一句话结论

没有任何一个“严格免训练”的方案可以在论文早期就**保证**两个完全异构模型一定成功进行潜层通信；但可以设计出一条**足够严格、足够可证伪、且工程上最小可执行**的验证链路。  

如果这条链路在 Hugging Face backend 下、在两个真正不同 family 的 decoder-only 模型之间，仍然能够稳定得到：

1. `LatentComm > NoComm`
2. 改善在负对照中消失
3. 负迁移可控

那么你就可以非常有力地宣称：**跨 family latent communication 在严格免训练边界下是真实可行的。**

这份文档的目标不是“保证成功”，而是提供一个**失败也有信息量、成功就足够有说服力**的最小实验方案。

---

## 1. 研究目标与边界

### 1.1 你真正要回答的问题

你现在最需要回答的不是“完整系统如何设计”，而是更前置的战略问题：

> 当两个模型来自不同 family，tokenizer 不共享，embedding geometry 不共享，hidden size 不共享时，是否仍然能在**不训练 base model、不训练 adapter、不训练 projector、不训练 gate** 的情况下，让 sender 的 latent 信息以某种跨模型可解释的形式传给 receiver，并对 receiver 的最终决策产生可测帮助？

这才是 H3 的核心。

### 1.2 本方案的硬边界

本方案严格限定为：

- 只用 **2 个 decoder-only 开源模型**
- 只用 **Hugging Face backend**
- 不考虑 `vLLM`
- 不考虑三智能体
- 不考虑 hybrid KV
- 不做任何参数训练
- 不做 RL
- 不做 learned projector
- 不做 learned router / gate
- 在线传输对象不是文本 token，也不是共享词表分布，而是**固定共享语义基上的稀疏系数**

### 1.3 “跨 family”在这里的定义

这里的“跨 family”必须是实质性的，而不是同一族 checkpoint 的小变体。至少应满足：

- tokenizer 不同
- embedding size 不同或 embedding geometry 显著不同
- hidden size 不同或层结构不同
- 模型来源不同，不能是同一基座的轻微派生

因此，`same tokenizer + different checkpoints` 不能算你要验证的目标。

---

## 2. 为什么不能直接照搬 LatentMAS-Hybrid 的 shared-vocab 路线

`LatentMAS` 的价值在于它把“多 agent 协作”从 token 空间推进到了 latent space，并给出了一条 training-free 的协作范式；这非常适合作为你的工程底座与思维起点。  

但 `LatentMAS-Hybrid` 公开路线更接近：

> sender 输出空间 -> shared vocabulary / compatible tokenizer -> receiver 输入空间

这条路线在“不同 checkpoint 但 tokenizer 高度兼容”的情况下成立，但它默认了一个关键前提：

> sender 的某种输出表征，仍然可以被 receiver 的词表或近似共享词表解释。

这恰恰不是你要验证的命题。

你真正要验证的是更强的问题：

> 即使两个模型没有共享词表，它们是否仍然能通过一个第三方的、模型无关的、固定的语义接口完成潜层通信？

所以本方案不能把“shared vocab latent transfer”当主线，只能把它当背景参照。  
你的主线必须是：

`sender latent -> shared semantic interface -> receiver latent`

而不是：

`sender vocab/logits -> receiver vocab/embeddings`

---

## 3. 核心思想：把“共享向量空间”改成“共享语义接口”

### 3.1 这条方案真正成立的原因

跨 family 最难的地方并不是 hidden dimension 不同，而是：

> sender 的 hidden 方向，在 receiver 看来通常没有天然语义。

所以你不能直接让 A 的 hidden 去对齐 B 的 embedding，也不能指望 A 的 token 分布天然可被 B 的 tokenizer 消化。  
要让通信成立，必须引入一个**模型无关的中间接口**。

这个接口可以理解为一套“语义 ABI”：

1. 所有模型都共享同一套**锚点语义定义**
2. 每个模型都在自己的空间里独立构建这套锚点的本地表征
3. 在线传输时只传“对哪些锚点更接近、权重是多少”

也就是说，模型之间不共享 hidden，不共享词表，只共享：

> 一组预先约定好的语义锚点索引及其权重含义

### 3.2 这三个不变量必须写进论文

如果你后面要把它写成论文主实验，必须明确这条链路依赖 3 个不变量：

#### 不变量 A：共享的是语义锚点定义，而不是模型向量

所有模型都知道 anchor `because`、anchor `compare`、anchor `carry`、anchor `evidence-support` 等“概念名义”，但不知道彼此的内部向量。

#### 不变量 B：每个模型只在自己的空间里解释锚点

sender 用自己的 anchor basis 去编码，receiver 用自己的 anchor basis 去解码；中间不出现任何 learned cross-model map。

#### 不变量 C：在线 packet 与 tokenizer 无关

在线通信包只包含：

- anchor id
- weight
- slot confidence
- 统计信息

而不包含：

- sender token ids
- sender hidden tensor
- shared vocab logits

只要这三点同时成立，你验证到的才是真正意义上的跨 family 潜层通信。

---

## 4. 总体架构：最小可执行闭环

整个系统只保留一条主链路：

`Sender hidden states -> slot selection -> anchor coefficients -> semantic packet -> receiver anchor reconstruction -> soft prefix -> probe gate -> generation`

你只需要 6 个模块：

1. `HF Causal Agent`
2. `Slot Selector`
3. `Anchor Bank / Anchor Encoder`
4. `Anchor Bridge`
5. `Soft Prefix Injector + Probe Gate`
6. `Pairwise Evaluator`

这已经足够完成第一轮 feasibility study。

### 4.1 系统内真正传输的对象

在线传输的不是：

- 文本 token
- 原始 hidden
- logits
- shared vocabulary distribution

在线传输的是：

> sender 某些高价值 latent slots 在固定 anchor basis 上的稀疏表示

这使通信对象从“模型私有向量”变成了“跨模型可解释的语义系数”，这是方案成立的关键。

---

## 5. 任务与模型：先做最容易证明“真通信”的设定

### 5.1 模型组合建议

首轮只选一组模型对，不要同时铺太多组合。选择原则是：

- 都能在 HF 下稳定加载
- 都能稳定返回 `hidden_states`
- family 不同
- tokenizer 不同
- 尺寸不要太大，优先 1B 到 3B

比较务实的候选组合是：

- `Qwen2.5-1.5B-Instruct -> Gemma-2-2B-it`
- `Qwen2.5-1.5B-Instruct -> Llama-3.2-1B-Instruct`

如果下载或 license 条件受限，就换成同量级但不同 family 的其它 HF causal LM；重点不是“谁更强”，而是“差异足够真实”。

### 5.2 首轮任务不要直接上开放式复杂 benchmark

如果你最早就拿 GSM8K 或开放问答硬打，很容易把问题混成：

- 任务本身太难
- 模型基线波动大
- 通信是否真的有用难以隔离

首轮最推荐的是**受控的 privileged-information pairwise task**。  
也就是：

- sender A 看见 `public question + private evidence`
- receiver B 只看见 `public question`
- A 只能通过一种受限通信方式帮助 B

这样设计的好处非常大：

1. `Oracle` 非常容易定义  
   让 B 直接看到 private evidence 即可。

2. `TextComm` 非常容易做预算控制  
   例如限制为 16 或 32 token。

3. `LatentComm` 的收益更容易解释  
   因为如果 B 原本没看到那部分信息，而加入 latent packet 后提高了，因果链更清楚。

### 5.3 推荐的两阶段任务路线

#### 阶段 1：证据型问答 / 结构化检索问答

构造或选择一批样本，每个样本包含：

- `question`
- `public context`
- `private evidence`
- `gold answer`

运行时设定：

- A 输入：`question + public context + private evidence`
- B 输入：`question + public context`
- Oracle：B 输入完整信息

这比直接数学题更适合最早期 feasibility check，因为它最容易定义“发送端掌握但接收端缺失的信息”。

#### 阶段 2：小规模 GSM8K / 算术推理

如果阶段 1 证明可行，再上 GSM8K 小子集。  
此时可以把 sender 的额外信息设计为：

- 题目外加结构化中间变量
- 题目外加压缩后的 reasoning scaffold
- 题目外加关键数值关系表

这样你依然保留 pairwise privileged-information 的因果结构，而不是让 A、B 看完全相同的输入。

---

## 6. Anchor-Basis Latent Communication：核心方法

## 6.1 不是 shared vocab，而是 shared semantic basis

你的桥接主线建议明确命名为：

`Anchor-Basis Latent Communication`

它的定义是：

> 用一组固定的、模型无关的语义锚点构成中间接口。sender 将自己的 latent slot 编码成锚点系数；receiver 用自己的 anchor basis 将该系数重构为本地 communication embeddings，再以 soft prefix 注入。

这条方法对“完全异构模型”之所以有机会成立，是因为它只要求：

- 模型能独立编码这些锚点语义
- 不要求模型共享词表
- 不要求模型共享 hidden geometry
- 不要求任何 learned cross-model projector

### 6.2 Anchor 设计原则

anchor 不应该只是“词表单词列表”，而应该是一套**语义本体**。  
第一轮建议 anchor 数量控制在 `64 ~ 128`。

锚点至少分 5 类：

1. 推理结构锚点  
   例如 `because`、`therefore`、`condition`、`compare`、`subgoal`、`verify`、`exception`

2. 数学与离散操作锚点  
   例如 `count`、`difference`、`ratio`、`carry`、`sort`、`integer`、`equation`

3. 证据关系锚点  
   例如 `evidence-support`、`evidence-contradict`、`irrelevant`、`entity`、`time`、`location`、`cause`、`result`

4. 答案状态锚点  
   例如 `candidate-answer`、`confidence-high`、`confidence-low`、`need-check`、`final-step`

5. tokenizer 鲁棒锚点  
   例如数字模板、括号模板、比较符号模板、简单结构符号模板

### 6.3 每个 anchor 必须有多模板表述

绝不能只用单个词来定义 anchor。  
每个 anchor 至少准备 `3 ~ 8` 个模板，最好同时包含：

- 短词模板
- 短句模板
- 结构化模板
- 符号模板

例如 `subgoal` 可以对应：

- `subgoal`
- `Current subgoal:`
- `The next step focuses on`
- `intermediate objective`

例如 `evidence-support` 可以对应：

- `supporting evidence`
- `this fact supports the answer`
- `relevant supporting clue`

这么做的目的，是把 anchor 从“某个 tokenizer 的切词偶然性”提升为“跨模板平均后的语义向量”。

### 6.4 Anchor 文本建议统一用英语 + 少量符号模板

如果第一轮目标是最大化跨模型一致性，不建议把 anchor 直接写成中文自然语言模板。  
原因很简单：

- 多数开源指令模型在英语短模板上的语义稳定性更高
- 英文与符号模板更容易跨 tokenizer 保持局部一致

你当然可以后续做多语言扩展，但第一轮可行性验证应优先让变量最少。

---

## 7. 每个模型如何离线构建自己的 Anchor Basis

对于每个模型 `m`，离线单独构建一份 anchor basis `A_m`。

### 7.1 构建流程

对每个 anchor `a`：

1. 遍历其全部模板文本
2. 用模型 `m` 做前向
3. 读取若干中后层 hidden states，例如 `[-1, -4, -8]`
4. 对模板序列做轻量池化
5. 对不同模板结果求平均
6. 对最终向量做标准化

最终得到：

`A_m[a] in R^(d_m)`

全部 anchor 组成：

`A_m in R^(K x d_m)`

### 7.2 建议的池化与标准化

第一轮不要用复杂 attention pooling，直接用最稳的版本：

- 对单模板序列做 mean pooling
- 对多个模板向量再做 mean pooling
- 向量最终做 L2 normalize

但建议额外加入 3 个简单处理：

1. **anchor 去相关检查**  
   如果两个 anchor 在某模型内余弦相似度长期过高，例如 `> 0.92`，就说明设计过于重叠，应删掉或重写模板。

2. **层间平均而不是只取最后层**  
   只取最后层容易过分贴近表面输出分布；中后层平均更适合作为“语义锚点”。

3. **缓存 basis 到磁盘**  
   例如 `artifacts/anchors/{model_id}.pt`，避免反复构建。

### 7.3 这一步为什么不算训练

这一步只是“离线特征缓存”，没有任何参数更新。  
每个模型只是在自己的空间中，对同一组外部语义模板建立本地 reference vectors。

也正因为没有 learned map，这一步才适合作为论文里“严格免训练”的证据。

---

## 8. Sender 如何把 latent 编码成语义 packet

这是整个方案最关键的一段。

### 8.1 不要发整段 hidden，只发少量高价值 slot

sender 不需要也不应该把整条 hidden sequence 发送出去。  
它应该只发送少量高价值 slot，建议起步：

- `slot_count = 4`
- 如有必要再增到 `8`

### 8.2 Slot 选择最好用“span slot”而不是裸 token slot

虽然可以直接选单 token hidden，但第一轮更建议做成**短 span pooled slot**：

- 先找高价值中心 token
- 再在它左右取一个很短窗口，如 `t-1:t+1`
- 对窗口 hidden 做平均，形成一个 slot

这么做的好处是：

- 降低单 token 噪声
- 减轻 sender tokenizer 的局部切分偶然性
- 更接近“局部语义单元”

### 8.3 纯启发式 slot score

你完全可以沿用 LatentMAS 的“训练 free 选择器”思路，但建议简化成便于 HF 先跑通的版本。  
对每个候选位置 `t`，定义：

`score_t = alpha * hidden_norm_t + beta * anchor_match_t + gamma * layer_agreement_t`

其中：

- `hidden_norm_t`：该位置中后层 hidden 范数
- `anchor_match_t`：该位置与任一 anchor 的最大余弦相似度
- `layer_agreement_t`：同一位置在多层上的表征一致性

然后：

1. 对全部候选位置排序
2. 做局部去重，防止相邻 token 全被选中
3. 取 top-k 形成 slot

这一步完全不需要训练。

### 8.4 编码不要只做 softmax，相比之下 NNLS 更稳

你原始方案里用“slot 对 sender basis 做相似度 -> softmax -> top-k”是能工作的。  
但如果目标是让方案更稳、更像真正的“语义分解”，我更建议改成：

> 用 sender 自己的 anchor basis 对 slot 做**稀疏非负分解**

即对每个 slot `h_i`，求解：

`c_i* = argmin_{c >= 0} || normalize(h_i) - c A_A ||_2^2 + lambda * ||c||_1`

然后保留 top-k 非零项，形成稀疏系数。

这样做比直接 softmax 更有几个优点：

1. anchor 之间相关时更稳
2. 系数更像“组成成分”而不是“分布温度结果”
3. 更方便后面做可解释分析

如果你担心实现成本，第一版也可以：

1. 先用余弦相似度找 top-k anchor
2. 再在这 top-k 上做一次小规模非负最小二乘 refinement

这依然是严格免训练。

### 8.5 在线 packet 的最小格式

在线 packet 最好不是裸 tensor，而是显式协议对象。  
每个 packet 至少包含：

- `src_model`
- `dst_model`
- `bridge_type = anchor_basis`
- `basis_name`
- `slot_count`
- `anchor_indices`
- `anchor_values`
- `slot_confidence`
- `slot_norm`
- `temperature_or_lambda`
- `aux_stats`

这样后面做 ablation 和论文日志会非常省力。

---

## 9. Receiver 如何从 packet 重构本地 communication embeddings

receiver 完全不需要理解 sender 的 hidden geometry。  
它只需要使用自己的 basis `A_B` 去解码 sender 发来的语义系数。

对第 `i` 个 slot：

`e_i = sum_j c_ij * A_B[j]`

其中：

- `c_ij` 是 sender 发来的 anchor 系数
- `A_B[j]` 是 receiver 对应 anchor 的本地向量

### 9.1 解码后必须做 norm 对齐

直接重构完就塞给 receiver，风险很大，因为 prefix embedding 的尺度如果偏离 receiver 正常 token embedding 分布，很容易造成 generation drift。

因此建议在解码后做 3 个保护：

1. `L2 normalize`
2. 用 `slot_norm` 或固定缩放系数恢复到合理尺度
3. 将最终 norm clamp 到 receiver 正常 token embedding norm 的分位区间内

最稳的第一版写法可以是：

`e_i <- scale * normalize(sum_j c_ij * A_B[j])`

其中 `scale` 从 `0.3 ~ 0.7` 搜。

### 9.2 为什么这一步体现了“真实跨 family”

因为 sender 与 receiver 在整个过程中从未共享过：

- tokenization
- hidden dimension
- hidden orientation
- learned map

它们只共享 anchor 的“语义索引约定”。  
如果这样仍能带来提升，那这个提升就具有非常强的论文含义。

---

## 10. 注入策略：只做 Soft Prefix，不做任何学习型 Gate

跨 family 验证最容易失败的环节通常不是编码，而是注入。  
所以第一轮必须极其保守。

### 10.1 唯一推荐的注入方式

把解码后的 `communication embeddings` 当作一小段 soft prefix，拼接在 receiver 原始输入 embeddings 前面：

`[comm_prefix ; prompt_embeddings]`

并构造对应的 `attention_mask` 后，直接用 HF 的 `inputs_embeds` 走标准生成。

不要在第一轮尝试：

- 注入每一层 residual stream
- 伪 KV cache 写入
- 中途动态重写 hidden
- learned gating

这些做法会让你失去“结构简单、失败可解释、严格免训练”的优势。

### 10.2 Probe Gate 必须保留

虽然不训练 gate，但仍然建议保留一个**固定规则 probe gate**，因为它能显著降低负迁移。

最实用的做法是：

1. 对同一个 receiver 输入，分别跑一次 `without_prefix` 和一次 `with_prefix`
2. 只做极短前向探测，如 1 到 4 个生成步
3. 比较一个简单 proxy

推荐 proxy：

`delta = mean(max_logprob_with_prefix - max_logprob_without_prefix)`

再加两个硬约束：

- 不能触发异常早停 / 过早 EOS
- 不能明显升高重复模式

若：

`delta > tau`

则接受注入；否则回退到 `NoComm`。

建议初值：

- `tau = 0.0` 或 `0.01`

这不是为了完美判断，而是为了拦住明显有害的 packet。

---

## 11. 真正证明“这是通信而不是伪提升”的关键：负对照

如果你不做负对照，后面很容易被质疑：

> 你看到的提升，是否只是 soft prefix 作为某种正则噪声，或者只是 receiver 因为输入变长而偶然改变了行为？

所以这部分必须是方案的核心，而不是附录。

### 11.1 必做的 5 个负对照

#### 对照 1：Anchor ID Shuffle

保持 sender 的权重不变，但随机打乱 anchor id 再给 receiver 解码。  
如果性能不掉，说明 receiver 利用的不是语义映射，而只是某种噪声前缀。

#### 对照 2：Random Basis

receiver 不用自己的真实 `A_B`，而是用等维度随机单位向量重构 prefix。  
如果性能仍然接近 `LatentComm`，说明“anchor basis 语义桥接”并没有真正起作用。

#### 对照 3：Wrong Receiver Basis

将 packet 用另一个无关模型的 basis 去解码。  
如果效果不降，说明你看到的不是模型本地 anchor grounding，而只是 prefix 干扰。

#### 对照 4：Random Slot Selection

sender 不选高价值 slot，而是随机选同数量位置。  
如果表现几乎不变，说明 slot selector 没有真正提取有效 latent。

#### 对照 5：Empty/Zero Packet with Same Prefix Length

保留相同 prefix 长度，但用零向量或固定均值向量替代。  
如果提升仍存在，说明问题可能只是“前缀长度效应”。

### 11.2 这组负对照的意义

只要以下现象同时成立：

1. 真正的 `LatentComm` 优于 `NoComm`
2. 打乱 anchor id 后收益消失
3. 随机 basis 后收益消失
4. 随机 slot 后收益显著下降

你就可以比较有底气地说：

> receiver 的改善确实依赖 sender latent 经过共享语义锚点后的跨模型传输，而不是伪信号。

这一步对论文说服力极其关键。

---

## 12. 实验协议：先小规模 smoke test，再正式对比

### 12.1 阶段 0：Anchor Basis 自检

正式跑任务前，先做 3 个 basis sanity check：

1. 同一 anchor 的不同模板在同一模型内余弦相似度是否足够高
2. 不同 anchor 是否存在大量塌缩重合
3. 用各自 basis 对模板向量做自重构时，是否能得到稳定 top-k anchor

如果这一步都过不了，后面任务实验几乎必炸。

### 12.2 阶段 1：单方向可行性 smoke test

样本数：

- `20 ~ 50`

只比较：

- `NoComm`
- `LatentComm`

目标不是统计显著，而是回答工程问题：

- 编码是否跑通
- 重构是否稳定
- soft prefix 是否不会整体毁掉 generation
- probe gate 是否能把明显坏样本拦住

阶段 1 的最低标准不是“必须提升”，而是：

- receiver 输出不系统性崩坏
- `LatentComm` 平均不显著差于 `NoComm`
- 负迁移比例在可接受范围

### 12.3 阶段 2：标准对比验证

样本数：

- `100 ~ 300`

统一比较：

- `NoComm`
- `TextComm`
- `LatentComm`
- `Oracle`

其中：

- `TextComm` 严格限制为 `16` 或 `32` token
- `LatentComm` 固定 `slot_count` 与 `topk_anchor`
- `Oracle` 让 receiver 直接看到 sender 的 private evidence

这一阶段的主要问题不是“能否超过 TextComm”，而是：

> 在接近预算下，`LatentComm` 是否稳定优于 `NoComm`？

如果答案是肯定的，你的 feasibility claim 就已经站住了。

### 12.4 阶段 3：方向性与稳健性验证

交换方向，测试：

- `A -> B`
- `B -> A`

并做小范围超参数扫描：

- anchor 数量
- slot 数量
- top-k
- `lambda` 或温度
- prefix scale
- probe gate 阈值

跨 family 通信不一定对称。  
只要你能在至少一个方向上稳定复现 `LatentComm > NoComm`，就已经是强证据。

---

## 13. 推荐超参数与默认起步值

建议从一组保守配置开始：

- `anchor_count = 96`
- `templates_per_anchor = 4`
- `basis_layers = [-1, -4, -8]`
- `slot_count = 4`
- `slot_span = 3`
- `topk_anchor = 8`
- `prefix_scale = 0.5`
- `probe_tau = 0.0`
- `l1_lambda = 0.01`（若用稀疏非负分解）

文本基线预算：

- `TextComm-16`
- `TextComm-32`

不建议一开始就上：

- `slot_count = 16`
- `anchor_count > 128`
- 太激进的 prefix scale

第一轮最重要的是稳，不是大。

---

## 14. 你应该记录哪些日志

除了任务得分，至少记录 4 类元信息：

### 14.1 Packet 统计

- `slot_count`
- `topk_anchor`
- 平均 slot confidence
- 平均稀疏度
- 平均熵

### 14.2 Gate 统计

- 接受率
- 拒绝率
- 平均 `delta`
- 接受样本中的平均收益

### 14.3 Prefix 健康度

- communication embedding norm
- 与 receiver token embedding norm 的相对比例
- 生成早停率
- 重复率

### 14.4 失败案例标签

- 注入后输出空洞化
- 答案偏离题意
- 明显胡言乱语
- 过度自信但错误
- gate 误接收 / 误拒绝

因为在论文早期，失败模式本身和成功结果一样重要。

---

## 15. 最小实现文件与接口建议

你当前完全可以按 LatentMAS 的写法习惯，先搭一个非常小的 HF-only 框架。

```text
src/
├── agents/
│   └── hf_causal_agent.py
├── protocols/
│   └── packet.py
├── selection/
│   └── slot_selector.py
├── basis/
│   ├── anchor_bank.py
│   └── anchor_encoder.py
├── bridges/
│   └── anchor_basis.py
├── inject/
│   ├── soft_prefix.py
│   └── probe_gate.py
├── methods/
│   ├── no_comm.py
│   ├── text_comm.py
│   └── latent_anchor_comm.py
├── tasks/
│   ├── privileged_qa.py
│   └── gsm8k_small.py
├── eval/
│   └── run_pairwise_anchor.py
└── utils/
    ├── io.py
    ├── logging.py
    └── metrics.py
```

### 15.1 `hf_causal_agent.py`

统一封装：

- `encode_prompt`
- `forward_hidden`
- `embed_tokens`
- `generate`
- `generate_from_embeds`
- `get_input_embeddings_weight`
- `get_token_embedding_norm_stats`

### 15.2 `protocols/packet.py`

至少定义：

- `PacketHeader`
- `SparseAnchorPayload`
- `SemanticPacket`

### 15.3 `selection/slot_selector.py`

负责：

- 多层 hidden 聚合
- span slot 构造
- salience 打分
- top-k 选择

### 15.4 `basis/anchor_bank.py`

负责：

- anchor ontology
- 每个 anchor 的模板集合
- basis 版本号

### 15.5 `basis/anchor_encoder.py`

负责：

- 读取 anchor bank
- 为某个模型构建并缓存 `A_m`
- basis 自检

### 15.6 `bridges/anchor_basis.py`

负责：

- `encode(sender_slots) -> SemanticPacket`
- `decode(packet, receiver_basis) -> communication_embeddings`

### 15.7 `inject/soft_prefix.py`

负责：

- 拼接 `inputs_embeds`
- 构造 `attention_mask`
- prefix norm 对齐

### 15.8 `inject/probe_gate.py`

负责：

- 极短前向探测
- 计算 `delta`
- 决定 accept / reject

### 15.9 `eval/run_pairwise_anchor.py`

负责：

- 加载任务
- 跑 `NoComm / TextComm / LatentComm / Oracle`
- 跑负对照
- 输出 JSONL 和 CSV

---

## 16. 最小伪代码

下面这段伪代码基本就是你第一版实现的主干：

```python
sender = HFCausalAgent(cfg.sender_model)
receiver = HFCausalAgent(cfg.receiver_model)

A_sender = load_or_build_anchor_basis(sender, anchor_bank)
A_receiver = load_or_build_anchor_basis(receiver, anchor_bank)

for sample in dataset:
    sender_state = sender.forward_hidden(sample.sender_input)
    slots = select_slots(sender_state.hidden_states, A_sender, cfg.slot_selector)

    packet = encode_anchor_packet(
        slots=slots,
        sender_basis=A_sender,
        topk=cfg.topk_anchor,
        sparse_method="nnls_topk",
    )

    comm_embeds = decode_anchor_packet(
        packet=packet,
        receiver_basis=A_receiver,
        scale=cfg.prefix_scale,
    )

    accept = probe_gate(
        receiver=receiver,
        prompt=sample.receiver_input,
        comm_embeds=comm_embeds,
        tau=cfg.probe_tau,
    )

    if accept:
        pred = receiver.generate_from_embeds(sample.receiver_input, comm_embeds)
    else:
        pred = receiver.generate(sample.receiver_input)

    log_result(sample, packet, accept, pred)
```

这已经足够支撑第一轮验证。

---

## 17. 成功标准应该怎么定

这部分一定要现实，不要给自己设成“必须超越 TextComm”。  
跨 family、严格免训练、完全异构，这个起点本来就非常难。

### 17.1 最低成功标准

只要满足以下条件，就可以认为 feasibility 已经成立：

1. 至少一个方向上，`LatentComm` 稳定优于 `NoComm`
2. 提升在 anchor shuffle / random basis / random slot 等负对照中消失
3. negative transfer rate 可控
4. 结果在固定 seed 和小范围超参数扰动下可复现

### 17.2 更强但非必须的成功标准

如果进一步满足：

- 在接近通信预算下接近 `TextComm`
- 在多个模型对上复现
- 在第二类任务上也复现

那就已经不是“可行性 evidence”了，而是非常强的论文主结果。

---

## 18. 如果失败，怎么解释才有价值

如果最终没有得到 `LatentComm > NoComm`，这也并不意味着工作白做了。  
相反，只要日志和负对照设计正确，你仍然能定位失败发生在哪一层：

1. anchor 本体不稳定  
   不同模板在同模型内都无法形成稳健 basis

2. sender slot 提取不到真正有信息的 latent  
   随机 slot 与启发式 slot 没区别

3. 稀疏编码失真太大  
   packet 无法忠实表达 sender slot

4. receiver 解码后注入分布错位  
   prefix norm 或方向导致 generation drift

5. 任务设定太难或因果隔离不够  
   sender 的额外信息并未真正形成“可传递收益”

这会直接告诉你后续该把论文收缩到：

- 同 family 异构通信
- 带轻量 projector 的弱训练方案
- 或者更强约束的任务设定

所以这份方案不是“临时脚手架”，而是决定论文方向去留的核心前哨实验。

---

## 19. 最后的建议：你当前最该优先做什么

如果以“最短时间回答 H3 是否值得继续”为目标，你现在最应该做的不是一上来铺大 benchmark，而是按下面顺序推进：

1. 先定一组真实跨 family 模型对
2. 先做 `privileged QA` 任务
3. 先把 `anchor basis -> packet -> soft prefix -> gate` 跑通
4. 先做 5 个负对照
5. 只有在 `LatentComm > NoComm` 且负对照失效后，再扩到 GSM8K 和更多模型对

这条路线最稳，也最像一篇成熟论文在早期该有的工作方式。

如果你后续愿意，我下一步可以直接继续帮你把这份方案落成第一版 HF 代码骨架，包括：

- `packet.py`
- `hf_causal_agent.py`
- `anchor_bank.py`
- `anchor_encoder.py`
- `anchor_basis.py`
- `soft_prefix.py`
- `probe_gate.py`
- `run_pairwise_anchor.py`

这样你就可以从“方案阶段”直接进入“跑第一个 smoke test”的阶段。
