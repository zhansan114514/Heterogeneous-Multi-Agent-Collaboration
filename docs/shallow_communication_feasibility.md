# 为什么目前还没实现浅层通信，以及这个方向是否值得继续

## 为什么目前还没有实现

### 1. receiver 选择对实验成败影响极大
`TinyLlama` 在本任务里连最小 one-token 指令都不稳定，直接导致“看起来像通信失败”的结果其实混进了大量 receiver 服从性噪声。换成 `SmolLM2-1.7B-Instruct` 以后，`Oracle` 和部分 `TextComm` 才恢复可解释性。

### 2. 当前 packet 更像“扰动”，不像“对齐后的信号”
直接 logit 分析表明：真实 latent packet 会改动 `B` 的分布，但并不会稳定抬高正确候选的概率；随机 basis 前缀有时甚至比真实 packet 更好。这说明当前注入已经能施加影响，但影响方向没有学对。

### 3. sender 侧 slot selection 仍然容易被公共上下文主导
实验任务里真正需要传的是 `entity/time/location/cause/result` 这类隐藏字段，但 sender 当前选出的槽位大概率仍被共享的 `public_context` 主导，因此 packet 里真正编码的未必是 private signal。

### 4. 现有 anchor bank 太粗，不足以支持“字段选择”级别的精确转译
当前 anchor bank 覆盖 reasoning、evidence、answer-state 等宽语义，但没有围绕“答案字段选择”和“receiver 下一 token 分布”做专门校准。它适合做粗粒度语义扰动，不足以保证把 sender 的隐藏选择稳定映射到 receiver 的可解码方向。

### 5. probe gate 的 accept 不是通信证据
本轮实验里有些配置的 `accept_rate` 很高，但最终预测和 `NoComm` 完全一样。也就是说，gate 只能说明“前缀没把模型立即打崩”，不能说明“前缀真的带了有用信息”。

## 这个方向是否还有价值
有，但前提是把目标说清楚。

### 如果目标是“在当前严格免训练骨架下，直接证明异构模型已经能浅层通信”
这个方向当前不值得继续靠调超参硬拧。现有证据已经很稳定地表明：在当前 sender selection、anchor bank、packet decode 和 soft-prefix 注入组合下，latent 通信没有显著超出无通信基线。

### 如果目标是“验证潜在通信是否值得继续研究”
这个方向仍然有价值，原因有三点：
1. 任务本身是有效的。`Oracle` 和 `TextComm` 已经证明 sender 的隐藏选择确实可以影响 receiver。
2. latent prefix 确实会改变 receiver 分布，只是还没有形成正向、可控、比随机更强的传信效果。
3. 目前的失败模式很清楚，后续改进方向明确，不是“完全没有信号”。

## 更值得继续推进的方向
1. 增加 sender 的“private-only”编码路径，让 slot selection 尽量只看 private evidence，而不是被 shared public context 淹没。
2. 把评测重点从最终 EM 扩展到候选答案 logit 变化。对潜在通信来说，这比看单次 greedy 输出更敏感、更可靠。
3. 为当前任务加更贴近字段选择的 anchor bank，例如围绕 `entity/time/location/cause/result` 设计专门锚点，而不是只靠通用 reasoning anchor。
4. 先固定 receiver 服从性探针。任何新 receiver 进入实验前，都先过“one-token obey / one-word obey / mapping obey”三步最小测试。
5. 如果研究目标允许，下一阶段应考虑轻量学习成分，例如 learned bridge 或 learned gate。当前“完全不训练”对跨 family 对齐来说约束过强，很可能是瓶颈本身。

## 最终判断
这个方向不是“已经被证伪”，而是“当前这版严格免训练 latent-anchor 实现还不足以证明浅层通信成立”。

因此更合理的判断是：
- 作为一个研究方向，值得继续。
- 作为当前这版实现的直接结论，暂时不能声称已经实现异构浅层通信。
- 下一步最值得做的不是继续堆更多 run，而是收缩任务、强化 private signal、改进 anchor 设计，并把 logit-level 指标变成正式评测主线。
