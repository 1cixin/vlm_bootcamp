# 面试题笔记：为什么 Temperature=0 且 Seed 固定，LLM 输出仍不稳定？

## 1. 核心结论 (TL;DR)
**Temperature=0 只保证了采样策略（Sampling Strategy）是确定性的（Greedy Search），但它无法消除计算过程（Computation Process）中的微小噪声。**

**哪怕固定了 Random Seed，只要是在 GPU 并行环境下，这种微观层面的非确定性依然存在。即便是同一个 Seed，不同的计算顺序也会导致结果不同。**

在 vLLM、TensorRT-LLM 等高性能推理框架中，为了极致的吞吐量，牺牲了浮点计算的严格确定性。这种微小的计算误差（Logits 抖动）在自回归生成（Auto-regressive Generation）过程中会被放大，导致最终结果发散。

---

## 2. 深度解析 (Deep Dive)

### A. GPU 浮点计算的非结合性 (Non-associativity)
这是最根本的数学原因。计算机中的浮点数加法不满足数学上的结合律：
$$ (A + B) + C \neq A + (B + C) $$

*   **并行计算的代价**：GPU 在做矩阵乘法（GEMM）或 Softmax 归约（Reduction）时，为了速度会将任务切分成无数小块并行处理。
*   **不确定的顺序**：这些小块结果累加回来的顺序取决于 CUDA Core 的实时负载和调度，每次跑可能都不一样。
*   **结果**：最终的 Logits 值在小数点后 5~6 位可能会有微小差异。

### B. 原子操作 (Atomic Operations)
高性能算子（如 FlashAttention）在反向传播或某些特定前向计算中，可能会使用 CUDA 的 `atomicAdd`。
*   多线程同时往同一个显存地址写数据，谁先谁后完全随机，直接导致结果出现比特级的差异。

### C. 连续批处理 (Continuous Batching) 的干扰
vLLM 的看家本领是 Continuous Batching（动态插入请求）。
*   **场景 1**：你单独发请求，GPU 所有的资源只算你的矩阵。
*   **场景 2**：你的请求和其他 10 个请求混在一起（Batching）。
*   **差异**：虽然逻辑上是一样的，但底层的 Padding、Memory Layout、以及 CUDA Kernel 的启动参数都变了。这会改变累加运算的路径，引入微小计算扰动。

### D. 蝴蝶效应 (The Butterfly Effect)
LLM 生成是**自回归**（Auto-regressive）的：生成了 Token A，Token A 就会变成输入去生成 Token B。

*   **临界点翻转**：假设 `Token_A` 和 `Token_B` 的概率分别是 `0.500001` 和 `0.499999`。
*   **噪声干扰**：一次微小的 Logits 抖动，可能让它们变成 `0.499999` 和 `0.500001`。
*   **路径分叉**：即使 Temperature=0（只选最大概率），本来该选 `word_A`，结果选了 `word_B`。
*   **结局**：下一个时间步的输入彻底变了，整句话的生成路径从此分道扬镳。

---

## 3. 面试回答话术 (Cheat Sheet)

> **面试官**：为什么我部署 vLLM 时把温度设为 0，**种子（Seed）也固定了**，结果还是每次不一样？
>
> **你**：**Temperature=0 和 Seed 固定只能保证“采样（Sampling）”环节的确定性**（即每次都选概率最大的词）。但在 GPU 并行计算中，底层的 **浮点计算** 本身就具有非确定性。
>
> 1.  **Seed 管不到浮点误差**：Seed 只能控制随机数生成器。但它管不了硬件层面的物理执行顺序， GPU 上矩阵乘法（GEMM）和 Reduce 操作的执行顺序是动态调度的，这导致的浮点数累加顺序变化（非结合律）与 Seed 无关。
> 2.  **浮点数特性**：浮点加法不满足结合律，GPU 为了加速使用了乱序归约（Reduction），导致 Logits 存在微小抖动。
> 3.  **Batching 动态性**：Continuous Batching 会根据负载动态合并请求，不同的 Batch 形状即使算同一个输入，精度噪声也不同。
> 4.  **自回归放大**：生成过程像多米诺骨牌，开头错一个 Token（比如因为 Logits 抖动导致 Top-1 翻转），整句话的语义路径就会改变。
>
> 这本质上是 **由确定性换取高性能（Throughput）** 的一种 Trade-off。如果要强行让 GPU 结果一致（使用 `deterministic_algorithms`），性能会大幅下降，这在推理服务中通常不可接受。
