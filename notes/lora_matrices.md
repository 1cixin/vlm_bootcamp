# LoRA 核心机制笔记：矩阵 A 与 B

## 1. 核心概念 (The Core Concept)
**LoRA (Low-Rank Adaptation)** 是一种参数高效微调（PEFT）技术。它的核心思想是：**不动原始大模型权重 $W$，而是通过训练两个极小的矩阵 $A$ 和 $B$ 来模拟参数的变化量 $\Delta W$。**

公式表达：
$$ h = Wx + \Delta Wx = Wx + (B \cdot A)x $$
其中：
*   $W$: 冻结的原始预训练权重。
*   $B$: 可训练的**升维矩阵** (Up-projection)。
*   $A$: 可训练的**降维矩阵** (Down-projection)。

---

## 2. 矩阵 A 和 B 的形象比喻 (Analogy)
想象我们要把一张巨大的 $4096 \times 4096$ 的图片（权重 W）修图。
*   **全量微调**：直接修改这 1600 万个像素点。虽然效果好，但文件太大，存储和计算都极为昂贵。
*   **LoRA**：我们发现在垂直领域微调时，并不需要修改所有像素的自由度。我们只需要抓住“核心特征”。
    *   **矩阵 A (漏斗口)**：先把 4096 维的信息压缩到极小的 16 维（Rank）。这一步提取了针对特定任务最关键的特征。
    *   **矩阵 B (漏斗嘴)**：再把这 16 维特征还原回 4096 维，叠加回原图。

整个结构就像一个**沙漏**或**三明治**，中间细（Rank r），两头大。

---

## 3. 代码实操与验证 (Practical Verification)
在 `exp_lora_diff.py` 中，我们通过一个名为 `find_one_lora_module` 的工具函数来解剖已加载的 LoRA 模型。

### A. 辅助函数：抓取 LoRA 模块
这个函数遍历模型的所有层，寻找那些包含 `lora_A` 和 `lora_B` 属性的“变异”层。

```python
def find_one_lora_module(peft_model):
    # 遍历模型中每一个命名模块
    for name, m in peft_model.named_modules():
        # 鸭子类型检测：如果它走起路来像LoRA，那它就是LoRA
        # 检查模块 m 是否含有 'lora_A' 这个属性
        if hasattr(m, "lora_A") and hasattr(m, "lora_B") and len(getattr(m, "lora_A", {})) > 0:
            return name, m  # 抓到一个活的，返回它的路径名和对象本身
    return None, None
```

#### 函数术语解析 (Python Terminology)

*   **`peft_model`**:
    *   这是一个 **`PeftModel`** 实例（继承自 `torch.nn.Module`），是大模型外面的那层“壳”。
*   **`named_modules()`**:
    *   这是一个生成器。它像文件管理器一样，递归列出模型里所有的子组件。
*   **`name`** (字符串):
    *   组件的**“地址”**（Address）。
    *   例如：`"model.layers.0.self_attn.q_proj"`。你通过这个名字能找到它。
*   **`m`** (Module 对象):
    *   组件的**“真身”**（Instance）。
    *   它是内存里真实的那个 `Linear` 层对象，你可以查看它的属性（如 `m.weight`）。
*   **`hasattr(m, "lora_A")`**:
    *   **“查户口”**。检查这个对象 `m` 肚子里有没有叫 `"lora_A"` 的东西。只有被 LoRA 改装过的层才会有这个记号。

### B. 验证逻辑：维度匹配
拿到了模块 `m` 后，我们把它拆开，取出三个核心矩阵验证公式 $\Delta W = B \times A$。

```python
# 1. 抓取一个被 LoRA 改造过的层
lname, lm = find_one_lora_module(peft) 

if lm is not None:
    # peft 支持同时挂载多个 adapter，这里取第一个
    adapter_name = list(lm.lora_A.keys())[0]
    
    # 2. 提取三个矩阵
    A = lm.lora_A[adapter_name].weight  # 降维矩阵 (Down)
    B = lm.lora_B[adapter_name].weight  # 升维矩阵 (Up)
    W = lm.weight                       # 原始冻结权重 (Base)

    # 3. 打印形状
    print(f"[LoRA module] {lname}")
    print("W shape:", tuple(W.shape))         # (4096, 4096)
    print("A shape:", tuple(A.shape))         # (16, 4096)   <-- 降维
    print("B shape:", tuple(B.shape))         # (4096, 16)   <-- 升维
    
    # 4. 矩阵乘法验证
    # (4096, 16) @ (16, 4096) -> (4096, 4096)
    # 殊途同归：虽然 A 和 B 很小，乘起来却和 W 一样大
    print("B@A shape:", tuple((B @ A).shape)) 
```

---

## 4. 为什么要这样设计？ (Engineering Insight)
1.  **参数量缩减**：
    *   $W$: 16,777,216 参数。
    *   $A + B$: 131,072 参数。
    *   **压缩比 > 100x**。
2.  **多任务切换 (Multi-Lora)**：
    *   这就是为什么 `lora_A` 是一个**字典**。你可以同时训练：
        *   `lm.lora_A['code_v1']`
        *   `lm.lora_A['math_v2']`
    *   在推理时，只需用 `peft_model.set_adapter('math_v2')` 就能瞬间切换模型能力，而不需要重新加载 20GB 的 Base Model。
3.  **零推理延迟 (Zero Latency)**：
    *   使用 `merge_and_unload()`，将 $B \times A$ 的结果直接加到 $W$ 里。
    *   推理代码里不再需要算两次矩阵乘法，速度和原始模型完全一样。

## 5. 为什么 B 初始化为 0？
为了保证**训练初始状态的模型行为与原始模型完全一致**。
*   $B$ 初始化为 **0**。
*   $A$ 随机初始化。
*   $\Delta W = B \cdot A = 0$。
*   如果在训练第一步模型就乱输出（因为 $\Delta W$ 是随机噪声），可能会导致很难收敛（Training Instability）。
Peft 库设计非常灵活，允许你在同一个 Base Model 上挂载多个不同的 Adapter（比如一个专门写代码，一个专门写诗）。
*   `lm.lora_A["code_adapter"]`
*   `lm.lora_A["poetry_adapter"]`
推理时通过 `peft.set_adapter("code_adapter")` 就可以一毫秒无缝切换功能，这也是 $A, B$ 矩阵分离设计的巨大工程优势。

---

## 5. 为什么 B 初始化为 0？
在训练开始时，为了保证模型行为和原始预训练模型完全一致（不破坏已有的能力），通常将矩阵 $B$ 初始化为 **全 0**，矩阵 $A$ 使用随机高斯分布初始化。
这样初始状态下：$\Delta W = B \cdot A = 0 \cdot A = 0$。

---

## 4. 优势总结
1.  **参数量缩减**：在上述例子中，参数量从 1600 万减少到了 13 万，压缩了 **100 倍以上**。
2.  **显存节省**：不需要存储大矩阵 $W$ 的梯度和优化器状态（Optimizer States），只需存极小的 $A$ 和 $B$ 的。
3.  **无推理延迟 (No Inference Latency)**：
    *   在推理阶段，我们可以使用 `merge_and_unload()` 方法，直接计算 $W' = W + B \cdot A$。
    *   合并后，模型结构和原始模型一模一样，只是权重数值变了。这就是脚本中 `merged` 变量所做的操作。
