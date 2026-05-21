# Copy Task — 用 Transformer 学习序列复制

> 一个极简的 Encoder-Decoder Transformer 实战项目，专为理解 Attention 机制而设计。

---

## 目录

1. [项目概述](#项目概述)
2. [为什么选择 Copy Task？](#为什么选择-copy-task)
3. [架构总览](#架构总览)
4. [前置条件](#前置条件)
5. [Step-by-Step：训练](#step-by-step训练)
6. [Step-by-Step：推理](#step-by-step推理)
7. [Step-by-Step：Attention 可视化](#step-by-stepattention-可视化)
8. [实验指南](#实验指南)
9. [常见问题排查](#常见问题排查)
10. [进阶延伸](#进阶延伸)

---

## 项目概述

这个项目实现了一个完整的 **Encoder-Decoder Transformer**（基于论文 *Attention Is All You Need*），用来解决一个极度简单的问题：

```
输入： [SOS,  7,  3,  1,  9,  2, EOS]
输出： [7,  3,  1,  9,  2, EOS]
```

模型需要**一字不漏地把输入序列复制出来**。

虽然问题简单，但它天然覆盖了 Transformer 所有核心组件：Embedding、Positional Encoding、Self-Attention、Cross-Attention、Masked Attention、Feed-Forward Network、残差连接、层归一化。

**整个项目在 CPU 上 1~2 分钟即可完成训练，参数仅约 5 万。**

---

## 为什么选择 Copy Task？

| 你想理解的 | Copy Task 如何体现 |
|-----------|------------------|
| **位置编码（Positional Encoding）** | 模型必须知道第 1 个 token 对应第 1 个输出位。没有位置编码，它无法区分 `1-3-5` 和 `5-3-1` |
| **Encoder Self-Attention** | Encoder 内部每个位置去"看"输入序列的其他位置 |
| **Decoder Masked Self-Attention** | Decoder 生成时不能"偷看"未来 token，只能看到已生成的部分 |
| **Cross-Attention** | Decoder 每个输出位置需要"看向" Encoder 的对应输入位置——**这是 Attention 最直观的感受** |
| **Teacher Forcing** | 训练时 Decoder 使用真实目标序列作为输入 |

**最精彩的部分**：Cross-Attention 的权重矩阵会形成一条**漂亮的红色对角线**——输出位置 i 的注意力正好集中在输入位置 i。这是你能用肉眼"看到" Attention 在做什么的极少数机会之一。

---

## 架构总览

```
┌────────────────── Encoder ──────────────────┐
│                                              │
│  Input: [SOS, 7, 3, 1, 9, 2, EOS]           │
│     │                                        │
│  [Embedding + Positional Encoding]           │
│     │                                        │
│  [Self-Attention → Add&Norm]                 │
│  [Feed-Forward   → Add&Norm]  } × 2 layers   │
│     │                                        │
│  ─────── memory ───────→                    │
└──────────────────────────────────────────────┘
                              │
                              ▼
┌────────────────── Decoder ──────────────────┐
│                                              │
│  Input: [SOS]   → pos 0: predict 7          │
│          [SOS, 7]   → pos 1: predict 3       │
│          [SOS, 7, 3] → pos 2: predict 1      │
│          ...                                 │
│     │                                        │
│  [Embedding + Positional Encoding]           │
│     │                                        │
│  [Masked Self-Attention → Add&Norm]          │
│  [Cross-Attention      → Add&Norm]  ← uses memory from Encoder
│  [Feed-Forward         → Add&Norm]  } × 2 layers
│     │                                        │
│  [Linear → Softmax] → next token            │
└──────────────────────────────────────────────┘
```

**关键超参数：**

| 参数 | 值 | 说明 |
|------|-----|-----|
| `d_model` | 128 | 模型维度 |
| `nhead` | 4 | 多头注意力头数 |
| `num_layers` | 2 | Encoder/Decoder 层数 |
| `dim_feedforward` | 512 | FFN 内部维度 |
| `vocab_size` | 23 | PAD(0) + SOS(1) + EOS(2) + 20 个数字(3~22) |
| `seq_len` | 10 | 随机数字个数 |
| `dropout` | 0.1 | 正则化 |

---

## 前置条件

### 环境要求

- **Python**：3.10+
- **PyTorch**：2.0+
- **操作系统**：Linux / macOS / Windows 均可
- **硬件**：纯 CPU 即可（训练约 1~2 分钟）

### Step 0：安装依赖

```bash
# 进入项目目录
cd copy_task

# (推荐) 创建虚拟环境
python -m venv venv
source venv/bin/activate   # Linux/macOS
# 或 .\venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

> **验证安装**：运行 `python -c "import torch; print(torch.__version__)"` 应输出 2.x.x。

---

## Step-by-Step：训练

### Step 1：用默认参数开始训练

```bash
cd copy_task
python train.py
```

你会看到类似输出：

```
Using device: cpu
Model parameters: 51,543
  d_model=128, nhead=4, num_layers=2, d_ff=512

============================================================
Training started: 5000 steps, batch_size=64
Sequence length: 10 random values
Vocab size: 23 (PAD=0, SOS=1, EOS=2, values=3..22)
============================================================

Step    100/5000 | Loss: 2.8534 | LR: 6.00e-05 | Speed: 12.3 st/s | Elapsed: 8s
Step    200/5000 | Loss: 2.1012 | LR: 1.20e-04 | Speed: 12.5 st/s | Elapsed: 16s
Step    300/5000 | Loss: 1.3678 | LR: 1.80e-04 | Speed: 12.7 st/s | Elapsed: 24s
Step    400/5000 | Loss: 0.6892 | LR: 2.40e-04 | Speed: 12.6 st/s | Elapsed: 32s
Step    500/5000 | Loss: 0.3124 | LR: 3.00e-04 | Speed: 12.7 st/s | Elapsed: 39s

  >>> Eval @ Step 500: Accuracy = 45.23% | Time = 39s

Step    600/5000 | Loss: 0.1523 | LR: 2.98e-04 | Speed: 12.7 st/s | Elapsed: 47s
...
Step   1000/5000 | Loss: 0.0234 | LR: 2.87e-04 | Speed: 12.7 st/s | Elapsed: 79s

  >>> Eval @ Step 1000: Accuracy = 88.91% | Time = 79s
...
Step   2000/5000 | Loss: 0.0021 | LR: 1.68e-04 | Speed: 12.8 st/s | Elapsed: 157s

  >>> Eval @ Step 2000: Accuracy = 98.76% | Time = 157s
```

**训练完成后**，模型保存到 `checkpoints/copy_transformer.pt`。

---

### Step 2：理解训练输出

| 指标 | 含义 |
|------|-----|
| **Loss** | 交叉熵损失。初期 ~2.8，收敛后 < 0.01。Loss 持续下降 = 训练正常 |
| **LR** | 当前学习率。前 500 步线性 warmup，之后余弦衰减到 `lr × 0.1` |
| **Accuracy** | 自回归生成准确率。100% = 模型能完美复制序列 |
| **Speed** | 每秒训练步数。CPU 上通常 10~15 st/s |

**预期训练曲线**：

- Step 0 ~ 500：Loss 快速下降（模型学习基本映射）
- Step 500 ~ 1500：Accuracy 从 ~40% 快速上升到 ~90%
- Step 1500 ~ 3000：Accuracy 接近 100%，Loss 趋于平稳
- Step 3000+：模型完全收敛

---

### Step 3：自定义训练参数

```bash
# 更长的序列（难度更大）
python train.py --seq-len 15 --train-steps 8000

# 更小的模型
python train.py --d-model 64 --nhead 2 --num-layers 1 --dim-feedforward 256

# 更大的 batch + 不同随机种子
python train.py --batch-size 128 --seed 123

# 查看所有参数
python train.py --help
```

**参数速查表：**

| 参数 | 默认值 | 作用 | 调参建议 |
|------|--------|------|----------|
| `--train-steps` | 5000 | 训练步数 | seq_len=10 用 3000 就够 |
| `--batch-size` | 64 | 批量大小 | CPU 不要超过 256 |
| `--seq-len` | 10 | 数字个数 | 越长越难，尝试 5~20 |
| `--d-model` | 128 | 模型维度 | 必须是 nhead 的倍数 |
| `--nhead` | 4 | 注意力头数 | 2 / 4 / 8 |
| `--num-layers` | 2 | 层数 | 1~4 |
| `--lr` | 3e-4 | 学习率 | 减小到 1e-4 更稳定 |
| `--dropout` | 0.1 | Dropout | 0~0.3 |

---

## Step-by-Step：推理

### Step 4：交互式推理 Demo

```bash
cd copy_task
python train.py --demo checkpoints/copy_transformer.pt
```

运行后你会进入交互界面：

```
Model loaded. Trained accuracy: 0.9923
Model: d_model=128, layers=2, heads=4

==================================================
Interactive Copy Task Demo
==================================================
Enter 10 numbers (0-19):
  Example: 7 3 1 9 2 5 8 4 6 0
  Type 'q' to quit

> 7 3 1 9 2 5 8 4 6 0
  Input:  [7 3 1 9 2 5 8 4 6 0]
  Output: [7 3 1 9 2 5 8 4 6 0]  ✓ MATCH

> 5 5 5 5 5 5 5 5 5 5
  Input:  [5 5 5 5 5 5 5 5 5 5]
  Output: [5 5 5 5 5 5 5 5 5 5]  ✓ MATCH

> q
```

---

### Step 5：在 Python 代码中推理

```python
import torch
from model import TransformerCopyModel

# 加载模型
checkpoint = torch.load("checkpoints/copy_transformer.pt",
                         map_location="cpu", weights_only=False)

model = TransformerCopyModel(
    vocab_size=checkpoint["vocab_size"],
    d_model=checkpoint["d_model"],
    nhead=checkpoint["nhead"],
    num_layers=checkpoint["num_layers"],
    dim_feedforward=checkpoint["dim_feedforward"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 构造输入：复制 [5, 8, 2, 1, 9]
numbers = [5, 8, 2, 1, 9]
tokens = [1] + [n + 3 for n in numbers] + [2]  # SOS=1, EOS=2
src = torch.tensor([tokens])

# 推理
output = model.generate(src, max_len=len(numbers) + 3, sos_token=1, eos_token=2)

# 解析
result = []
for t in output[0].tolist()[1:]:
    if t == 2:  # EOS
        break
    result.append(t - 3)

print(f"Input:  {numbers}")
print(f"Output: {result}")
print(f"Match:  {numbers == result}")
```

---

## Step-by-Step：Attention 可视化

这是整个项目最有价值的部分。

### Step 6：生成 Attention 权重图

```bash
cd copy_task
python visualize.py
```

输出文件：`attention_weights.png`

### Step 7：理解可视化结果

打开 `attention_weights.png`，你会看到若干子图。**最关键的是 Decoder Cross-Attention（右下角）的图**：

**一个完美训练模型的 Cross-Attention 应该长这样（用文字近似表示）：**

```
        Key (Encoder positions) →
        SOS  7   3   1   9   2   EOS
Q     ┌────────────────────────────┐
u   S │ █   ·   ·   ·   ·   ·   · │  → 生成位置 0 时，注意力在 SOS 上
e   O │ ·   █   ·   ·   ·   ·   · │  → 生成位置 1 时，注意力在 7 上
r   S │ ·   ·   █   ·   ·   ·   · │  → 生成位置 2 时，注意力在 3 上
y       │ ·   ·   ·   █   ·   ·   · │
      5 │ ·   ·   ·   ·   █   ·   · │
      8 │ ·   ·   ·   ·   ·   █   · │
      E │ ·   ·   ·   ·   ·   ·   █ │
    O     ·   ·   ·   ·   ·   ·   · │
    S └────────────────────────────┘
```

**对角线 = 每条注意力都完美指向了对应的输入位置。**

这就是 Q-K-V 机制最直观的体现：Decoder 的 Query（"我现在要生成什么？"）精准地匹配到了 Encoder 对应位置的 Key。

图中会用**红色虚线框**标出对角位置，方便你识别这个模式。

### Step 8：用自定义输入进行可视化

```bash
# 使用训练时长度的序列
python visualize.py --seq-len 8

# 指定具体的数字
python visualize.py --numbers 3 1 4 1 5 9 2 6

# 指定输出文件名
python visualize.py --output my_attention.png
```

---

## 实验指南

训练完成后，试试这些实验来加深理解：

### 实验 1：去掉位置编码会怎样？

修改 `model.py`，注释掉位置编码的加法：

```python
# 在 PositionalEncoding.forward() 中：
def forward(self, x):
    # x = x + self.pe[:, :x.size(1), :]  # ← 注释掉这行
    return self.dropout(x)
```

**预期**：模型完全无法学习。因为 Attention(Q, K, V) 本身不区分位置，`[1, 2, 3]` 和 `[3, 2, 1]` 的 Encoder 输出将完全相同。

---

### 实验 2：减少层数 / 头数

```bash
# 单层单头
python train.py --num-layers 1 --nhead 1 --d-model 64 --dim-feedforward 256

# 是否仍然能学会？需要更多步数吗？
```

---

### 实验 3：增加序列长度

```bash
python train.py --seq-len 20 --train-steps 10000
```

这比 seq_len=10 难很多。因为 Cross-Attention 需要在 20 个位置中精准定位，注意力更容易"散开"。

---

### 实验 4：比较不同层的 Attention

在 `visualize.py` 输出中，对比第 1 层和第 2 层的 Cross-Attention：

- **浅层**：注意力可能更分散，"对角线"不那么清晰
- **深层**：注意力更集中，对角线更锐利

这反映了 Transformer 的层级抽象过程。

---

### 实验 5：用 Teacher Forcing 的 logits 看预测准确率

训练时修改 evaluator，直接用 Teacher Forcing 的 logits 检查准确率（这比自回归更快）：

```python
src, tgt_in, labels = generate_batch(128, 10)
logits = model(src, tgt_in)
pred = logits.argmax(dim=-1)
accuracy = (pred == labels).float().mean()
```

对比 Teacher Forcing 准确率和自回归准确率——差距越大，说明 exposure bias 越严重。

---

## 常见问题排查

### Q1：`ModuleNotFoundError: No module named 'torch'`

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Q2：Loss 不下降

- 减小学习率：`--lr 1e-4`
- 增加 warmup：`--warmup-steps 1000`
- 检查 `d_model` 是否是 `nhead` 的倍数
- 尝试 `--d-model 64 --nhead 2`

### Q3：Accuracy 卡在 ~90% 不上去了

增加 `--train-steps` 到 8000，或增大 `--d-model` 到 256。

### Q4：可视化没有注意力权重

这通常是因为 PyTorch 的 `nn.MultiheadAttention` 在某些配置下不返回 attention weights。检查：

```bash
python -c "import torch; print(torch.__version__)"
```

确保 PyTorch >= 2.0。如果问题持续，可以在 visualize.py 末尾添加 debug 输出查看 `attn_storage` 是否为空。

### Q5：内存不足

减小 `--batch-size`（如 32 或 16）。

### Q6：可视化中文字体乱码

这是 matplotlib 字体问题。在 `visualize.py` 开头添加：

```python
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
```

或安装中文字体后修改为你的字体名。

---

## 进阶延伸

掌握 Copy Task 后，可以尝试这些变体来学习更多：

| 任务 | 修改点 | 学什么 |
|------|--------|--------|
| **Reverse Task** | labels = values[::-1] | 更复杂的位置映射 |
| **Sorting Task** | labels = sorted(values) | 比较 + 排序算法学习 |
| **Binary Addition** | 输入 `101+011`，输出 `1000` | 算法推理 |
| **Char-level LM** | 用 `min(shakespeare)` 训练 next-char | 真实数据上的语言模型 |
| **机器翻译 (tiny)** | 小规模 en→zh 数据集 | 完整的 seq2seq 任务 |

---

## 文件说明

```
copy_task/
├── README.md          # 这个文件
├── requirements.txt    # 依赖
├── model.py           # Transformer 模型 + 位置编码
├── train.py           # 训练脚本 + 数据生成 + 交互式 Demo
├── visualize.py       # Attention 权重可视化
└── checkpoints/       # 模型保存目录（训练后自动生成）
    └── copy_transformer.pt
```

---

## 参考

- **Attention Is All You Need** — Vaswani et al., 2017
- **The Annotated Transformer** — Harvard NLP (http://nlp.seas.harvard.edu/annotated-transformer/)
- **PyTorch Transformer Tutorial** — https://pytorch.org/tutorials/beginner/transformer_tutorial.html
