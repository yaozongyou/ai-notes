"""
Copy Task — Attention 权重可视化
================================
加载训练好的模型，对一条样本进行推理，并提取 Attention 权重矩阵进行可视化。

核心洞察：
  对于 Copy Task，Cross-Attention 的权重应该呈现对角分布：
  输出位置 i 的注意力峰值正好落在输入位置 i 上。

用法：
    python visualize.py                          # 加载默认检查点
    python visualize.py --checkpoint path.pt     # 指定检查点
    python visualize.py --seq-len 8              # 使用不同长度

输出：
    attention_weights.png  — 多子图 Attention 可视化
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无头模式（不需要 GUI）

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from model import TransformerCopyModel

# 特殊 Token
PAD_TOKEN = 0
SOS_TOKEN = 1
EOS_TOKEN = 2
NUM_VALUES = 20


# ──────────────────────────────────────────────────────────────────────────────
# Hook 机制：捕获 Attention 权重
# ──────────────────────────────────────────────────────────────────────────────

def register_attention_hooks(model):
    """
    在模型中所有 MultiheadAttention 层上注册 forward hooks，
    用于捕获每次前向传播的 attention weights。

    nn.MultiheadAttention 在 PyTorch 中返回 (output, attn_weights)，
    其中 attn_weights shape: (batch, num_heads, tgt_len, src_len)

    Returns:
        storage: dict {layer_name: attention_weights}
        handles: list of hook handles (保留引用防止被 GC)
    """
    storage = {}
    handles = []

    def make_hook(name):
        def hook(module, _input, output):
            # output 可能是 tuple (output_tensor, attn_weights) 或单 tensor
            if isinstance(output, tuple) and len(output) >= 2:
                attn_weights = output[1]
                if attn_weights is not None:
                    storage[name] = attn_weights.detach().cpu()
        return hook

    for full_name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            handle = module.register_forward_hook(make_hook(full_name))
            handles.append(handle)

    return storage, handles


def identify_attention_layers(storage: dict) -> dict:
    """
    对捕获的 attention weights 做自动分类：
      - encoder_self: Encoder 的 Self-Attention
      - decoder_self: Decoder 的 Masked Self-Attention
      - decoder_cross: Decoder 的 Cross-Attention

    Returns:
        {category: [(layer_name, attn_weights), ...]}
    """
    result = {"encoder_self": [], "decoder_self": [], "decoder_cross": []}

    for name in storage:
        if "encoder" in name.lower() and "decoder" not in name.lower():
            result["encoder_self"].append(name)
        elif "decoder" in name.lower():
            # PyTorch 内部：
            #   decoder.layers.0.self_attn  → decoder self-attention
            #   decoder.layers.0.multihead_attn → decoder cross-attention
            if "self_attn" in name:
                result["decoder_self"].append(name)
            elif "multihead_attn" in name:
                result["decoder_cross"].append(name)

    # 排序使输出一致
    for k in result:
        result[k].sort()

    return result


# ──────────────────────────────────────────────────────────────────────────────
# 数据准备
# ──────────────────────────────────────────────────────────────────────────────

def make_sample(seq_len: int, numbers: list[int] = None):
    """
    构造一条样本。

    Args:
        seq_len: 数字个数
        numbers: 可选的自定义数字列表
    Returns:
        src: (1, seq_len + 2) tensor
        num_list: 数字列表（供显示用）
    """
    if numbers is not None:
        num_list = numbers
    else:
        # 随机生成
        num_list = list(np.random.randint(0, NUM_VALUES, size=seq_len))

    # 转换为 token IDs: 数字 0->3, 数字 1->4, ...
    tokens = [n + 3 for n in num_list]

    src = torch.tensor([[SOS_TOKEN] + tokens + [EOS_TOKEN]], dtype=torch.long)
    return src, num_list


# ──────────────────────────────────────────────────────────────────────────────
# 可视化逻辑
# ──────────────────────────────────────────────────────────────────────────────

def plot_attention(attn_storage, categories, num_list, save_path, args):
    """
    将捕获的 attention weights 绘制成多子图。
    """
    # 让 matplotlib 使用中文字体（如果有的话）
    try:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC',
                                            'DejaVu Sans', 'SimHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass

    # 收集所有要画的 layer
    all_layers = []
    for cat in ["encoder_self", "decoder_self", "decoder_cross"]:
        for name in categories[cat]:
            all_layers.append((cat, name))

    if not all_layers:
        print("Warning: No attention weights captured. "
              "This can happen with certain PyTorch versions or configurations.")
        return

    n_layers = len(all_layers)
    n_cols = 3  # 每行最多 3 列
    n_rows = (n_layers + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4.5 * n_rows),
        squeeze=False,
    )

    token_labels = ["SOS"] + [str(n) for n in num_list] + ["EOS"]
    seq_len = len(token_labels)

    for idx, (cat, name) in enumerate(all_layers):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row][col]

        attn = attn_storage[name]  # (batch, nhead, tgt_len, src_len)

        # 取第一个样本，对所有 head 取平均
        weights = attn[0].mean(dim=0).numpy()  # (tgt_len, src_len)

        # 注意：对于 Cross-Attention，tgt_len 是 Decoder 侧长度，src_len 是 Encoder 侧长度
        tgt_len, src_len = weights.shape

        im = ax.imshow(weights, cmap="Blues", aspect="auto", vmin=0, vmax=1)

        # 轴标签
        cat_label = {
            "encoder_self": "Encoder Self-Attn",
            "decoder_self": "Decoder Masked Self-Attn",
            "decoder_cross": "Decoder Cross-Attn",
        }.get(cat, cat)

        # 截取简洁的 layer 名
        short_name = name.replace("encoder.layers.", "EncL")
        short_name = short_name.replace("decoder.layers.", "DecL")
        short_name = short_name.replace(".self_attn", " self")
        short_name = short_name.replace(".multihead_attn", " cross")

        ax.set_title(f"{cat_label}\n{short_name}", fontsize=10, fontweight="bold")

        # 设置 tick labels
        if tgt_len <= 15:
            ax.set_xticks(range(src_len))
            ax.set_yticks(range(tgt_len))
            if tgt_len == seq_len:
                ax.set_xticklabels(token_labels, rotation=45, ha="right", fontsize=7)
                ax.set_yticklabels(token_labels, fontsize=7)
            else:
                ax.set_xticklabels(token_labels[:src_len], rotation=45, ha="right", fontsize=7)
                ax.set_yticklabels(token_labels[:tgt_len], fontsize=7)
        else:
            ax.set_xticks([0, src_len - 1])
            ax.set_yticks([0, tgt_len - 1])

        ax.set_xlabel("Key (source)")
        ax.set_ylabel("Query (target)")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # 对 Cross-Attention 高亮对角线
        if cat == "decoder_cross":
            diagonal_len = min(tgt_len, src_len)
            for i in range(diagonal_len):
                ax.add_patch(
                    plt.Rectangle(
                        (i - 0.5, i - 0.5), 1, 1,
                        fill=False, edgecolor="red", linewidth=1.5, linestyle="--",
                    )
                )

    # 隐藏多余的子图
    for idx in range(n_layers, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row][col].set_visible(False)

    plt.suptitle(
        f"Transformer Attention Weights — Copy Task\n"
        f"Input: [{' '.join(str(n) for n in num_list)}]   "
        f"(Red dashed boxes on Cross-Attn = copy diagonal)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to: {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualize Transformer attention weights for Copy Task",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/copy_transformer.pt",
        help="Path to saved checkpoint",
    )
    parser.add_argument(
        "--seq-len", type=int, default=10,
        help="Sequence length for the demo sample",
    )
    parser.add_argument(
        "--output", type=str, default="attention_weights.png",
        help="Output image path",
    )
    parser.add_argument(
        "--numbers", type=int, nargs="*", default=None,
        help="Custom input numbers (e.g., 7 3 1 9 2)",
    )
    args = parser.parse_args()

    # ---- 检查检查点是否存在 ----
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        print(f"\nPlease train the model first:")
        print(f"  cd copy_task")
        print(f"  python train.py")
        sys.exit(1)

    # ---- 加载模型 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = TransformerCopyModel(
        vocab_size=checkpoint["vocab_size"],
        d_model=checkpoint["d_model"],
        nhead=checkpoint["nhead"],
        num_layers=checkpoint["num_layers"],
        dim_feedforward=checkpoint["dim_feedforward"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    trained_acc = checkpoint.get("accuracy", "?")
    print(f"  Trained accuracy: {trained_acc}")
    print(f"  d_model={checkpoint['d_model']}, layers={checkpoint['num_layers']}, "
          f"heads={checkpoint['nhead']}")

    # ---- 注册 hooks ----
    attn_storage, hook_handles = register_attention_hooks(model)

    # ---- 准备样本 ----
    if args.numbers is not None:
        seq_len = len(args.numbers)
        src, num_list = make_sample(seq_len, numbers=args.numbers)
    else:
        src, num_list = make_sample(args.seq_len)

    print(f"\nInput sequence: {['SOS'] + [str(n) for n in num_list] + ['EOS']}")
    src = src.to(device)

    # ---- 前向传播（自回归生成方式，以触发 attention hooks） ----
    # 自回归生成，每步都会触发 attention。我们做一次完整生成。
    with torch.no_grad():
        output = model.generate(
            src, max_len=len(num_list) + 3,
            sos_token=SOS_TOKEN, eos_token=EOS_TOKEN,
        )

    # 解析输出
    output_tokens = output[0].tolist()
    output_numbers = []
    for t in output_tokens[1:]:
        if t == EOS_TOKEN:
            break
        output_numbers.append(t - 3)

    print(f"Output sequence: {['SOS'] + [str(n) for n in output_numbers] + ['EOS']}")
    match = "✓ MATCH" if num_list == output_numbers else "✗ MISMATCH"
    print(f"Result: {match}")

    # 过滤：只保留最后一层 Decoder 的 Cross-Attention（最有信息量）
    # 但我们也保留所有层以供完整对比
    categories = identify_attention_layers(attn_storage)

    print(f"\nCaptured attention layers:")
    for cat in ["encoder_self", "decoder_self", "decoder_cross"]:
        layers = categories[cat]
        print(f"  {cat}: {len(layers)} layer(s)")
        for name in layers:
            shape = attn_storage[name].shape
            print(f"    {name}: attn shape = {shape}")

    # ---- 绘图 ----
    plot_attention(attn_storage, categories, num_list, args.output, args)

    # 清理 hooks
    for h in hook_handles:
        h.remove()

    print("\nDone.")


if __name__ == "__main__":
    main()
