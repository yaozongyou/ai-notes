"""
Copy Task — 训练脚本
====================
在随机生成的序列上训练 Encoder-Decoder Transformer，学习"复制"任务。

用法：
    python train.py              # 使用默认参数训练
    python train.py --help       # 查看所有参数

训练完成后：
    - 模型保存到 checkpoints/copy_transformer.pt
    - 训练日志输出到终端
"""

import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from model import TransformerCopyModel


# ──────────────────────────────────────────────────────────────────────────────
# 配置参数
# ──────────────────────────────────────────────────────────────────────────────

# 特殊 Token 定义
PAD_TOKEN = 0   # Padding（填充）
SOS_TOKEN = 1   # Start of Sequence（序列开始）
EOS_TOKEN = 2   # End of Sequence（序列结束）

# 数字 Token：3 ~ 22（共 20 个不同"单词"，代表要复制的数值）
NUM_VALUES = 20
VOCAB_SIZE = 3 + NUM_VALUES  # PAD + SOS + EOS + 20 个数字 = 23


# ──────────────────────────────────────────────────────────────────────────────
# 数据生成
# ──────────────────────────────────────────────────────────────────────────────

def generate_batch(
    batch_size: int,
    seq_len: int,
    num_values: int = NUM_VALUES,
    sos_token: int = SOS_TOKEN,
    eos_token: int = EOS_TOKEN,
    pad_token: int = PAD_TOKEN,
):
    """
    随机生成一批 Copy Task 数据。

    逻辑：
        full_seq = [SOS, 7, 3, 1, 9, 2, EOS]      ← 完整的输入/输出序列

        src     = full_seq                            ← Encoder 输入
        tgt_in  = full_seq                            ← Decoder 输入（Teacher Forcing）
        labels  = [7, 3, 1, 9, 2, EOS, PAD]          ← 每个位置应该预测的 token

    注意 labels 比 tgt_in 多 shift 一位：
        - 位置 0 输入 SOS，应该输出 7
        - 位置 1 输入 7，  应该输出 3
        - ...
        - 最后一位预测 PAD（会被 CrossEntropyLoss 的 ignore_index 忽略）

    Returns:
        src:     (batch_size, seq_len + 2)       Encoder 输入
        tgt_in:  (batch_size, seq_len + 2)       Decoder 输入
        labels:  (batch_size, seq_len + 2)       标签
    """
    # 生成随机数字序列: (batch_size, seq_len)，值范围 [3, 3+num_values)
    values = torch.randint(
        3, 3 + num_values, (batch_size, seq_len), dtype=torch.long
    )

    # 拼成完整序列: [SOS | 随机数字... | EOS]
    full_seq = torch.cat(
        [
            torch.full((batch_size, 1), sos_token, dtype=torch.long),
            values,
            torch.full((batch_size, 1), eos_token, dtype=torch.long),
        ],
        dim=1,
    )  # (batch_size, seq_len + 2)

    # Encoder 输入 = 完整序列
    src = full_seq

    # Decoder 输入 = 完整序列（Teacher Forcing 用）
    tgt_in = full_seq

    # 标签 = 右移一位，最后补 PAD
    # labels[0] = full_seq[1]  (SOS → 第一个数字)
    # labels[1] = full_seq[2]  (第一个数字 → 第二个数字)
    # ...
    # labels[-2] = full_seq[-1] (数字 → EOS)
    # labels[-1] = PAD           (EOS → 忽略)
    labels = torch.cat(
        [full_seq[:, 1:], torch.full((batch_size, 1), pad_token, dtype=torch.long)],
        dim=1,
    )

    return src, tgt_in, labels


# ──────────────────────────────────────────────────────────────────────────────
# 评估函数
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_accuracy(
    model: TransformerCopyModel,
    batch_size: int = 128,
    seq_len: int = 10,
    num_batches: int = 10,
) -> float:
    """
    用自回归生成评估 Copy Task 准确率。

    随机生成 num_batches 批数据，逐 token 自回归生成，统计完全匹配的比例。
    """
    model.eval()
    total_correct = 0
    total_samples = 0

    for _ in range(num_batches):
        src, _, _ = generate_batch(batch_size, seq_len)

        # 自回归生成
        output = model.generate(
            src, max_len=seq_len + 2, sos_token=SOS_TOKEN, eos_token=EOS_TOKEN
        )

        # 检查生成的序列是否和输入完全一致
        # 注意：output 包含 SOS，所以要比较 output[:, 1:] 和 src[:, 1:]
        # （因为 src 也包含 SOS）
        matches = (output[:, 1:] == src[:, 1:]).all(dim=1)
        total_correct += matches.sum().item()
        total_samples += batch_size

    return total_correct / total_samples


# ──────────────────────────────────────────────────────────────────────────────
# 训练主流程
# ──────────────────────────────────────────────────────────────────────────────

def train(args):
    """训练主函数。"""

    # ---- 随机种子 ----
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- 检查点目录 ----
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ---- 设备 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- 构建模型 ----
    model = TransformerCopyModel(
        vocab_size=VOCAB_SIZE,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"  d_model={args.d_model}, nhead={args.nhead}, "
          f"num_layers={args.num_layers}, d_ff={args.dim_feedforward}")

    # ---- 损失函数 & 优化器 ----
    # ignore_index=PAD_TOKEN：PAD 位置的 loss 不参与反向传播
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9
    )

    # ---- 学习率调度器（warmup + 余弦衰减） ----
    # 使用论文中类似的 warmup 策略，防止训练初期震荡
    def lr_lambda(step):
        warmup = args.warmup_steps
        if step < warmup:
            return float(step) / max(1, warmup)
        # 余弦衰减
        progress = float(step - warmup) / max(1, args.train_steps - warmup)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- 训练循环 ----
    model.train()
    best_accuracy = 0.0
    train_start = time.time()

    print(f"\n{'='*60}")
    print(f"Training started: {args.train_steps} steps, batch_size={args.batch_size}")
    print(f"Sequence length: {args.seq_len} random values")
    print(f"Vocab size: {VOCAB_SIZE} (PAD=0, SOS=1, EOS=2, values=3..{2+NUM_VALUES})")
    print(f"{'='*60}\n")

    for step in range(1, args.train_steps + 1):
        # ---- 生成一批数据 ----
        src, tgt_in, labels = generate_batch(
            args.batch_size, args.seq_len,
            sos_token=SOS_TOKEN, eos_token=EOS_TOKEN, pad_token=PAD_TOKEN,
        )
        src = src.to(device)
        tgt_in = tgt_in.to(device)
        labels = labels.to(device)

        # ---- 前向传播 + 损失计算 ----
        optimizer.zero_grad()

        logits = model(src, tgt_in)
        # logits: (batch_size, tgt_seq_len, vocab_size)
        # labels: (batch_size, tgt_seq_len)
        # CrossEntropyLoss 需要 (N, vocab_size) 和 (N,)
        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            labels.reshape(-1),
        )

        # ---- 反向传播 ----
        loss.backward()

        # 梯度裁剪：防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()
        scheduler.step()

        # ---- 日志输出 ----
        if step % args.log_interval == 0:
            elapsed = time.time() - train_start
            steps_per_sec = step / elapsed
            lr_current = scheduler.get_last_lr()[0]
            print(
                f"Step {step:6d}/{args.train_steps} | "
                f"Loss: {loss.item():.4f} | "
                f"LR: {lr_current:.2e} | "
                f"Speed: {steps_per_sec:.1f} st/s | "
                f"Elapsed: {elapsed:.0f}s"
            )

        # ---- 验证 + 保存检查点 ----
        if step % args.eval_interval == 0 or step == args.train_steps:
            model.eval()
            accuracy = evaluate_accuracy(model, batch_size=128, seq_len=args.seq_len)
            elapsed = time.time() - train_start
            print(
                f"\n  >>> Eval @ Step {step}: "
                f"Accuracy = {accuracy:.2%} | "
                f"Time = {elapsed:.0f}s\n"
            )
            model.train()

            # 保存最佳模型
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                checkpoint_path = checkpoint_dir / "copy_transformer.pt"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "vocab_size": VOCAB_SIZE,
                        "d_model": args.d_model,
                        "nhead": args.nhead,
                        "num_layers": args.num_layers,
                        "dim_feedforward": args.dim_feedforward,
                        "seq_len": args.seq_len,
                        "accuracy": accuracy,
                        "step": step,
                    },
                    checkpoint_path,
                )
                print(f"  >>> Saved best checkpoint to {checkpoint_path} "
                      f"(acc={accuracy:.2%})\n")

    # ---- 训练结束 ----
    total_time = time.time() - train_start
    print(f"\n{'='*60}")
    print(f"Training finished in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"Best accuracy: {best_accuracy:.2%}")
    print(f"Model saved to: {checkpoint_dir / 'copy_transformer.pt'}")
    print(f"{'='*60}")

    return model, best_accuracy


# ──────────────────────────────────────────────────────────────────────────────
# 交互式推理 Demo
# ──────────────────────────────────────────────────────────────────────────────

def interactive_demo(model_path: str):
    """加载训练好的模型，进行交互式推理演示。"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = TransformerCopyModel(
        vocab_size=checkpoint["vocab_size"],
        d_model=checkpoint["d_model"],
        nhead=checkpoint["nhead"],
        num_layers=checkpoint["num_layers"],
        dim_feedforward=checkpoint["dim_feedforward"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    seq_len = checkpoint.get("seq_len", 10)
    acc = checkpoint.get("accuracy", "?")
    print(f"\nModel loaded. Trained accuracy: {acc}")
    print(f"Model: d_model={checkpoint['d_model']}, "
          f"layers={checkpoint['num_layers']}, heads={checkpoint['nhead']}")

    print("\n" + "=" * 50)
    print("Interactive Copy Task Demo")
    print("=" * 50)
    print(f"Enter {seq_len} numbers (0-{NUM_VALUES-1}):")
    print("  Example: 7 3 1 9 2 5 8 4 6 0")
    print("  Type 'q' to quit\n")

    while True:
        try:
            user_input = input("> ").strip()
            if user_input.lower() == 'q':
                break

            # 解析输入
            parts = user_input.split()
            numbers = [int(p) for p in parts]

            if len(numbers) != seq_len:
                print(f"  Need exactly {seq_len} numbers, got {len(numbers)}")
                continue

            if not all(0 <= n < NUM_VALUES for n in numbers):
                print(f"  Numbers must be in [0, {NUM_VALUES-1}]")
                continue

            # 构造输入
            src = torch.tensor(
                [[SOS_TOKEN] + [n + 3 for n in numbers] + [EOS_TOKEN]],
                dtype=torch.long, device=device,
            )

            # 推理
            output = model.generate(
                src, max_len=seq_len + 3, sos_token=SOS_TOKEN, eos_token=EOS_TOKEN
            )

            # 解析输出
            output_tokens = output[0].tolist()
            # 去掉 SOS token
            output_numbers = []
            for t in output_tokens[1:]:
                if t == EOS_TOKEN:
                    break
                output_numbers.append(t - 3)

            input_str = " ".join(str(n) for n in numbers)
            output_str = " ".join(str(n) for n in output_numbers)
            match = "✓ MATCH" if numbers == output_numbers else "✗ MISMATCH"
            print(f"  Input:  [{input_str}]")
            print(f"  Output: [{output_str}]  {match}")
            print()

        except (ValueError, IndexError):
            print("  Invalid input. Enter numbers separated by spaces.")
        except KeyboardInterrupt:
            print()
            break
        except EOFError:
            break


# ──────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train a Transformer to copy sequences",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 训练参数
    parser.add_argument("--train-steps", type=int, default=5000,
                        help="Total training steps")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--seq-len", type=int, default=10,
                        help="Number of random values in each sequence")

    # 模型参数
    parser.add_argument("--d-model", type=int, default=128,
                        help="Model dimension")
    parser.add_argument("--nhead", type=int, default=4,
                        help="Number of attention heads")
    parser.add_argument("--num-layers", type=int, default=2,
                        help="Number of encoder/decoder layers")
    parser.add_argument("--dim-feedforward", type=int, default=512,
                        help="Feedforward network inner dimension")
    parser.add_argument("--max-len", type=int, default=64,
                        help="Maximum sequence length")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout probability")

    # 优化器参数
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Peak learning rate")
    parser.add_argument("--warmup-steps", type=int, default=500,
                        help="Warmup steps")
    parser.add_argument("--grad-clip", type=float, default=1.0,
                        help="Gradient clipping norm")

    # 日志 & 保存
    parser.add_argument("--log-interval", type=int, default=100,
                        help="Log loss every N steps")
    parser.add_argument("--eval-interval", type=int, default=500,
                        help="Evaluate and save checkpoint every N steps")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory for model checkpoints")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    # 模式
    parser.add_argument("--demo", type=str, default=None,
                        help="Run interactive demo with a saved checkpoint path")

    args = parser.parse_args()

    if args.demo:
        interactive_demo(args.demo)
    else:
        train(args)


if __name__ == "__main__":
    main()
