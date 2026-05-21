"""
Copy Task — Encoder-Decoder Transformer 实现
=============================================
一个简洁、可读的 Transformer 实现，专门用于 "序列复制" 这个玩具任务。

设计原则：
  - 使用 PyTorch 内置的 TransformerEncoderLayer / TransformerDecoderLayer（保证正确性）
  - 手写位置编码（理解论文公式的关键部分）
  - Pre-LN 架构（比原始论文的 Post-LN 训练更稳定）
  - 丰富的注释，与论文公式一一对应

参考：Attention Is All You Need (Vaswani et al., 2017)
"""

import math
import torch
import torch.nn as nn


# ==============================================================================
# 1. 位置编码（Positional Encoding）
#    论文公式：PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
#             PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
#    作用：给 Self-Attention 注入"顺序感"。没有它，模型看不出 "1 3 5" 和 "5 3 1"
#    的区别——因为 Attention(Q, K, V) 的计算对位置排列是无感的。
# ==============================================================================
class PositionalEncoding(nn.Module):
    """Sinusoidal 位置编码（论文 3.5 节）"""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: 模型维度（论文中 = 512，我们这里用 128）
            max_len: 支持的最大序列长度
            dropout: Dropout 概率
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # pos: shape (max_len, 1)，每一行代表一个位置
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term: shape (d_model/2,)
        # 计算 1 / 10000^(2i/d_model)  —— 不同维度的频率不同
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )

        # 偶数维度用 sin，奇数维度用 cos
        pe[:, 0::2] = torch.sin(position * div_term)  # PE(pos, 2i)
        pe[:, 1::2] = torch.cos(position * div_term)  # PE(pos, 2i+1)

        # 增加 batch 维度: (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # register_buffer：不是模型参数（不参与梯度更新），但会被 .to(device) 和
        # state_dict() 正确管理
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model)  —— 已经过 Embedding 的向量
        Returns:
            (batch_size, seq_len, d_model)  —— 加上位置信息后的向量
        """
        x = x + self.pe[:, :x.size(1), :]  # 位置编码直接加到词向量上
        return self.dropout(x)


# ==============================================================================
# 2. Transformer Encoder-Decoder 模型
#
#    架构（与论文图 1 对应）：
#
#    Encoder:                      Decoder:
#    ┌──────────────┐              ┌──────────────────────┐
#    │ Embedding    │              │ Embedding + PE       │
#    │   + PE       │              │        │             │
#    │     │        │              │ Masked Self-Atten    │ ← 只能看到已生成的词
#    │ Self-Attn    │              │   + Add & Norm       │
#    │ + Add&Norm   │   ────────→  │ Cross-Attention      │ ← Q 来自 Decoder,
#    │ Feed-Forward │   (memory)   │   + Add & Norm       │   K,V 来自 Encoder
#    │ + Add&Norm   │              │ Feed-Forward         │
#    │     │        │              │   + Add & Norm       │
#    │  × N layers  │              │        │             │
#    └──────────────┘              │  × N layers          │
#                                  │  Linear → Softmax    │
#                                  └──────────────────────┘
# ==============================================================================
class TransformerCopyModel(nn.Module):
    """
    Encoder-Decoder Transformer，专为 Copy Task 设计。

    输入:  [SOS, 7, 3, 1, 9, 2, EOS]
    输出:  [7, 3, 1, 9, 2, EOS]  ← 自回归预测（teacher forcing 或 autoregressive）
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        max_len: int = 64,
        dropout: float = 0.1,
    ):
        """
        Args:
            vocab_size: 词汇表大小（数字 + 特殊 token）
            d_model: 模型维度（词向量 / 隐藏状态的维度）
            nhead: 多头注意力头数（必须能整除 d_model）
            num_layers: Encoder 和 Decoder 各叠几层
            dim_feedforward: FFN 内部维度（通常是 d_model × 4）
            max_len: 最大序列长度
            dropout: Dropout 概率
        """
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        # ---- 嵌入层 + 位置编码 ----
        # Encoder 和 Decoder 共享同一个 Embedding 矩阵
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)

        # ---- Encoder ----
        # norm_first=True → Pre-LN（先 LayerNorm，再过 Sublayer）
        # 比原论文的 Post-LN 训练更稳定，是现代 Transformer 的标准做法
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',       # GELU 比 ReLU 在现代实践中效果更好
            batch_first=True,        # 输入形状 (batch, seq, d_model) 而不是 (seq, batch, d_model)
            norm_first=True,         # Pre-LN
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # ---- Decoder ----
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        # ---- 输出投影 ----
        # 把 d_model 维映射到 vocab_size 维，然后 softmax 得到下一个 token 的概率分布
        self.output_projection = nn.Linear(d_model, vocab_size)

        # 初始化参数
        self._init_parameters()

    def _init_parameters(self):
        """Xavier / Kaiming 初始化，帮助训练快速收敛。"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_padding_mask: torch.Tensor | None = None,
        tgt_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        一次前向传播（训练时使用 Teacher Forcing）。

        Args:
            src: (batch_size, src_seq_len)  — Encoder 输入（含 SOS 和 EOS）
            tgt: (batch_size, tgt_seq_len)  — Decoder 输入（Teacher Forcing 用的目标序列）
            src_padding_mask: (batch_size, src_seq_len)  — 置 True 的位置被忽略
            tgt_padding_mask: (batch_size, tgt_seq_len)  — 同上

        Returns:
            logits: (batch_size, tgt_seq_len, vocab_size)
                    每个位置的词表得分，配合 CrossEntropyLoss 使用
        """
        # ---- 因果 mask：Decoder 自注意力不能偷看未来 ----
        # generate_square_subsequent_mask 生成上三角为 -inf 的矩阵
        # 形状: (tgt_seq_len, tgt_seq_len)
        # 例如 seq_len=3 → [[0,  -inf, -inf],
        #                    [0,    0, -inf],
        #                    [0,    0,    0]]
        tgt_seq_len = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len)
        tgt_mask = tgt_mask.to(tgt.device)

        # ---- Encoder ----
        # 论文中 Embedding 要乘以 sqrt(d_model)，防止 Embedding 方差过小
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
        memory = self.encoder(
            src_emb,
            src_key_padding_mask=src_padding_mask,
        )
        # memory: (batch_size, src_seq_len, d_model) —— 编码后的"记忆"

        # ---- Decoder ----
        tgt_emb = self.pos_encoder(self.embedding(tgt) * math.sqrt(self.d_model))
        decoder_output = self.decoder(
            tgt_emb,
            memory,                              # Cross-Attention 用的 K, V
            tgt_mask=tgt_mask,                   # 因果 mask
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        # decoder_output: (batch_size, tgt_seq_len, d_model)

        # ---- 输出投影 ----
        logits = self.output_projection(decoder_output)
        # logits: (batch_size, tgt_seq_len, vocab_size)

        return logits

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int,
        sos_token: int,
        eos_token: int,
    ) -> torch.Tensor:
        """
        自回归生成（推理时使用）。

        Args:
            src: (batch_size, src_seq_len)  — Encoder 输入
            max_len: 最大生成长度
            sos_token: Start-Of-Sequence 的 token id
            eos_token: End-Of-Sequence 的 token id

        Returns:
            generated: (batch_size, generated_seq_len)
                      包含 SOS 和生成的 token 序列
        """
        self.eval()
        batch_size = src.size(0)

        # Step 1: Encoder 一次性编码整个输入序列
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
        memory = self.encoder(src_emb)
        # memory: (batch_size, src_seq_len, d_model) —— 包含整个输入的上下文信息

        # Step 2: 从 SOS token 开始，逐 token 生成
        decoder_input = torch.full(
            (batch_size, 1), sos_token, dtype=torch.long, device=src.device
        )

        for _ in range(max_len - 1):
            # 生成因果 mask（随 decoder_input 长度增长而增大）
            tgt_seq_len = decoder_input.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len)
            tgt_mask = tgt_mask.to(src.device)

            # Decoder 前向传播
            tgt_emb = self.pos_encoder(
                self.embedding(decoder_input) * math.sqrt(self.d_model)
            )
            decoder_output = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)

            # 只取最后一个位置的 logits（其他位置已经生成过了）
            last_logits = self.output_projection(decoder_output[:, -1:, :])
            # last_logits: (batch_size, 1, vocab_size)

            # Greedy decoding：选概率最大的 token
            next_token = last_logits.argmax(dim=-1)  # (batch_size, 1)

            # 拼到已生成的序列后面
            decoder_input = torch.cat([decoder_input, next_token], dim=1)

            # 如果所有序列都生成了 EOS，提前停止
            if (next_token == eos_token).all():
                break

        return decoder_input


# ==============================================================================
# 快速测试：验证模型能跑通
# ==============================================================================
if __name__ == "__main__":
    vocab_size = 23
    model = TransformerCopyModel(vocab_size=vocab_size)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created. Total parameters: {total_params:,}")

    # 模拟一个 batch
    batch_size = 2
    seq_len = 12
    src = torch.randint(0, vocab_size, (batch_size, seq_len))
    tgt = torch.randint(0, vocab_size, (batch_size, seq_len))

    # 前向传播
    logits = model(src, tgt)
    print(f"Input shape:  {src.shape}")
    print(f"Output shape: {logits.shape}")  # (2, 12, 23)

    # 自回归生成
    generated = model.generate(src, max_len=seq_len, sos_token=1, eos_token=2)
    print(f"Generated shape: {generated.shape}")
    print("✓ Model forward + generate pass")
