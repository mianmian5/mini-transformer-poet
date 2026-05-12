import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# 1. RMSNorm：归一化层
# 作用：把每层的输出拉到稳定范围，让训练更稳定
# 相比LayerNorm：省去了计算均值的步骤，更快
# ============================================================
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 可学习的缩放参数，初始值为1（不改变输出）
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: [batch, seq_len, dim]
        # 计算每个token向量的均方根
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-8)
        # 除以rms完成归一化，乘以weight做可学习缩放
        return self.weight * x / rms


# ============================================================
# 2. Attention：注意力机制
# 作用：让每个token参考其他token，融合上下文信息
# 核心：Q*K计算相关度，用相关度加权提取V
# ============================================================
class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads  # 每个头的维度，如768//8=96

        # Q K V 各自独立的线性变换
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        # 输出线性变换
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        bsz, seq_len, dim = x.shape

        # 第一步：生成Q K V，形状都是[bsz, seq_len, dim]
        xq = self.q_proj(x)
        xk = self.k_proj(x)
        xv = self.v_proj(x)

        # 第二步：拆分成多头
        # [bsz, seq_len, dim] → [bsz, seq_len, n_heads, head_dim]
        # → transpose → [bsz, n_heads, seq_len, head_dim]
        # 把n_heads提前，让每个头独立计算Attention
        xq = xq.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        xk = xk.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        xv = xv.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 第三步：计算注意力分数
        # xq @ xk.T：[bsz, n_heads, seq_len, head_dim] @ [bsz, n_heads, head_dim, seq_len]
        # 结果：[bsz, n_heads, seq_len, seq_len]，每个token对每个token的相关度
        # 除以sqrt(head_dim)：防止分数太大导致梯度消失
        scores = xq @ xk.transpose(-2, -1) / math.sqrt(self.head_dim)

        # 第四步：因果mask，不能看未来的token
        # triu(1)：只保留右上角（对角线上方），这些位置是未来token
        # 设为-inf，softmax后变成0，相当于看不到
        mask = torch.full((seq_len, seq_len), float('-inf'), device=x.device).triu(1)
        scores = scores + mask

        # 第五步：softmax，把分数变成概率，每行加起来=1
        scores = F.softmax(scores, dim=-1)

        # 第六步：用概率加权提取V，得到融合了上下文的表示
        output = scores @ xv  # [bsz, n_heads, seq_len, head_dim]

        # 第七步：合并多头
        # transpose回来：[bsz, seq_len, n_heads, head_dim]
        # reshape：[bsz, seq_len, dim]
        output = output.transpose(1, 2).reshape(bsz, seq_len, dim)

        # 最后过一个线性变换
        return self.o_proj(output)


# ============================================================
# 3. FFN：前馈网络
# 作用：对每个token独立做深度变换，存储知识
# 先升维再降维：在更高维空间提取复杂特征
# SwiGLU：门控机制，动态决定哪些特征通过
# ============================================================
class FFN(nn.Module):
    def __init__(self, dim, intermediate_dim):
        super().__init__()
        # 两路并行升维
        self.gate_proj = nn.Linear(dim, intermediate_dim, bias=False)  # 门控
        self.up_proj   = nn.Linear(dim, intermediate_dim, bias=False)  # 特征
        # 降维回原始维度
        self.down_proj = nn.Linear(intermediate_dim, dim, bias=False)

    def forward(self, x):
        # SwiGLU：silu(gate) * up，门控决定每个维度通过多少信息
        # 再通过down_proj降维回原始维度
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ============================================================
# 4. TransformerBlock：一个完整的Transformer层
# 结构：Pre-Norm + Attention + 残差 + Pre-Norm + FFN + 残差
# Pre-Norm：先归一化再计算，训练更稳定
# 残差连接：x + f(x)，解决深层网络梯度消失问题
# ============================================================
class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, intermediate_dim):
        super().__init__()
        self.norm1 = RMSNorm(dim)   # Attention前的归一化
        self.attn  = Attention(dim, n_heads)
        self.norm2 = RMSNorm(dim)   # FFN前的归一化
        self.ffn   = FFN(dim, intermediate_dim)

    def forward(self, x):
        # Pre-Norm + Attention + 残差
        x = x + self.attn(self.norm1(x))
        # Pre-Norm + FFN + 残差
        x = x + self.ffn(self.norm2(x))
        return x


# ============================================================
# 5. Transformer：完整模型
# 结构：Embedding → N个Block → RMSNorm → 输出层
# ============================================================
class Transformer(nn.Module):
    def __init__(self, vocab_size, dim, n_layers, n_heads, intermediate_dim):
        super().__init__()
        # 词嵌入：把token id转成dim维向量
        self.embedding = nn.Embedding(vocab_size, dim)
        # N个TransformerBlock
        self.layers = nn.ModuleList([
            TransformerBlock(dim, n_heads, intermediate_dim)
            for _ in range(n_layers)
        ])
        # 最后的归一化
        self.norm = RMSNorm(dim)
        # 输出层：把dim维向量映射到词表大小，每个词一个分数
        self.output = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids, labels=None):
        # 词嵌入：[bsz, seq_len] → [bsz, seq_len, dim]
        x = self.embedding(input_ids)

        # 依次经过每个Block，形状不变，内容越来越丰富
        for layer in self.layers:
            x = layer(x)

        # 最后归一化
        x = self.norm(x)

        # 映射到词表：[bsz, seq_len, dim] → [bsz, seq_len, vocab_size]
        logits = self.output(x)

        # 如果有labels，计算cross entropy loss
        loss = None
        if labels is not None:
            # view压平：[bsz, seq_len, vocab_size] → [bsz*seq_len, vocab_size]
            # labels：[bsz, seq_len] → [bsz*seq_len]
            # ignore_index=-100：跳过padding和user部分（loss mask）
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100
            )
        return logits, loss


# ============================================================
# 测试：跑通完整流程
# ============================================================
if __name__ == '__main__':
    model = Transformer(
        vocab_size=6400,
        dim=64,
        n_layers=4,
        n_heads=8,
        intermediate_dim=256
    )

    # 打印参数量
    total = sum(p.numel() for p in model.parameters())
    print(f'模型参数量：{total/1e6:.2f}M')

    # 模拟输入
    input_ids = torch.randint(0, 6400, (2, 16))  # batch=2, seq_len=16
    labels = input_ids.clone()
    labels[:, :4] = -100  # 前4个位置不计算loss

    logits, loss = model(input_ids, labels)
    print(f'输入形状：{input_ids.shape}')
    print(f'logits形状：{logits.shape}')
    print(f'loss：{loss.item():.4f}')
    print(f'期望随机loss（log6400）：{math.log(6400):.4f}')