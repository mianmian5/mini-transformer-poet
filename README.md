# MiniPoet 🎋

> 从零用 PyTorch 手写 Transformer，在唐诗数据集上训练古诗生成模型

## 项目简介

本项目不依赖任何高层框架（不用 Transformers、不用 trl），从零实现了一个完整的 Transformer 语言模型，并在唐诗数据集上完成训练，最终实现给定开头续写古诗的功能。

核心目标是**理解每一行代码在做什么**，而不是调包调参。

## 模型效果

训练100轮，Loss从3.84降至0.14：

| Epoch | Loss | 生成效果 |
|-------|------|---------|
| 10    | 3.84 | 词语零散，不成句 |
| 20    | 0.73 | 已能生成完整诗句 |
| 30    | 0.20 | 基本收敛 |
| 100   | 0.14 | 稳定生成唐诗风格文本 |

## 项目结构

```
MiniPoet/
├── transformer.py    # Transformer模型实现
├── train.py          # 训练脚本
├── poetry.jsonl      # 唐诗训练数据（175首）
└── README.md
```
## 从零实现的核心组件

### RMSNorm
相比 LayerNorm 去掉了均值计算，只用均方根归一化，速度更快，是目前主流 LLM（LLaMA、Qwen）的标配。

### Multi-Head Attention
实现了完整的多头注意力机制，包括：
- Q、K、V 线性投影
- 多头拆分与合并
- 因果 Mask（不能看未来的 token）
- Scaled Dot-Product Attention

### SwiGLU FFN
两路并行升维，门控机制动态决定信息通过量，比 ReLU 表达能力更强：

    output = down_proj(silu(gate_proj(x)) * up_proj(x))

### Pre-Norm + 残差连接
先归一化再计算，训练更稳定；残差连接解决深层网络梯度消失问题：

    x = x + attn(norm(x))
    x = x + ffn(norm(x))

## 快速开始

### 1. 安装依赖

    pip install torch

### 2. 训练模型

    python train.py

### 3. 修改生成提示词

在 train.py 末尾修改 prompt 即可测试不同开头的续写效果。

## 模型配置

| 参数 | 值 |
|------|----|
| 词表大小 | 1424（字符级） |
| 隐藏层维度 | 128 |
| 层数 | 4 |
| 注意力头数 | 4 |
| FFN维度 | 256 |
| 参数量 | 1.02M |
| 训练数据 | 175首唐诗 |

## 主要学习收获

从零手写 Transformer 的每个模块，对以下机制有了更深入的理解：

- **Attention 机制**：理解了 Q/K/V 的实际作用——Q 负责查询、K 负责匹配、
  V 负责提取信息，三者分工使模型能动态聚焦上下文中的相关信息
- **多头注意力**：每个头在不同的子空间独立学习注意力模式，
  通过 view + transpose 实现并行计算，而非串行堆叠
- **因果 Mask**：通过上三角负无穷矩阵实现自回归约束，
  理解了为什么语言模型训练和推理时的行为不同
- **位置编码的必要性**：Attention 本身无位置感知，
  理解了为什么需要额外注入位置信息
- **Pre-Norm vs Post-Norm**：通过代码对比理解了归一化位置
  对训练稳定性的影响，以及现代 LLM 为什么普遍采用 Pre-Norm
- **残差连接的本质**：不只是"跳跃连接"，
  而是为梯度提供了一条不经过非线性变换的直接回传路径
- **FFN 的作用**：Attention 负责信息交互，FFN 负责特征变换，
  二者分工协作，缺一不可

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [MiniMind](https://github.com/jingyaogong/minimind)
- [Let's build GPT - Andrej Karpathy](https://www.youtube.com/watch?v=kCc8FmEb1nY)