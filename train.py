import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformer import Transformer  # 直接引用transformer.py里的模型


# ============================================================
# Tokenizer：字符级别，每个汉字是一个token
# ============================================================
class CharTokenizer:
    def __init__(self, texts):
        chars = set()
        for text in texts:
            chars.update(text)
        self.char2id = {'<pad>': 0, '<bos>': 1, '<eos>': 2}
        for char in sorted(chars):
            self.char2id[char] = len(self.char2id)
        self.id2char = {v: k for k, v in self.char2id.items()}
        self.vocab_size = len(self.char2id)

    def encode(self, text):
        return [self.char2id.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join([self.id2char.get(i, '') for i in ids])


# ============================================================
# Dataset
# ============================================================
class PoetryDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_len=128):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples = []

        with open(jsonl_path, encoding='utf-8') as f:
            for line in f:
                text = json.loads(line)['text']
                ids = [tokenizer.char2id['<bos>']] + tokenizer.encode(text) + [tokenizer.char2id['<eos>']]
                ids = ids[:max_len]
                ids += [tokenizer.char2id['<pad>']] * (max_len - len(ids))
                self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = self.samples[idx]
        input_ids = torch.tensor(ids[:-1], dtype=torch.long)
        labels    = torch.tensor(ids[1:],  dtype=torch.long)
        labels[labels == 0] = -100
        return input_ids, labels


# ============================================================
# 生成函数
# ============================================================
def generate(model, tokenizer, prompt, max_new_tokens=50, device='cpu'):
    model.eval()
    ids = [tokenizer.char2id['<bos>']] + tokenizer.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(input_ids)
            next_token = logits[0, -1, :].argmax().item()
            if next_token == tokenizer.char2id['<eos>']:
                break
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[next_token]], device=device)
            ], dim=1)

    result = tokenizer.decode(input_ids[0].tolist())
    return result.replace('<bos>', '').replace('<eos>', '')


# ============================================================
# 主训练流程
# ============================================================
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'使用设备：{device}')

    # 读取数据，建立tokenizer
    texts = []
    with open('poetry.jsonl', encoding='utf-8') as f:
        for line in f:
            texts.append(json.loads(line)['text'])

    tokenizer = CharTokenizer(texts)
    print(f'词表大小：{tokenizer.vocab_size}')

    # 数据集和dataloader
    dataset = PoetryDataset('poetry.jsonl', tokenizer, max_len=128)
    loader  = DataLoader(dataset, batch_size=16, shuffle=True)
    print(f'数据量：{len(dataset)}首诗')

    # 模型
    model = Transformer(
        vocab_size=tokenizer.vocab_size,
        dim=128,
        n_layers=4,
        n_heads=4,
        intermediate_dim=256
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    print(f'模型参数量：{total/1e6:.2f}M')

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 训练
    epochs = 100
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels    = labels.to(device)
            logits, loss = model(input_ids, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if (epoch + 1) % 5 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}')
            result = generate(model, tokenizer, prompt='春', device=device)
            print(f'生成：{result}')
            print()
    # 训练结束后测试多个开头
    print('\n===== 生成测试 =====')
    prompts = ['春', '月', '山', '江', '故人', '床前', '白日']
    for p in prompts:
        result = generate(model, tokenizer, prompt=p, device=device)
        print(f'输入【{p}】→ {result}')