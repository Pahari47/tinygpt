import torch

from model import TinyTransformer
from tokenizer import encode, save_tokenizer, train_bpe


device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

raw = open("data/tinyshakespeare.txt", "rb").read()
merges, vocab = train_bpe(raw[:100000], num_merges=250)
save_tokenizer("tokenizer.json", merges)
tokens = torch.tensor(encode(raw, merges), dtype=torch.long)

n = int(0.9 * len(tokens))
train_data = tokens[:n]
val_data = tokens[n:]

vocab_size = 506
block_size = 128
batch_size = 32
n_embd, n_head, n_layer = 128, 4, 4
max_steps = 4000
eval_every = 500
eval_batches = 40
lr = 3e-4

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i+ 1 + block_size] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = []
        for _ in range(eval_batches):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

model = TinyTransformer(
    vocab_size, n_embd, n_head, n_layer, block_size
).to(device)
print("device", device)

optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

for step in range(max_steps + 1):
    if step % eval_every == 0:
        losses = estimate_loss(model)
        print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    if step == max_steps:
        break

    x, y = get_batch("train")
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save(
    {
        "model": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "block_size": block_size,
        },
    },
    "ckpt.pt",
)
