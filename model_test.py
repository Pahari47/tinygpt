import torch
from model import Block, CausalSelfAttention, MultiHeadAttention, TinyTransformer

# torch.manual_seed(0)
# B, T, C = 1, 5, 8
# x = torch.randn(B, T, C)

# attn = CausalSelfAttention(n_embd=C, head_size=C)
# out, weights = attn(x, return_weights=True)

# print(weights[0])
# print("row sums", weights[0].sum(dim=-1))
# print("out shape", tuple(out.shape))

# future = torch.triu(torch.ones(T, T), diagonal=1).bool()
# print("future weights are zero", torch.all(weights[0][future] == 0).item())
# print("rows sum to 1", torch.allclose(weights[0].sum(dim=-1), torch.ones(T)))


# mh_attn = MultiHeadAttention(n_embd=C, n_head=2)
# y = mh_attn(x)
# print("out shape", tuple(y.shape))

# block = Block(n_embd=C, n_head=2)
# print("block output shape", tuple(block(x).shape))

## Causality Test
torch.manual_seed(0)
model = TinyTransformer(vocab_size=20, n_embd=8, n_head=2, block_size=16)
model.eval()

idx = torch.randint(0, 20, (2, 6))
idx_changed = idx.clone()
idx_changed[:, 4] = (idx_changed[:, 4] + 1) % 20

with torch.no_grad():
    out1 = model(idx)
    out2 = model(idx_changed)

print("positions 0..3 unchanged", torch.allclose(out1[:, :4], out2[:, :4]))
print("position 4 changed", not torch.allclose(out1[:, 4], out2[:, 4]))
print("max diff on earliear positions", (out1[:, :4] - out2[:, :4]).abs().max().item())