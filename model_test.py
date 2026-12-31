import torch
from model import Block, CausalSelfAttention, MultiHeadAttention

torch.manual_seed(0)
B, T, C = 1, 5, 8
x = torch.randn(B, T, C)

attn = CausalSelfAttention(n_embd=C, head_size=C)
out, weights = attn(x, return_weights=True)

print(weights[0])
print("row sums", weights[0].sum(dim=-1))
print("out shape", tuple(out.shape))

future = torch.triu(torch.ones(T, T), diagonal=1).bool()
print("future weights are zero", torch.all(weights[0][future] == 0).item())
print("rows sum to 1", torch.allclose(weights[0].sum(dim=-1), torch.ones(T)))


mh_attn = MultiHeadAttention(n_embd=C, n_head=2)
y = mh_attn(x)
print("out shape", tuple(y.shape))

block = Block(n_embd=C, n_head=2)
print("block output shape", tuple(block(x).shape))