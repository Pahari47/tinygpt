import torch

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

