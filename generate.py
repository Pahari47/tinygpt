import argparse
import torch
import torch.nn.functional as F
from model import TinyTransformer
from tokenizer import decode, encode, load_tokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--prompt", default="First Citizen:\n")
parser.add_argument("--tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top-k", type=int, default=0)
parser.add_argument("--top-p", type=float, default=0.0)
parser.add_argument("--greedy", action="store_true")
args = parser.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
merges, vocab = load_tokenizer("tokenizer.json")
ckpt = torch.load("ckpt.pt", map_location=device)
cfg = ckpt["config"]

model = TinyTransformer(**cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

@torch.no_grad()
def generate(idx, max_new_tokens, temperature, top_k, top_p, greedy):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        if greedy or temperature == 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
            if top_p > 0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)
                drop = cumulative > top_p
                drop[:, 1:] = drop[:, :-1].clone()
                drop[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(
                    1, sorted_idx, sorted_logits
                )
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1)
        
        idx = torch.cat([idx, next_id], dim=1)
    return idx

prompt_ids = encode(args.prompt, merges)
idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
out = generate(idx, args.tokens, args.temperature, args.top_k, args.top_p, args.greedy)
print(decode(out[0].tolist(), vocab))