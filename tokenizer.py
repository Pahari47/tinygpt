from collections import Counter
import json

def count_pairs(ids):
    counts = Counter()
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts

def merge_pair(ids, pair, new_id):
    out = []
    i = 0
    a, b = pair
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

def best_pair(counts):
    return max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]

def train_bpe(train_bytes, num_merges=250):
    ids = list(train_bytes)
    merges = []
    vocab = {i: bytes([i]) for i in range(256)}
    for m in range(num_merges):
        pair = best_pair(count_pairs(ids))
        new_id = 256 + m
        ids = merge_pair(ids, pair, new_id)
        merges.append((pair, new_id))
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab

def encode(text, merges):
    ids = list(text.encode('utf-8') if isinstance(text, str) else text)
    for pair, new_id in merges:
        ids = merge_pair(ids, pair, new_id)
    return ids

def decode(ids, vocab):
    data = b"".join(vocab[i] for i in ids)
    return data.decode('utf-8', errors='replace')

def save_tokenizer(path, merges):
    payload = [{'pair': list(pair), "new_id": new_id} for pair, new_id in merges]
    with open(path, "w") as f:
        json.dump(payload, f)

def load_tokenizer(path):
    with open(path) as f:
        payload = json.load(f)
    merges = [(tuple(item["pair"]), item["new_id"]) for item in payload]
    vocab = {i: bytes([i]) for i in range(256)}
    for pair, new_id in merges:
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab
