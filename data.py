"""Tokenized text data for the minimal repro.

Tries to load a small slice of a real HF text corpus (FineWeb-Edu sample, then
wikitext) with a GPT-2 BPE tokenizer. Falls back to a synthetic structured
corpus if datasets/network are unavailable, so the run is always self-contained.
The same fixed token stream is shared across all factorial cells.
"""
import os
import numpy as np
import torch


def _gpt2_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    return tok


def build_token_stream(target_tokens=2_000_000, seed=0):
    cache = "/tmp/derf_tokens.npy"
    if os.path.exists(cache):
        arr = np.load(cache)
        print(f"[data] loaded cached token stream: {arr.shape[0]:,} tokens", flush=True)
        return arr, 50257

    texts = []
    vocab = 50257
    try:
        from datasets import load_dataset
        loaded = False
        for name, conf, split, field in [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
            ("wikitext", "wikitext-103-raw-v1", "train", "text"),
        ]:
            try:
                print(f"[data] trying {name}/{conf} ...", flush=True)
                ds = load_dataset(name, conf, split=split, streaming=True)
                for i, ex in enumerate(ds):
                    t = ex.get(field, "")
                    if t and len(t) > 50:
                        texts.append(t)
                    if sum(len(x) for x in texts) > target_tokens * 6:
                        break
                if texts:
                    loaded = True
                    print(f"[data] loaded {len(texts)} docs from {name}", flush=True)
                    break
            except Exception as e:
                print(f"[data]   failed {name}: {e}", flush=True)
        if not loaded:
            raise RuntimeError("no dataset loaded")
        tok = _gpt2_tokenizer()
        vocab = tok.vocab_size
        ids = []
        for t in texts:
            ids.extend(tok.encode(t))
            ids.append(tok.eos_token_id if tok.eos_token_id is not None else 0)
            if len(ids) >= target_tokens:
                break
        arr = np.array(ids[:target_tokens], dtype=np.int32)
    except Exception as e:
        print(f"[data] falling back to synthetic corpus: {e}", flush=True)
        vocab = 4096
        rng = np.random.default_rng(seed)
        # structured pseudo-language: repeated n-gram motifs so perplexity is learnable
        motifs = [rng.integers(0, vocab, size=rng.integers(3, 9)) for _ in range(512)]
        ids = []
        while len(ids) < target_tokens:
            m = motifs[rng.integers(0, len(motifs))]
            ids.extend(m.tolist())
        arr = np.array(ids[:target_tokens], dtype=np.int32)

    np.save(cache, arr)
    print(f"[data] built token stream: {arr.shape[0]:,} tokens, vocab={vocab}", flush=True)
    return arr, vocab


class Batcher:
    def __init__(self, tokens, seq_len, batch_size, device, seed=42):
        self.tokens = torch.from_numpy(tokens.astype(np.int64))
        self.seq_len = seq_len
        self.bs = batch_size
        self.device = device
        self.g = torch.Generator().manual_seed(seed)
        n = len(self.tokens) - seq_len - 1
        # hold out last 10% as validation
        self.val_start = int(n * 0.9)
        self.train_n = self.val_start
        self.val_n = n - self.val_start

    def _grab(self, lo, hi):
        ix = torch.randint(lo, hi, (self.bs,), generator=self.g)
        x = torch.stack([self.tokens[i:i + self.seq_len] for i in ix])
        y = torch.stack([self.tokens[i + 1:i + 1 + self.seq_len] for i in ix])
        return x.to(self.device), y.to(self.device)

    def train_batch(self):
        return self._grab(0, self.train_n)

    def val_batches(self, n_batches=8):
        out = []
        vg = torch.Generator().manual_seed(1234)
        for _ in range(n_batches):
            ix = torch.randint(self.val_start, self.val_start + self.val_n, (self.bs,), generator=vg)
            x = torch.stack([self.tokens[i:i + self.seq_len] for i in ix])
            y = torch.stack([self.tokens[i + 1:i + 1 + self.seq_len] for i in ix])
            out.append((x.to(self.device), y.to(self.device)))
        return out
