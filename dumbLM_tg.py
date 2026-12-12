import os
import json
import numpy as np

# ---------- paths (relative to this file, so it works from any folder) ----------
BASE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_FILE = os.path.join(BASE, "dumbLM.npz")
VOCAB_FILE = os.path.join(BASE, "vocab.json")

# ---------- hyperparameters (must match training) ----------
n_embd = 64
n_head = 4
n_layer = 4
block_size = 64

# ---------- load vocab + lookup tables ----------
with open(VOCAB_FILE, "r") as f:
    vocab = json.load(f)

char_int = {ch: i for i, ch in enumerate(vocab)}
int_char = {i: ch for i, ch in enumerate(vocab)}

def encode(text):
    return [char_int.get(c, 0) for c in text]

def decode(nums):
    return ''.join([int_char.get(c, '?') for c in nums])

# ---------- load weights ----------
# .npz is a bundle of named arrays; we read them all into a plain dict
W = {k: v for k, v in np.load(WEIGHTS_FILE).items()}


# ---------- building blocks (NumPy versions of the torch layers) ----------
def layernorm(x, w, b, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b

def softmax(x):
    x = x - x.max(-1, keepdims=True)    # subtract max so exp() doesn't overflow
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)

def linear(x, w, b=None):
    out = x @ w.T                        # torch stores Linear weights as (out, in)
    return out if b is None else out + b


# ---------- the model's forward pass ----------
def forward(idx):
    """idx: 1D array of token numbers (length T). Returns logits (T, vocab_size)."""
    T = len(idx)

    # token embedding + position embedding (both are plain table lookups)
    x = W["embedding.weight"][idx] + W["pos_embedding.weight"][:T]

    # "no peeking at the future" mask
    mask = np.tril(np.ones((T, T), dtype=bool))

    for l in range(n_layer):
        p = f"blocks.{l}."

        # --- attention part ---
        h = layernorm(x, W[p + "ln1.weight"], W[p + "ln1.bias"])

        head_outs = []
        for i in range(n_head):
            hp = f"{p}attn.heads.{i}."
            k = linear(h, W[hp + "key.weight"])
            q = linear(h, W[hp + "query.weight"])
            v = linear(h, W[hp + "value.weight"])

            # scaled by n_embd (64), exactly like the trained model did
            wei = (q @ k.T) * (h.shape[-1] ** -0.5)
            wei = np.where(mask, wei, -np.inf)
            wei = softmax(wei)
            head_outs.append(wei @ v)

        a = np.concatenate(head_outs, axis=-1)
        a = linear(a, W[p + "attn.proj.weight"], W[p + "attn.proj.bias"])
        x = x + a                                        # residual connection

        # --- feed-forward part ---
        h = layernorm(x, W[p + "ln2.weight"], W[p + "ln2.bias"])
        h = linear(h, W[p + "ff.net.0.weight"], W[p + "ff.net.0.bias"])
        h = np.maximum(0, h)                             # ReLU
        h = linear(h, W[p + "ff.net.2.weight"], W[p + "ff.net.2.bias"])
        x = x + h                                        # residual connection

    x = layernorm(x, W["ln_f.weight"], W["ln_f.bias"])
    return linear(x, W["lm_head.weight"], W["lm_head.bias"])


# ---------- generation ----------
def generate(idx, max_new_tokens):
    """idx: python list of token numbers. Returns the list with new tokens appended."""
    idx = list(idx)
    for _ in range(max_new_tokens):
        cond = np.array(idx[-block_size:])               # crop to block_size
        logits = forward(cond)[-1]                       # only the last position
        probs = softmax(logits.astype(np.float64))
        probs /= probs.sum()                             # make sure it sums to exactly 1
        next_idx = np.random.choice(len(probs), p=probs) # random sample, like multinomial
        idx.append(int(next_idx))
    return idx


print("------------------------------------")
print(f"{os.path.basename(WEIGHTS_FILE)} loaded successfully. Talk to it.")
print("------------------------------------\n")


# ---------- for the bot ----------
def reply(prompt, max_new_token=100):
    if not prompt:
        return ""
    out = generate(encode(prompt), max_new_token)
    return decode(out)[len(prompt):]