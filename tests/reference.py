"""A plain numpy Llama, used as ground truth for the C engine."""
import numpy as np


def rmsnorm(x, w):
    return w * x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def rotate(x, pos):
    half = x.shape[-1] // 2
    a = pos[:, None, None] * 10000.0 ** (-np.arange(half) / half)
    re, im = x[..., ::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., ::2] = re * np.cos(a) - im * np.sin(a)
    out[..., 1::2] = re * np.sin(a) + im * np.cos(a)
    return out


def logits(cfg, w, tokens):
    """Returns the logits at every position, shape (len(tokens), vocab)."""
    n, heads, kv = len(tokens), cfg["n_heads"], cfg["n_kv_heads"]
    head_dim = cfg["dim"] // heads
    pos = np.arange(n)
    mask = np.triu(np.full((n, n), -np.inf), 1)
    x = w["embedding"][tokens].astype(np.float64)
    for i in range(cfg["n_layers"]):
        h = rmsnorm(x, w["att_norm"][i])
        q = rotate((h @ w["wq"][i].T).reshape(n, heads, head_dim), pos)
        k = rotate((h @ w["wk"][i].T).reshape(n, kv, head_dim), pos)
        v = (h @ w["wv"][i].T).reshape(n, kv, head_dim)
        k, v = (np.repeat(a, heads // kv, axis=1) for a in (k, v))
        att = softmax(np.einsum("qhd,khd->hqk", q, k) / np.sqrt(head_dim) + mask)
        x = x + np.einsum("hqk,khd->qhd", att, v).reshape(n, -1) @ w["wo"][i].T
        h = rmsnorm(x, w["ffn_norm"][i])
        a = h @ w["w1"][i].T
        x = x + (a / (1 + np.exp(-a)) * (h @ w["w3"][i].T)) @ w["w2"][i].T
    return rmsnorm(x, w["final_norm"]) @ w["classifier"].T
