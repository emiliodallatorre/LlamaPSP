"""A plain numpy Llama, used as ground truth for the C engine."""
import numpy as np


def rmsnorm(x, w, eps):
    return w * x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def rotate(x, pos, theta):
    half = x.shape[-1] // 2
    a = pos[:, None, None] * theta ** (-np.arange(half) / half)
    re, im = x[..., ::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., ::2] = re * np.cos(a) - im * np.sin(a)
    out[..., 1::2] = re * np.sin(a) + im * np.cos(a)
    return out


def run(cfg, w, tokens):
    """Returns the logits at every position, shape (len(tokens), vocab), and a
    list with (state, neurons, attention averaged over heads) for each layer."""
    n, heads, kv = len(tokens), cfg["n_heads"], cfg["n_kv_heads"]
    head_dim = cfg["dim"] // heads
    pos, eps, theta, trace = np.arange(n), cfg["norm_eps"], cfg["rope_theta"], []
    mask = np.triu(np.full((n, n), -np.inf), 1)
    x = w["embedding"][tokens].astype(np.float64)
    for i in range(cfg["n_layers"]):
        h = rmsnorm(x, w["att_norm"][i], eps)
        q = rotate((h @ w["wq"][i].T).reshape(n, heads, head_dim), pos, theta)
        k = rotate((h @ w["wk"][i].T).reshape(n, kv, head_dim), pos, theta)
        v = (h @ w["wv"][i].T).reshape(n, kv, head_dim)
        k, v = (np.repeat(a, heads // kv, axis=1) for a in (k, v))
        att = softmax(np.einsum("qhd,khd->hqk", q, k) / np.sqrt(head_dim) + mask)
        x = x + np.einsum("hqk,khd->qhd", att, v).reshape(n, -1) @ w["wo"][i].T
        h = rmsnorm(x, w["ffn_norm"][i], eps)
        a = h @ w["w1"][i].T
        neurons = a / (1 + np.exp(-a)) * (h @ w["w3"][i].T)
        x = x + neurons @ w["w2"][i].T
        trace.append((x, neurons, att.mean(axis=0)))
    return lens(cfg, w, x), trace


def lens(cfg, w, x):
    return rmsnorm(x, w["final_norm"], cfg["norm_eps"]) @ w["classifier"].T


def logits(cfg, w, tokens):
    return run(cfg, w, tokens)[0]
