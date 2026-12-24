#!/usr/bin/env python3
"""Converts a llama2.c checkpoint and tokenizer to a single .lpsp file.

All values are little-endian and every array starts on a 64-byte boundary:

  header     16 x u32: magic, version, dim, hidden_dim, n_layers, n_heads,
             n_kv_heads, vocab_size, seq_len, max_token_len, shared_classifier,
             token_bytes, file_size, 3 x reserved
  tokenizer  scores f32[vocab], offsets u32[vocab+1], sorted ids u32[vocab],
             token bytes
  weights    embedding, then for each layer: attention norm, wq, wk, wv, wo,
             ffn norm, w1, w2, w3; then the final norm, and the classifier if it
             isn't shared with the embedding

Matrices are int8 with one f32 scale per row (scales first), stored in the 4x4
blocks described in src/engine/kernels.h.
"""
import argparse
import struct
import sys

import numpy as np

MAGIC = 0x5053504C
VERSION = 1
ALIGN = 64


def quantize(w):
    """Returns (int8 matrix, per-row scales), both padded to multiples of 4."""
    rows, cols = w.shape
    w = np.pad(w, ((0, -rows % 4), (0, -cols % 4)))
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.rint(w / scale[:, None]).astype(np.int8)
    return q, scale.astype(np.float32)


def pack(q):
    """Reorders an int8 matrix into 4x4 blocks, each stored column by column."""
    rows, cols = q.shape
    blocks = q.reshape(rows // 4, 4, cols)
    return blocks.transpose(0, 2, 1).tobytes()


class Writer:
    def __init__(self):
        self.data = bytearray(64)

    def add(self, raw):
        self.data += bytes(-len(self.data) % ALIGN)
        self.data += raw

    def floats(self, a):
        self.add(np.asarray(a, dtype="<f4").tobytes())

    def ints(self, a):
        self.add(np.asarray(a, dtype="<u4").tobytes())

    def matrix(self, w):
        q, scale = quantize(w)
        self.floats(scale)
        self.add(pack(q))


def read_checkpoint(raw):
    """Returns (config dict, weights dict) for a legacy llama2.c .bin file."""
    keys = ["dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len"]
    cfg = dict(zip(keys, struct.unpack("<7i", raw[:28])))
    cfg["shared"] = cfg["vocab_size"] > 0
    cfg["vocab_size"] = abs(cfg["vocab_size"])
    dim, hidden, layers = cfg["dim"], cfg["hidden_dim"], cfg["n_layers"]
    head_dim = dim // cfg["n_heads"]
    kv_dim = head_dim * cfg["n_kv_heads"]
    data = np.frombuffer(raw, dtype="<f4", offset=28)
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        if pos + n > len(data):
            sys.exit("the checkpoint is truncated")
        out = data[pos:pos + n].reshape(shape)
        pos += n
        return out

    w = {"embedding": take(cfg["vocab_size"], dim)}
    w["att_norm"] = take(layers, dim)
    w["wq"] = take(layers, dim, dim)
    w["wk"] = take(layers, kv_dim, dim)
    w["wv"] = take(layers, kv_dim, dim)
    w["wo"] = take(layers, dim, dim)
    w["ffn_norm"] = take(layers, dim)
    w["w1"] = take(layers, hidden, dim)
    w["w2"] = take(layers, dim, hidden)
    w["w3"] = take(layers, hidden, dim)
    w["final_norm"] = take(dim)
    take(cfg["seq_len"], head_dim)  # precomputed RoPE tables, unused
    w["classifier"] = w["embedding"] if cfg["shared"] else take(cfg["vocab_size"], dim)
    return cfg, w


def read_tokenizer(raw, vocab_size):
    """Returns (list of token bytes, scores) from a llama2.c tokenizer.bin."""
    pos, tokens, scores = 4, [], []
    for _ in range(vocab_size):
        score, n = struct.unpack_from("<fi", raw, pos)
        pos += 8
        tokens.append(raw[pos:pos + n])
        scores.append(score)
        pos += n
    return tokens, scores


def convert(cfg, w, tokens, scores):
    out = Writer()
    text = b"".join(tokens)
    out.floats(scores)
    out.ints(np.cumsum([0] + [len(t) for t in tokens]))
    out.ints(sorted(range(len(tokens)), key=lambda i: tokens[i]))
    out.add(text)
    out.matrix(w["embedding"])
    for i in range(cfg["n_layers"]):
        out.floats(w["att_norm"][i])
        for name in ("wq", "wk", "wv", "wo"):
            out.matrix(w[name][i])
        out.floats(w["ffn_norm"][i])
        for name in ("w1", "w2", "w3"):
            out.matrix(w[name][i])
    out.floats(w["final_norm"])
    if not cfg["shared"]:
        out.matrix(w["classifier"])
    out.data[:64] = struct.pack(
        "<16I", MAGIC, VERSION, cfg["dim"], cfg["hidden_dim"], cfg["n_layers"],
        cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["seq_len"],
        max(len(t) for t in tokens), int(cfg["shared"]), len(text), len(out.data), 0, 0, 0)
    return bytes(out.data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("tokenizer")
    ap.add_argument("output")
    args = ap.parse_args()
    with open(args.checkpoint, "rb") as f:
        cfg, w = read_checkpoint(f.read())
    with open(args.tokenizer, "rb") as f:
        tokens, scores = read_tokenizer(f.read(), cfg["vocab_size"])
    data = convert(cfg, w, tokens, scores)
    with open(args.output, "wb") as f:
        f.write(data)
    print(f"{args.output}: {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
