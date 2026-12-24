#!/usr/bin/env python3
"""Converts a Hugging Face Llama model to a single .lpsp file.

All values are little-endian and every array starts on a 64-byte boundary:

  header     magic, version, dim, hidden_dim, n_layers, n_heads, n_kv_heads,
             vocab_size, seq_len, max_token_len, shared_classifier, token_bytes,
             file_size as u32; rope_theta, norm_eps as f32; one reserved u32
  tokenizer  offsets u32[vocab+1], sorted ids u32[vocab], merges u32[vocab][2],
             token bytes
  weights    embedding, then for each layer: attention norm, wq, wk, wv, wo,
             ffn norm, w1, w2, w3; then the final norm, and the classifier if it
             isn't shared with the embedding

Matrices are int8 with one f32 scale per row (scales first), stored in the 4x4
blocks described in src/engine/kernels.h.
"""
import argparse
import json
import pathlib
import struct
import sys

import numpy as np

MAGIC = 0x5053504C
VERSION = 2
ALIGN = 64
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]  # ids 0-3
NO_MERGE = 0xFFFFFFFF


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


def read_safetensors(raw):
    """Returns {name: float32 array}."""
    n = struct.unpack("<Q", raw[:8])[0]
    out = {}
    for name, t in json.loads(raw[8:8 + n]).items():
        if name == "__metadata__":
            continue
        start, end = (8 + n + o for o in t["data_offsets"])
        if t["dtype"] == "BF16":
            a = (np.frombuffer(raw[start:end], "<u2").astype("<u4") << 16).view("<f4")
        elif t["dtype"] in ("F16", "F32"):
            a = np.frombuffer(raw[start:end], "<f" + str(int(t["dtype"][1:]) // 8))
        else:
            sys.exit(f"{name}: unsupported type {t['dtype']}")
        out[name] = a.astype(np.float32).reshape(t["shape"])
    return out


def interleave(w, heads):
    """Hugging Face rotates component i of a head together with i + half; the
    engine rotates neighbours. Reorders the rows of wq or wk to match."""
    rows, cols = w.shape
    return w.reshape(heads, 2, rows // heads // 2, cols).swapaxes(1, 2).reshape(rows, cols)


def read_model(folder):
    """Returns (config, weights) of a Hugging Face model."""
    c = json.loads((folder / "config.json").read_text())
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    heads = c["num_attention_heads"]
    kv = c.get("num_key_value_heads") or heads
    if (c["model_type"] != "llama" or c.get("attention_bias") or c.get("mlp_bias") or
            rope.get("rope_type", "default") != "default" or
            c.get("head_dim", c["hidden_size"] // heads) * heads != c["hidden_size"]):
        sys.exit("only plain Llama models are supported")
    cfg = dict(dim=c["hidden_size"], hidden_dim=c["intermediate_size"],
               n_layers=c["num_hidden_layers"], n_heads=heads, n_kv_heads=kv,
               vocab_size=c["vocab_size"], seq_len=c["max_position_embeddings"],
               shared=bool(c.get("tie_word_embeddings")),
               rope_theta=c.get("rope_theta") or rope["rope_theta"],
               norm_eps=c["rms_norm_eps"])
    t = read_safetensors((folder / "model.safetensors").read_bytes())
    layers = range(cfg["n_layers"])

    def stack(name, fix=lambda a: a):
        return np.stack([fix(t[f"model.layers.{i}.{name}.weight"]) for i in layers])
    w = {
        "embedding": t["model.embed_tokens.weight"],
        "att_norm": stack("input_layernorm"),
        "wq": stack("self_attn.q_proj", lambda a: interleave(a, heads)),
        "wk": stack("self_attn.k_proj", lambda a: interleave(a, kv)),
        "wv": stack("self_attn.v_proj"),
        "wo": stack("self_attn.o_proj"),
        "ffn_norm": stack("post_attention_layernorm"),
        "w1": stack("mlp.gate_proj"),
        "w2": stack("mlp.down_proj"),
        "w3": stack("mlp.up_proj"),
        "final_norm": t["model.norm.weight"],
    }
    w["classifier"] = w["embedding"] if cfg["shared"] else t["lm_head.weight"]
    return cfg, w


def byte_alphabet():
    """GPT-2 spells every byte as a printable character. Maps those to bytes."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {**{chr(b): b for b in plain}, **{chr(256 + i): b for i, b in enumerate(rest)}}


def read_tokenizer(folder):
    """Returns (list of token bytes, list of (left, right) merges)."""
    t = json.loads((folder / "tokenizer.json").read_text())["model"]
    alphabet = byte_alphabet()
    names = sorted(t["vocab"], key=t["vocab"].get)
    if names[:4] != SPECIALS or [t["vocab"][n] for n in names] != list(range(len(names))):
        sys.exit("unexpected special tokens")
    tokens = [n.encode() if n in SPECIALS else bytes(alphabet[c] for c in n) for n in names]
    if len(set(tokens)) != len(tokens) or not {bytes([b]) for b in range(256)} <= set(tokens):
        sys.exit("unexpected vocabulary")
    merges, last = [(NO_MERGE, NO_MERGE)] * len(tokens), -1
    for pair in t["merges"]:
        a, b = pair.split(" ") if isinstance(pair, str) else pair
        new = t["vocab"][a + b]
        if new <= last:
            sys.exit("the merges are not in the order of the vocabulary")
        merges[new], last = (t["vocab"][a], t["vocab"][b]), new
    return tokens, merges


def convert(cfg, w, tokens, merges):
    out = Writer()
    text = b"".join(tokens)
    out.ints(np.cumsum([0] + [len(t) for t in tokens]))
    out.ints(sorted(range(len(tokens)), key=lambda i: tokens[i]))
    out.ints(merges)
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
        "<13I2fI", MAGIC, VERSION, cfg["dim"], cfg["hidden_dim"], cfg["n_layers"],
        cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["seq_len"],
        max(len(t) for t in tokens), int(cfg["shared"]), len(text), len(out.data),
        cfg["rope_theta"], cfg["norm_eps"], 0)
    return bytes(out.data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=pathlib.Path,
                    help="folder with config.json, tokenizer.json and model.safetensors")
    ap.add_argument("output", type=pathlib.Path)
    args = ap.parse_args()
    data = convert(*read_model(args.model), *read_tokenizer(args.model))
    args.output.write_bytes(data)
    print(f"{args.output}: {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
