import ctypes as C

import convert
import numpy as np
import pytest
import reference
from conftest import Engine, lib, sample

TEXT = "Once upon a time, there was a little girl named Lily. She loved to play outside."


def dequantized(w):
    """The weights as the engine sees them, after int8 rounding."""
    def one(m):
        q, s = convert.quantize(m)
        return (q * s[:, None])[:m.shape[0], :m.shape[1]]
    out = {}
    for name, a in w.items():
        if "norm" in name:
            out[name] = a
        elif a.ndim == 3:
            out[name] = np.stack([one(m) for m in a])
        else:
            out[name] = one(a)
    return out


def tiny_model(shared, heads=3, kv=1, head_dim=6):
    """A random model whose sizes need padding everywhere."""
    rng = np.random.default_rng(0)
    dim, hidden, layers, vocab = heads * head_dim, 22, 2, 301
    cfg = dict(dim=dim, hidden_dim=hidden, n_layers=layers, n_heads=heads, n_kv_heads=kv,
               vocab_size=vocab, seq_len=32, shared=shared)

    def r(*shape):
        return rng.normal(0, 0.3, shape).astype(np.float32)
    w = dict(embedding=r(vocab, dim), att_norm=1 + r(layers, dim), ffn_norm=1 + r(layers, dim),
             wq=r(layers, dim, dim), wk=r(layers, kv * head_dim, dim),
             wv=r(layers, kv * head_dim, dim), wo=r(layers, dim, dim),
             w1=r(layers, hidden, dim), w2=r(layers, dim, hidden), w3=r(layers, hidden, dim),
             final_norm=1 + r(dim))
    w["classifier"] = w["embedding"] if shared else r(vocab, dim)
    tokens = [b"<unk>", b"<s>", b"</s>"] + [b"<0x%02X>" % i for i in range(256)]
    tokens += [b"t%d" % i for i in range(vocab - len(tokens))]
    return cfg, w, tokens, [0.0] * vocab


@pytest.mark.parametrize("shared,heads,kv,head_dim", [(True, 3, 1, 6), (False, 4, 2, 8)])
def test_matches_reference_on_odd_shapes(tmp_path, shared, heads, kv, head_dim):
    cfg, w, tokens, scores = tiny_model(shared, heads, kv, head_dim)
    path = tmp_path / "tiny.lpsp"
    path.write_bytes(convert.convert(cfg, w, tokens, scores))
    e = Engine(path)
    assert e.err == 0
    ids = [1, 300, 5, 77, 210, 5, 5, 299]
    got = np.stack([e.forward(t, i) for i, t in enumerate(ids)])
    e.close()
    np.testing.assert_allclose(got, reference.logits(cfg, dequantized(w), ids), atol=1e-3)


def test_quantization_keeps_quality(engine, model_dir):
    cfg, w = convert.read_checkpoint((model_dir / "stories260K.bin").read_bytes())
    ids = engine.encode(TEXT)
    got = np.stack([engine.forward(t, i) for i, t in enumerate(ids)])
    np.testing.assert_allclose(got, reference.logits(cfg, dequantized(w), ids), atol=1e-2)

    def loss(l):
        return -np.log(reference.softmax(l)[np.arange(len(ids) - 1), ids[1:]]).mean()
    assert loss(got[:-1]) < loss(reference.logits(cfg, w, ids)[:-1]) + 0.05


def test_tokenizer(engine):
    assert engine.encode("") == [1]
    for text in (TEXT, "caf\u00e9 \u4f60\u597d", "two\nlines"):
        ids = engine.encode(text)
        assert ids[0] == 1 and engine.decode(ids) == text
    assert len(engine.encode(TEXT)) < len(TEXT) / 2
    assert len(engine.encode(TEXT, limit=5)) <= 5


def test_generates_a_story(engine):
    ids = engine.encode("Once upon a time")
    prompt = len(ids)
    for pos in range(100):
        logits = engine.forward(ids[pos], pos, pos + 1 >= prompt)
        if logits is not None:
            ids.append(sample(logits, 0, 1)[0])
    text = engine.decode(ids)
    assert text.startswith("Once upon a time, there was a")
    assert len(set(text.split())) > 20


def test_sampler():
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 1, 1000)
    logits[[10, 20, 30]] = np.log([0.5, 0.3, 0.2]) + 25
    assert sample(logits, 0, 1)[0] == 10

    def frequencies(top_p):
        seed, seen = 12345, []
        for _ in range(4000):
            token, seed = sample(logits, 1.0, top_p, seed)
            seen.append(token)
        return [seen.count(i) / len(seen) for i in (10, 20, 30)]
    assert frequencies(1.0) == pytest.approx([0.5, 0.3, 0.2], abs=0.03)
    assert frequencies(0.7) == pytest.approx([0.625, 0.375, 0], abs=0.03)


def test_rejects_bad_files(tmp_path, model_dir):
    good = (model_dir / "stories260K.lpsp").read_bytes()
    bad = tmp_path / "bad.lpsp"
    for data, err in ((b"", -2), (b"x" * 200, -2), (good[:-100], -3), (good, 0)):
        bad.write_bytes(data)
        e = Engine(bad)
        assert e.err == err
        if not err:
            e.close()
    assert Engine(tmp_path / "missing").err == -1


def test_kernels_match_reference():
    rng = np.random.default_rng(2)

    def aligned(a):
        buf = np.empty(a.nbytes + 16, np.uint8)
        start = -buf.ctypes.data % 16
        out = buf[start:start + a.nbytes].view(a.dtype).reshape(a.shape)
        out[...] = a
        return out

    def ptr(a):
        return a.ctypes.data_as(C.c_void_p)
    q = rng.integers(-127, 128, (12, 40), dtype=np.int8)
    packed = aligned(np.frombuffer(convert.pack(q), np.int8))
    scale = aligned(rng.random(12, dtype=np.float32))
    x = aligned(rng.normal(size=40).astype(np.float32))
    out = aligned(np.zeros(12, np.float32))
    lib.lpsp_matvec_q8(ptr(out), ptr(packed), ptr(scale), ptr(x), 12, 40)
    np.testing.assert_allclose(out, q @ x * scale, rtol=1e-4, atol=1e-4)
