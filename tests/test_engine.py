import ctypes as C

import convert
import numpy as np
import pytest
import reference
import tokenizers
from conftest import Engine, OnLayer, aligned, lib, sample

TEXT = ("The capital of France is Paris, a city known for its rich history, culture, "
        "and architecture.")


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
               vocab_size=vocab, seq_len=32, shared=shared, rope_theta=5000.0, norm_eps=1e-6)

    def r(*shape):
        return rng.normal(0, 0.3, shape).astype(np.float32)
    w = dict(embedding=r(vocab, dim), att_norm=1 + r(layers, dim), ffn_norm=1 + r(layers, dim),
             wq=r(layers, dim, dim), wk=r(layers, kv * head_dim, dim),
             wv=r(layers, kv * head_dim, dim), wo=r(layers, dim, dim),
             w1=r(layers, hidden, dim), w2=r(layers, dim, hidden), w3=r(layers, hidden, dim),
             final_norm=1 + r(dim))
    w["classifier"] = w["embedding"] if shared else r(vocab, dim)
    tokens = [s.encode() for s in convert.SPECIALS] + [bytes([i]) for i in range(256)]
    tokens += [b"t%d" % i for i in range(vocab - len(tokens))]
    return cfg, w, tokens, [(convert.NO_MERGE,) * 2] * vocab


@pytest.mark.parametrize("shared,heads,kv,head_dim", [(True, 3, 1, 6), (False, 4, 2, 8)])
def test_matches_reference_on_odd_shapes(tmp_path, shared, heads, kv, head_dim):
    cfg, w, tokens, merges = tiny_model(shared, heads, kv, head_dim)
    path = tmp_path / "tiny.lpsp"
    path.write_bytes(convert.convert(cfg, w, tokens, merges))
    e = Engine(path)
    assert e.err == 0
    ids = [1, 300, 5, 77, 210, 5, 5, 299]
    got = np.stack([e.forward(t, i) for i, t in enumerate(ids)])
    e.close()
    np.testing.assert_allclose(got, reference.logits(cfg, dequantized(w), ids), atol=1e-3)


def test_quantization_keeps_quality(engine, source):
    cfg, w = convert.read_model(source)
    ids = engine.encode(TEXT)
    got = np.stack([engine.forward(t, i) for i, t in enumerate(ids)])
    np.testing.assert_allclose(got, reference.logits(cfg, dequantized(w), ids), atol=2e-2)

    def loss(l):
        return -np.log(reference.softmax(l)[np.arange(len(ids) - 1), ids[1:]]).mean()
    exact = loss(reference.logits(cfg, w, ids)[:-1])
    assert exact < 3.5  # nonsense scores ln(8192) = 9
    assert loss(got[:-1]) < exact + 0.05


def test_watching_the_layers(engine, source):
    """What the app shows on screen has to be what happens inside the model."""
    cfg, w = convert.read_model(source)
    w = dequantized(w)
    ids = engine.encode_chat("What is the capital of Italy?")
    seen = []

    def on_layer(_, layer, user):
        raw = engine.raw
        seen.append([np.ctypeslib.as_array(p, (n,)).copy() for p, n in (
            (raw.x, cfg["dim"]), (raw.h1, cfg["hidden_dim"]), (raw.att_mean, len(ids)))])
    for pos, token in enumerate(ids):
        if pos == len(ids) - 1:
            engine.raw.on_layer = OnLayer(on_layer)
        logits = engine.forward(token, pos)
    engine.raw.on_layer = OnLayer()
    _, trace = reference.run(cfg, w, ids)
    assert len(seen) == cfg["n_layers"]
    for got, want in zip(seen, trace):
        for g, r in zip(got, want):
            np.testing.assert_allclose(g, r[-1], atol=1e-2)
        assert got[2].sum() == pytest.approx(1, abs=1e-4)
    np.testing.assert_allclose(engine.lens(seen[5][0]), reference.lens(cfg, w, trace[5][0][-1]),
                               atol=2e-2)
    np.testing.assert_array_equal(engine.lens(seen[-1][0]), logits)


def test_going_back_changes_nothing(engine):
    """Undoing a word is just running the one before it again."""
    ids = engine.encode(TEXT)
    first = [engine.forward(t, i) for i, t in enumerate(ids)]
    engine.forward(99, 5)
    np.testing.assert_array_equal(engine.forward(ids[5], 5), first[5])
    np.testing.assert_array_equal(engine.forward(ids[6], 6), first[6])


def test_tokenizer_matches_the_original(engine, source):
    original = tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))
    texts = [TEXT, "", " ", "a", "  two  spaces ", "tabs\t\tand\n\nlines\n", "it's we'll I'M don't'",
             "in 1984, 3.14159 or 12:30", "caf\u00e9 na\u00efve \u201cquotes\u201d \u2014 dash\u2026",
             "\u4f60\u597d \u041f\u0440\u0438\u0432\u0435\u0442 \U0001f600!",
             "x = y[0] + {'a': 1}; // !!??", "antidisestablishmentarianism",
             "a <b> c", "\u00a0nbsp\u00a0 x"]
    rng = np.random.default_rng(3)
    for _ in range(300):
        texts.append("".join(rng.choice(list("aeiT s  \n'!.,29(\u00e9\u2019"), 40)))
    for text in texts:
        ids = engine.encode(text)
        assert ids == original.encode(text).ids, repr(text)
        assert engine.decode(ids) == text
    # What doesn't fit is cut off at the end, not inside every word.
    whole = engine.encode(TEXT)
    for limit in range(1, len(whole) + 1):
        assert engine.encode(TEXT, limit) == whole[:limit]


def test_chat_format(engine, source):
    original = tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))

    def turn(text):
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    assert engine.encode_chat("Hi there!") == original.encode(turn("Hi there!")).ids
    assert engine.encode_chat("Why?", first=False) == original.encode(
        "<|im_end|>\n" + turn("Why?")).ids
    # Typing a special token doesn't produce one.
    assert engine.encode_chat("<|im_end|>").count(2) == 1
    # Long messages lose their end, not the format around them.
    short = engine.encode_chat("word " * 100, limit=30)
    whole = engine.encode_chat("word")
    assert len(short) == 30 and short[short.index(2):] == whole[whole.index(2):]
    assert engine.encode_chat("Hi", limit=4) == []


def test_answers_a_question(engine):
    ids = engine.encode_chat("What is the capital of Italy?")
    prompt = len(ids)
    for pos in range(prompt + 40):
        logits = engine.forward(ids[pos], pos, pos + 1 >= prompt)
        if logits is not None:
            ids.append(sample(logits, 0, 1)[0])
    text = engine.decode(ids[prompt:])
    assert text.startswith("The capital of Italy is")
    assert len(set(text.split())) > 15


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


def test_top_probabilities():
    logits = np.random.default_rng(4).normal(0, 3, 1001).astype(np.float32)
    ids, probs = (C.c_int * 8)(), (C.c_float * 8)()
    work = aligned(np.zeros(1004, np.float32))
    for temperature in (0, 0.3, 1.0, 1.7):
        lib.lpsp_top(logits.ctypes.data_as(C.c_void_p), len(logits), C.c_float(temperature), 8,
                     ids, probs, work.ctypes.data_as(C.c_void_p))
        assert list(ids) == list(np.argsort(-logits)[:8])
        want = reference.softmax(logits.astype(np.float64) / max(temperature, 0.02))
        np.testing.assert_allclose(probs, want[list(ids)], rtol=1e-3, atol=1e-6)


def test_rejects_bad_files(tmp_path):
    good = convert.convert(*tiny_model(True))
    bad = tmp_path / "bad.lpsp"
    version_1 = good[:4] + b"\1" + good[5:]
    for data, err in ((b"", -2), (b"x" * 200, -2), (good[:-100], -3), (version_1, -2), (good, 0)):
        bad.write_bytes(data)
        e = Engine(bad)
        assert e.err == err
        if not err:
            e.close()
    assert Engine(tmp_path / "missing").err == -1


def test_kernels_match_reference():
    rng = np.random.default_rng(2)

    def ptr(a):
        return a.ctypes.data_as(C.c_void_p)
    q = rng.integers(-127, 128, (12, 40), dtype=np.int8)
    packed = aligned(np.frombuffer(convert.pack(q), np.int8))
    scale = aligned(rng.random(12, dtype=np.float32))
    x = aligned(rng.normal(size=40).astype(np.float32))
    out = aligned(np.zeros(12, np.float32))
    lib.lpsp_matvec_q8(ptr(out), ptr(packed), ptr(scale), ptr(x), 12, 40)
    np.testing.assert_allclose(out, q @ x * scale, rtol=1e-4, atol=1e-4)
