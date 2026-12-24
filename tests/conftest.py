import ctypes as C
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


class Sampler(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_p", C.c_float), ("rng", C.c_uint32)]


class Config(C.Structure):
    _fields_ = [(n, C.c_int) for n in (
        "dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads",
        "vocab_size", "seq_len", "max_token_len")] + [
        ("rope_theta", C.c_float), ("norm_eps", C.c_float)]


class Tokenizer(C.Structure):
    _fields_ = [("offsets", C.c_void_p), ("sorted", C.c_void_p), ("merges", C.c_void_p),
                ("bytes", C.c_void_p), ("vocab_size", C.c_int), ("max_token_len", C.c_int)]


class Matrix(C.Structure):
    _fields_ = [("scale", C.c_void_p), ("data", C.c_void_p), ("rows", C.c_int),
                ("cols", C.c_int)]


Floats = C.POINTER(C.c_float)
OnLayer = C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_void_p)


class RawModel(C.Structure):
    _fields_ = [("cfg", Config), ("tok", Tokenizer), ("embedding", Matrix),
                ("classifier", Matrix), ("final_norm", Floats), ("layers", C.c_void_p),
                ("blob", C.c_void_p), ("state", C.c_void_p)] + [(n, Floats) for n in (
                    "x", "xb", "xb2", "h1", "h2", "q", "att", "logits", "rope",
                    "k_cache", "v_cache")] + [
                ("on_layer", OnLayer), ("user", C.c_void_p), ("att_mean", Floats)]


lib = C.CDLL(str(ROOT / "build/host/liblpsp.so"))
lib.lpsp_forward.restype = lib.lpsp_lens.restype = Floats


def aligned(a):
    """A copy of an array on a 16-byte boundary, as the kernels want."""
    buf = np.empty(a.nbytes + 16, np.uint8)
    start = -buf.ctypes.data % 16
    out = buf[start:start + a.nbytes].view(a.dtype).reshape(a.shape)
    out[...] = a
    return out


class Engine:
    def __init__(self, path, max_seq=0):
        self.raw = RawModel()
        self.err = lib.lpsp_load(C.byref(self.raw), str(path).encode(), max_seq, None, None)
        self.cfg = self.raw.cfg

    def forward(self, token, pos, want_logits=1):
        p = lib.lpsp_forward(C.byref(self.raw), token, pos, want_logits)
        return np.ctypeslib.as_array(p, (self.cfg.vocab_size,)).copy() if p else None

    def lens(self, x):
        p = lib.lpsp_lens(C.byref(self.raw), aligned(x).ctypes.data_as(C.c_void_p))
        return np.ctypeslib.as_array(p, (self.cfg.vocab_size,)).copy()

    def encode(self, text, limit=256):
        ids = (C.c_int * limit)()
        n = lib.lpsp_encode(C.byref(self.raw.tok), text.encode(), ids, limit)
        return list(ids[:n])

    def encode_chat(self, text, first=True, limit=256):
        ids = (C.c_int * limit)()
        n = lib.lpsp_encode_chat(C.byref(self.raw.tok), text.encode(), first, ids, limit)
        return list(ids[:n])

    def decode(self, ids):
        buf, out = C.create_string_buffer(self.cfg.max_token_len + 1), b""
        for token in ids:
            n = lib.lpsp_decode(C.byref(self.raw.tok), token, buf)
            out += buf.raw[:n]
        return out.decode()

    def close(self):
        lib.lpsp_free(C.byref(self.raw))


def sample(logits, temperature, top_p, seed=1):
    s = Sampler(temperature, top_p, seed)
    a = np.array(logits, dtype=np.float32)
    return lib.lpsp_sample(C.byref(s), a.ctypes.data_as(C.c_void_p), len(a)), s.rng


@pytest.fixture(scope="session")
def source():
    """The original model, as downloaded."""
    return ROOT / "models/Veyra2-Mango-30M-Instruct"


@pytest.fixture(scope="session")
def model_path():
    return ROOT / "models/mango30M.lpsp"


@pytest.fixture(scope="session")
def engine(model_path):
    e = Engine(model_path, 512)
    assert e.err == 0
    yield e
    e.close()
