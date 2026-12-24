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
        "vocab_size", "seq_len", "max_token_len")]


class Tokenizer(C.Structure):
    _fields_ = [("scores", C.c_void_p), ("offsets", C.c_void_p), ("sorted", C.c_void_p),
                ("bytes", C.c_void_p), ("vocab_size", C.c_int), ("max_token_len", C.c_int)]


class RawModel(C.Structure):
    # The rest of lpsp_model is private to the engine; just reserve room for it.
    _fields_ = [("cfg", Config), ("tok", Tokenizer), ("rest", C.c_byte * 1024)]


lib = C.CDLL(str(ROOT / "build/host/liblpsp.so"))
lib.lpsp_forward.restype = C.POINTER(C.c_float)


class Engine:
    def __init__(self, path, max_seq=0):
        self.raw = RawModel()
        self.err = lib.lpsp_load(C.byref(self.raw), str(path).encode(), max_seq, None, None)
        self.cfg = self.raw.cfg

    def forward(self, token, pos, want_logits=1):
        p = lib.lpsp_forward(C.byref(self.raw), token, pos, want_logits)
        return np.ctypeslib.as_array(p, (self.cfg.vocab_size,)).copy() if p else None

    def encode(self, text, limit=256):
        ids = (C.c_int * limit)()
        n = lib.lpsp_encode(C.byref(self.raw.tok), text.encode(), ids, limit)
        return list(ids[:n])

    def decode(self, ids):
        buf, out = C.create_string_buffer(self.cfg.max_token_len + 1), b""
        for prev, token in zip(ids, ids[1:]):
            n = lib.lpsp_decode(C.byref(self.raw.tok), prev, token, buf)
            out += buf.raw[:n]
        return out.decode()

    def close(self):
        lib.lpsp_free(C.byref(self.raw))


def sample(logits, temperature, top_p, seed=1):
    s = Sampler(temperature, top_p, seed)
    a = np.array(logits, dtype=np.float32)
    return lib.lpsp_sample(C.byref(s), a.ctypes.data_as(C.c_void_p), len(a)), s.rng


@pytest.fixture(scope="session")
def model_dir():
    return ROOT / "models"


@pytest.fixture
def engine(model_dir):
    e = Engine(model_dir / "stories260K.lpsp")
    assert e.err == 0
    yield e
    e.close()
