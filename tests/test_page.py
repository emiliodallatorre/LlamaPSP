import ctypes as C

from conftest import lib

FORMAT, USER, MODEL = range(3)


class Page(C.Structure):
    _fields_ = [("code", C.c_ubyte * 8192), ("owner", C.c_short * 8192),
                ("start", C.c_short * 1025), ("length", C.c_int), ("lines", C.c_int)]


def build(engine, ids, kinds, width=37):
    p = Page()
    lib.page_build(C.byref(p), C.byref(engine.raw.tok), (C.c_int * len(ids))(*ids),
                   bytes(kinds), len(ids), width)
    lines = [bytes(p.code[p.start[i]:p.start[i + 1]]).decode("latin-1") for i in range(p.lines)]
    return lines, p


def test_wraps_at_words(engine):
    ids = engine.encode("The quick brown fox jumps over the lazy dog, incomprehensibilities")
    lines, p = build(engine, ids, [MODEL] * len(ids), 12)
    assert lines == ["The quick ", "brown fox ", "jumps over ", "the lazy ", "dog, ",
                     "incomprehens", "ibilities"]
    assert p.owner[0] == 0 and p.owner[p.length - 1] == len(ids) - 1


def test_conversation(engine):
    question = engine.encode_chat("Hi?")
    answer = engine.encode("Hello\nyou")
    words = engine.encode("Hi?")
    start = next(i for i in range(len(question)) if question[i:i + len(words)] == words)
    kinds = [USER if start <= i < start + len(words) else FORMAT for i in range(len(question))]
    ids = question + answer
    lines, _ = build(engine, ids, kinds + [MODEL] * len(answer))
    assert lines == ["> Hi?\n", "\n", "Hello\n", "you"]


def test_characters_split_between_tokens(engine):
    text = "\u201cna\u00efve\u201d \u4f60 \u2013 ok"
    ids = engine.encode(text)
    assert build(engine, ids, [MODEL] * len(ids))[0] == ['"na\u00efve" ? - ok']
    # A character that is still missing its end isn't shown.
    ids = engine.encode("a\u4f60")
    assert build(engine, ids[:-1], [MODEL] * (len(ids) - 1))[0] == ["a"]


def test_letters_that_chirp(engine):
    ids = engine.encode("Hi you\n")
    _, p = build(engine, ids, [MODEL] * len(ids))
    heard = [lib.page_letter(C.byref(p), c, c + 1) for c in range(p.length)]
    assert [h >= 0 for h in heard] == [True, True, False, True, True, True, False]
    assert heard[0] == 0 and heard[5] == p.owner[5]
    assert lib.page_letter(C.byref(p), 0, 3) == p.owner[1]
    assert lib.page_letter(C.byref(p), 3, 3) == -1


def test_labels(engine):
    def label(token, size=20):
        out = C.create_string_buffer(size)
        lib.page_label(C.byref(engine.raw.tok), token, out, size, C.c_char(b"_"), C.c_char(b"|"))
        return out.value
    assert label(engine.encode(" the")[0]) == b"_the"
    assert label(engine.encode("\n")[0]) == b"|"
    assert label(2) == b"[END]"
    assert label(engine.encode(" the")[0], 3) == b"_t"
