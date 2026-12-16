"""Fixed byte-level BPE (GPT-2 baseline) and raw-byte vocabulary (H-Net / hybrid).

Both expose the same interface. ``token_bytes[i]`` is the exact byte string of token ``i``
(b"" for special tokens), so generated responses are measured and capped in raw UTF-8 bytes
without re-tokenising anything."""
from __future__ import annotations

import hashlib
from pathlib import Path

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|sep|>"]


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable unicode map (used by ByteLevel BPE)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class _Base:
    pad_id: int
    bos_id: int
    eos_id: int
    sep_id: int
    token_bytes: list[bytes]

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    def decode_bytes(self, ids) -> bytes:
        return b"".join(self.token_bytes[int(i)] for i in ids)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    @property
    def identity(self) -> str:
        return hashlib.sha256(b"\x00".join(self.token_bytes) + self.kind.encode()).hexdigest()[:16]


class ByteTokenizer(_Base):
    """256 byte values + PAD/BOS/EOS/SEP (ids 256..259). Specials are not bytes and are
    excluded from bytes/chunk statistics."""

    kind = "bytes"

    def __init__(self):
        self.token_bytes = [bytes([i]) for i in range(256)] + [b""] * len(SPECIALS)
        self.pad_id, self.bos_id, self.eos_id, self.sep_id = 256, 257, 258, 259

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


class BPETokenizer(_Base):
    kind = "bpe"

    def __init__(self, tok):
        self.tok = tok
        vocab = tok.get_vocab()
        inv = {v: k for k, v in vocab.items()}
        u2b = {u: b for b, u in _bytes_to_unicode().items()}
        self.token_bytes = []
        for i in range(len(inv)):
            s = inv[i]
            self.token_bytes.append(b"" if s in SPECIALS else bytes(u2b[ch] for ch in s))
        self.pad_id, self.bos_id, self.eos_id, self.sep_id = (vocab[s] for s in SPECIALS)

    @classmethod
    def train(cls, texts, vocab_size: int = 4096) -> "BPETokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      show_progress=False)
        tok.train_from_iterator(texts, trainer)
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tok.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))


def tokenizer_spec(tok) -> dict:
    """Self-contained description stored inside checkpoints (BPE: the full tokenizer JSON)."""
    spec = {"kind": tok.kind, "identity": tok.identity, "vocab_size": tok.vocab_size}
    if tok.kind == "bpe":
        spec["json"] = tok.tok.to_str()
    return spec


def load_tokenizer(spec: dict):
    if spec["kind"] == "bytes":
        tok = ByteTokenizer()
    elif "json" in spec:
        from tokenizers import Tokenizer
        tok = BPETokenizer(Tokenizer.from_str(spec["json"]))
    else:
        tok = BPETokenizer.load(spec["path"])
    if spec.get("identity") and tok.identity != spec["identity"]:
        raise ValueError("tokenizer identity differs from the one recorded in the checkpoint")
    return tok


__all__ = ["BPETokenizer", "ByteTokenizer", "SPECIALS", "load_tokenizer", "tokenizer_spec"]
