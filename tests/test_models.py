"""Tokenizers, GPT-2 causality/padding/cache consistency, and supervision masks."""
import math

import pytest
import torch

from clat.generate import generate, prompt_ids
from clat.models import ActorCritic, GPT2, GPT2Config
from clat.sft import Example, collate, encode_example, response_loss
from clat.tokenization import BPETokenizer, ByteTokenizer

CORPUS = ["<reasoning>I see a tree east of me, so I chop it.</reasoning>\n<action>DO</action>",
          "Local map (9 rows by 11 columns):\n..TT...\nLegend: @ = you; T = tree; ~ = water.",
          "Inventory: wood 0, stone 0. Health 9, food 8. Ünïcødé ✓ 木"] * 20


@pytest.fixture(scope="module")
def bpe():
    return BPETokenizer.train(CORPUS, vocab_size=400)


def tiny(vocab, n_ctx=2048):
    torch.manual_seed(0)
    return GPT2(GPT2Config(vocab_size=vocab, n_layer=2, d_model=64, n_head=4, d_ff=128, n_ctx=n_ctx))


@pytest.mark.parametrize("kind", ["bpe", "bytes"])
def test_tokenizer_roundtrip_and_specials(kind, bpe):
    tok = bpe if kind == "bpe" else ByteTokenizer()
    for text in CORPUS[:3] + ["new text never seen: Ω≈ç√ 🙂\n\t end"]:
        ids = tok.encode(text)
        assert tok.decode_bytes(ids) == text.encode("utf-8")
        assert tok.decode(ids) == text
    specials = {tok.pad_id, tok.bos_id, tok.eos_id, tok.sep_id}
    assert len(specials) == 4 and all(tok.token_bytes[i] == b"" for i in specials)
    if kind == "bytes":
        assert tok.vocab_size == 260 and tok.encode("é") == [0xC3, 0xA9]


def test_gpt2_parameter_count_baseline_config():
    m = GPT2(GPT2Config(vocab_size=4096))
    rep = m.param_report()
    assert rep["total"] == sum(p.numel() for p in m.parameters())
    assert 4.6e6 < rep["total"] < 4.85e6, rep  # ~4.73M with 4096 vocab, tied embeddings


def test_causality_future_suffix_does_not_change_prefix():
    m = tiny(260).eval()
    a = torch.randint(0, 256, (1, 40))
    b = a.clone()
    b[0, 25:] = torch.randint(0, 256, (15,))
    with torch.no_grad():
        la, lb = m(a)["logits"], m(b)["logits"]
    assert torch.equal(la[0, :25], lb[0, :25]) or torch.allclose(la[0, :25], lb[0, :25], atol=1e-6, rtol=0)
    assert not torch.allclose(la[0, 25:], lb[0, 25:])


def test_padding_does_not_change_valid_logits_or_loss():
    tok = ByteTokenizer()
    m = tiny(tok.vocab_size).eval()
    ex = [Example("short prompt", "<reasoning>r</reasoning><action>DO</action>", "e", 0),
          Example("a much longer prompt " * 5, "<reasoning>long reason</reasoning><action>NOOP</action>", "e", 1)]
    enc = [encode_example(tok, e) for e in ex]
    with torch.no_grad():
        alone = [m(torch.tensor([e["ids"]]))["logits"][0] for e in enc]
        b = collate(enc, tok.pad_id)
        both = m(b["ids"], b["attn"])["logits"]
        for i, e in enumerate(enc):
            assert torch.allclose(both[i, :len(e["ids"])], alone[i], atol=1e-5)
        l1, s1 = response_loss(m, collate(enc[:1], tok.pad_id))
        bpad = collate([enc[0], enc[1]], tok.pad_id)  # enc[0] now padded to enc[1]'s length
        _, s2 = response_loss(m, bpad)
        _, s3 = response_loss(m, collate(enc[1:], tok.pad_id))
    assert math.isclose(s2["nll_sum"], s1["nll_sum"] + s3["nll_sum"], rel_tol=1e-5)
    assert s2["n_targets"] == s1["n_targets"] + s3["n_targets"]


@pytest.mark.parametrize("kind", ["bpe", "bytes"])
def test_supervision_covers_response_and_eos_only(kind, bpe):
    tok = bpe if kind == "bpe" else ByteTokenizer()
    ex = Example("PROMPT TEXT", "<reasoning>I chop.</reasoning>\n<action>DO</action>", "e", 0)
    e = encode_example(tok, ex)
    b = collate([e], tok.pad_id)
    tgt = b["ids"][0, 1:][b["loss_mask"][0]].tolist()
    assert tgt[-1] == tok.eos_id
    assert tok.decode_bytes(tgt[:-1]) == ex.response.encode()  # reasoning AND action, nothing of the prompt
    act = b["ids"][0, 1:][b["action_mask"][0]].tolist()
    assert b"DO" in tok.decode_bytes(act) and len(tok.decode_bytes(act)) <= len(b"DO</action>") + 8


def test_kv_cache_matches_full_forward():
    m = tiny(260).eval()
    ids = torch.randint(0, 256, (1, 30))
    with torch.no_grad():
        full = m(ids)["logits"][0]
        out = m(ids[:, :20], use_cache=True)
        steps = [out["logits"][0]]
        past = out["past"]
        for t in range(20, 30):
            o = m(ids[:, t:t + 1], past=past, use_cache=True)
            past = o["past"]
            steps.append(o["logits"][0])
    assert torch.allclose(torch.cat(steps), full, atol=1e-5)


def test_generation_cached_equals_uncached_and_stops():
    tok = ByteTokenizer()
    pol = ActorCritic(tiny(tok.vocab_size)).eval()
    g1 = generate(pol, tok, "hello", max_response_bytes=40, generator=torch.Generator().manual_seed(3))
    g2 = generate(pol, tok, "hello", max_response_bytes=40, generator=torch.Generator().manual_seed(3), use_cache=False)
    assert g1.response_ids == g2.response_ids and abs(g1.logp_sum - g2.logp_sum) < 1e-4
    assert g1.stop_reason in {"byte_cap", "eos", "stop_seq"}
    assert len(g1.response_bytes) <= 40
    assert g1.prompt_ids == prompt_ids(tok, "hello")
