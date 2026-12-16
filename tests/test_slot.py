"""Action-point decoding: the 43 action names scored by the model, a rule chooses, the rest is untouched."""
import pytest
import torch
import torch.nn as nn

from clat.env import ACTION_NAMES
from clat.generate import generate_batch, generate_batch_slot
from clat.models import ActorCritic, GPT2, GPT2Config
from clat.ppo import sequence_logprobs
from clat.prompts import parse_response
from clat.slot import action_tails, choose, score_actions
from clat.tokenization import BPETokenizer, ByteTokenizer


def gen(seed):
    return torch.Generator().manual_seed(seed)


def ctrl(i, l, feat):
    return 1.0, torch.zeros(43)


@pytest.fixture(scope="module")
def tiny():
    tok = ByteTokenizer()
    torch.manual_seed(0)
    return ActorCritic(GPT2(GPT2Config(vocab_size=tok.vocab_size, n_layer=2, d_model=64, n_head=4, d_ff=128, n_ctx=2048))), tok


# --------------------------------------------------------------------------- task 1

def test_tails_are_the_canonical_tokenisation_for_bytes_and_bpe():
    bpe = BPETokenizer.train(["<reasoning>go</reasoning>\n<action>%s</action>" % n for n in ACTION_NAMES] * 3, vocab_size=400)
    for tok in (ByteTokenizer(), bpe):
        tails = action_tails(tok)
        assert len(tails) == 43
        for name, tail in zip(ACTION_NAMES, tails):
            assert tok.encode("<action>" + name + "</action>") == tok.encode("<action>") + tail
            assert tok.decode(tail) == name + "</action>"


def test_scores_are_the_models_own_log_probabilities(tiny):
    model, tok = tiny
    prefix = [tok.bos_id] + tok.encode("obs") + [tok.sep_id] + tok.encode("<reasoning>x</reasoning>\n<action>")
    l = score_actions(model, tok, [prefix, list(prefix)], action_tails(tok), batch=7)
    assert l.shape == (2, 43) and torch.allclose(l.exp().sum(-1), torch.ones(2), atol=1e-5)
    with torch.no_grad():
        raw = torch.stack([sequence_logprobs(model, tok.pad_id, [prefix], [t])["logp"][0] for t in action_tails(tok)])
    assert torch.allclose(l[0], torch.log_softmax(raw, -1).cpu(), atol=1e-4)
    assert torch.allclose(l[0], l[1], atol=1e-5)
    bare = score_actions(model.lm, tok, [prefix], action_tails(tok))      # a pretraining checkpoint has no value head
    assert torch.allclose(bare[0], l[0], atol=1e-5)


# --------------------------------------------------------------------------- task 2

def test_choice_follows_exp_l_over_tau_plus_bias():
    l = torch.log_softmax(torch.tensor([2.0, 1.0, 0.0] + [-30.0] * 40), -1)
    bias = torch.zeros(43)
    bias[2] = 3.0
    g = gen(0)
    n = [0] * 43
    for _ in range(4000):
        n[choose(l, 0.5, bias, g)[0]] += 1
    want = torch.softmax(l / 0.5 + bias, -1)
    assert all(abs(n[i] / 4000 - float(want[i])) < 0.03 for i in range(3))
    assert torch.allclose(choose(l, 0.5, bias, g)[1].exp(), want, atol=1e-6)
    with pytest.raises(ValueError):
        choose(l, 0.0, bias, g)


class WideTok(ByteTokenizer):
    """Bytes plus one token that completes ``<action>`` and already carries the first letter of a name."""

    def __init__(self):
        super().__init__()
        self.token_bytes = self.token_bytes + [b"<action>L"]


LEAD = "<reasoning>a</reasoning>\n<action>"


class Scripted(nn.Module):
    """Writes a fixed response per prompt (keyed by the prompt's second character), then EOS."""

    def __init__(self, tok, n_ctx=4096):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.cfg = type("C", (), {"n_ctx": n_ctx})()
        self.tok = tok
        b = lambda s: list(s.encode())
        self.script = {ord("0"): b(LEAD), ord("1"): b("<reasoning>a"),
                       ord("2"): b("<reasoning>a</reasoning>\n") + [260] + b("EFT</action>"), ord("3"): b(LEAD)}

    def forward(self, ids, attn=None, **kw):
        B, T = ids.shape
        logits = torch.zeros(B, T, len(self.tok.token_bytes))
        for r in range(B):
            sc = self.script[int(ids[r, 2])]
            for t in range(3, T):
                logits[r, t, sc[t - 3] if t - 3 < len(sc) else self.tok.eos_id] = 50.0
        return {"logits": logits, "hidden": torch.zeros(B, T, 8), "past": None, "aux": {}}


LEFT, DO = ACTION_NAMES.index("LEFT"), ACTION_NAMES.index("DO")


def to_left(i, l, feat):
    b = torch.zeros(43)
    b[LEFT] = 1000.0
    return 1.0, b


def test_rows_that_reach_the_action_point_end_with_a_valid_action():
    tok = WideTok()
    a, b, c = generate_batch_slot(Scripted(tok), tok, ["p0", "p1", "p2"], to_left, [gen(1), gen(2), gen(3)], keep_slot=True)
    assert a.slot["status"] == "scored" and a.stop_reason == "stop_seq" and a.text == LEAD + "LEFT</action>"
    assert parse_response(a.text).action_id == a.slot["chosen"] == LEFT
    assert ACTION_NAMES[a.slot["model_top"]] in ("UP", "DO")   # the scripted model prefers the shortest names; the rule overrode it
    assert len(a.slot["l"]) == 43 and len(a.slot["feat"]) == 8 and a.slot["tau"] == 1.0
    assert a.logp_sum == pytest.approx(sum(a.token_logps)) and a.token_logps[-1] == pytest.approx(a.slot["logp_choice"])
    assert tok.decode(a.response_ids) == a.text
    # never reached <action>: left exactly as generated, invalid, not scored
    assert b.slot["status"] == "not_reached" and b.slot["chosen"] is None and b.stop_reason == "eos"
    assert not parse_response(b.text).ok
    # the completing token carried more bytes: plain generation finished it, never scored
    assert c.slot["status"] == "unclean" and c.slot["chosen"] is None and parse_response(c.text).action_id == LEFT


def test_unscored_rows_are_exactly_plain_generation():
    tok = WideTok()
    m = Scripted(tok)
    plain = generate_batch(m, tok, ["p1", "p2"], generators=[gen(2), gen(3)])
    slot = generate_batch_slot(m, tok, ["p1", "p2"], ctrl, [gen(2), gen(3)])
    assert [g.response_ids for g in plain] == [g.response_ids for g in slot]
    assert [g.stop_reason for g in plain] == [g.stop_reason for g in slot]


def test_choice_does_not_depend_on_the_batch():
    tok = WideTok()
    m = Scripted(tok)
    flat = lambda i, l, feat: (1000.0, torch.zeros(43))     # near-uniform: the draw matters
    alone = generate_batch_slot(m, tok, ["p0"], flat, [gen(5)])[0]
    mixed = generate_batch_slot(m, tok, ["p1", "p0", "p2"], flat, [gen(9), gen(5), gen(7)])[1]
    others = [generate_batch_slot(m, tok, ["p0"], flat, [gen(s)])[0].slot["chosen"] for s in (6, 7, 8)]
    assert alone.response_ids == mixed.response_ids and alone.slot["chosen"] == mixed.slot["chosen"]
    assert len({alone.slot["chosen"], *others}) > 1           # the draw comes from the row's own generator


def test_a_prefix_too_long_to_score_is_left_to_plain_generation():
    tok = WideTok()
    m = Scripted(tok, n_ctx=4 + len(LEAD) + 10)              # no room for the longest name
    g = generate_batch_slot(m, tok, ["p3"], to_left, [gen(1)])[0]
    assert g.slot["status"] == "context" and g.slot["chosen"] is None and not parse_response(g.text).ok


def test_the_byte_cap_applies_to_the_chosen_name_too():
    tok = WideTok()
    g = generate_batch_slot(Scripted(tok), tok, ["p0"], to_left, [gen(1)], max_response_bytes=len(LEAD) + 3)[0]
    assert g.stop_reason == "byte_cap" and g.text == LEAD + "LEF" and not parse_response(g.text).ok


def test_real_model_rows_agree_alone_and_in_a_batch(tiny):
    model, tok = tiny
    alone = generate_batch_slot(model, tok, ["p"], ctrl, [gen(5)], max_response_bytes=64)[0]
    mixed = generate_batch_slot(model, tok, ["q", "p"], ctrl, [gen(9), gen(5)], max_response_bytes=64)[1]
    assert alone.response_ids == mixed.response_ids and alone.slot["status"] == mixed.slot["status"]
