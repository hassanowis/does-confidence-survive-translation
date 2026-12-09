import json
import sys
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1]
PROJECT = KAGGLE.parents[1]
sys.path.insert(0, str(KAGGLE))

MODELS_JSON = PROJECT / "code" / "config" / "models.json"


@pytest.fixture
def models_cfg():
    with open(MODELS_JSON, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture
def rules():
    return {"min_letter_mass": 1e-3, "max_outside_mass": 0.30, "max_tie_share": 0.01, "max_skip_share": 0.01,
            "max_share_above_outside_mass": 0.10, "skip_balance_test_alpha": 0.05, "pilot_decline_range": [0.2, 0.95]}


class FakeTokenizer:
    """Whitespace-free toy tokenizer: each listed piece is one token, anything else one token per character."""

    def __init__(self, pieces, bos=None):
        self.vocab = {}
        for p in pieces:
            self.vocab.setdefault(p, len(self.vocab))
        self.pieces = sorted(pieces, key=len, reverse=True)
        self.bos_token = bos
        self.bos_token_id = self.vocab.setdefault(bos, len(self.vocab)) if bos else None

    def _tok(self, s):
        out, i = [], 0
        while i < len(s):
            for p in self.pieces:
                if s.startswith(p, i):
                    out.append(self.vocab[p])
                    i += len(p)
                    break
            else:
                out.append(self.vocab.setdefault(s[i], len(self.vocab)))
                i += 1
        return out

    def encode(self, s, add_special_tokens=False):
        ids = self._tok(s)
        if add_special_tokens and self.bos_token:
            ids = [self.bos_token_id] + ids
        return ids

    def convert_ids_to_tokens(self, i):
        inv = {v: k for k, v in self.vocab.items()}
        return inv[i]

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids)


@pytest.fixture
def fake_tok():
    return FakeTokenizer
