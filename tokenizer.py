"""Byte-level BPE tokenizer trained on train_corpus.txt only (see
train_tokenizer.py). Base vocab is the 256 raw bytes; merges are learned
by frequency and saved to bpe_merges.json, loaded here at runtime.

Byte-level means encode() can never fail on arbitrary UTF-8: any byte not
covered by a merge just stays a literal byte token. Losslessness is
structural, not just tested: id_to_bytes[new_id] is defined as the literal
concatenation of its two parent token's bytes, so decoding whatever ids
encode() produces always reconstructs the exact original bytes, regardless
of which merges get applied.

Interface kept for train.py / evaluate.py:
  load() -> tokenizer with .encode(str) -> list[int], .decode(list[int])
  -> str, .vocab_size. load() takes no required args; bpe_merges.json is
  resolved relative to this file so it works with any cwd and no internet.
"""
import json
import os
import re

PAT = re.compile(r"\S+|\s+")

_DEFAULT_MERGES_PATH = os.path.join(os.path.dirname(__file__), "bpe_merges.json")


class BPETokenizer:
    def __init__(self, merges, vocab_size):
        # merges: list of [a, b, new_id], in the order they were learned
        # (earlier = higher priority at encode time, standard BPE rule)
        self.merge_ranks = {(a, b): rank for rank, (a, b, _) in enumerate(merges)}
        self.merge_to_id = {(a, b): new_id for a, b, new_id in merges}
        self.vocab_size = vocab_size
        self.id_to_bytes = {i: bytes([i]) for i in range(256)}
        for a, b, new_id in merges:
            self.id_to_bytes[new_id] = self.id_to_bytes[a] + self.id_to_bytes[b]

    def _bpe_word(self, ids):
        ids = list(ids)
        while len(ids) > 1:
            pairs = list(zip(ids, ids[1:]))
            ranked = [(self.merge_ranks[p], i) for i, p in enumerate(pairs)
                      if p in self.merge_ranks]
            if not ranked:
                break
            _, i = min(ranked)
            pair = (ids[i], ids[i + 1])
            new_id = self.merge_to_id[pair]
            ids = ids[:i] + [new_id] + ids[i + 2:]
        return ids

    def encode(self, text):
        out = []
        for word in PAT.findall(text):
            out.extend(self._bpe_word(word.encode("utf-8")))
        return out

    def decode(self, ids):
        return b"".join(self.id_to_bytes[i] for i in ids).decode("utf-8")

    def save(self, path):
        merges = [[a, b, self.merge_to_id[(a, b)]] for (a, b) in
                  sorted(self.merge_ranks, key=self.merge_ranks.get)]
        with open(path, "w") as f:
            json.dump({"type": "bpe", "merges": merges,
                       "vocab_size": self.vocab_size}, f)


class ByteTokenizer:
    """Kept for comparison / fallback. Not used by load() once BPE merges
    are trained."""
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "byte"}, f)


def load(path=None):
    """Return the tokenizer used by train.py / evaluate.py."""
    if path is None:
        path = _DEFAULT_MERGES_PATH
    if not os.path.exists(path):
        return ByteTokenizer()
    with open(path) as f:
        data = json.load(f)
    return BPETokenizer(data["merges"], data["vocab_size"])
