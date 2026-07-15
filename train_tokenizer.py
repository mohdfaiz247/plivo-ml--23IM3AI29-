"""Trains a byte-level BPE tokenizer on train_corpus.txt ONLY.

Base vocab is the 256 raw bytes; merges are learned greedily by frequency,
same idea as GPT-2's tokenizer. Byte-level means any UTF-8 text can always
be encoded (unmerged bytes fall back to literal byte tokens) and the
round trip is exact by construction: id_to_bytes[new_id] is defined as the
literal concatenation of its two parents, so decoding whatever ids encode()
picks always reconstructs the original bytes, regardless of merge choices.

Pretokenization splits on whitespace boundaries only (\\S+|\\s+), which
tiles any string with no gaps/overlaps (lossless) and keeps English words
and Devanagari word-clusters as separate merge units so the two scripts
don't pollute each other's merge statistics.

Uses incremental pair-count updates (not a full corpus rescan per merge):
after picking the best pair, only the unique words that actually contain
it are touched. This is what makes training a few thousand merges over a
7MB corpus tractable in pure Python.

    python train_tokenizer.py --data ../data/train_corpus.txt --vocab_size 4000 --out bpe_merges.json
"""
import argparse
import json
import re
import time
from collections import Counter

PAT = re.compile(r"\S+|\s+")


def get_word_freqs(text):
    freqs = Counter(PAT.findall(text))
    return {tuple(w.encode("utf-8")): c for w, c in freqs.items()}


def word_pairs(word):
    return list(zip(word, word[1:]))


def add_word(word, freq, pair_counts, pair_index):
    for p in word_pairs(word):
        pair_counts[p] += freq
        pair_index.setdefault(p, set()).add(word)


def remove_word(word, freq, pair_counts, pair_index):
    for p in word_pairs(word):
        pair_counts[p] -= freq
        if pair_counts[p] <= 0:
            del pair_counts[p]
        s = pair_index.get(p)
        if s is not None:
            s.discard(word)
            if not s:
                del pair_index[p]


def merge_word(word, pair, new_id):
    out = []
    i = 0
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def train_bpe(text, num_merges, log_every=200):
    word_freqs = get_word_freqs(text)
    print(f"{len(word_freqs):,} unique words from {sum(word_freqs.values()):,} total")

    pair_counts = Counter()
    pair_index = {}
    for word, freq in word_freqs.items():
        for p in word_pairs(word):
            pair_counts[p] += freq
            pair_index.setdefault(p, set()).add(word)

    merges = []  # list of (a, b, new_id) in learned order
    t0 = time.time()
    for i in range(num_merges):
        if not pair_counts:
            print("no more pairs to merge, stopping early")
            break
        best_pair, best_count = pair_counts.most_common(1)[0]
        if best_count < 2:
            print("best remaining pair has count < 2, stopping early")
            break
        new_id = 256 + i

        affected = list(pair_index.get(best_pair, ()))
        for word in affected:
            freq = word_freqs.pop(word, None)
            if freq is None:
                continue
            remove_word(word, freq, pair_counts, pair_index)
            new_word = merge_word(word, best_pair, new_id)
            word_freqs[new_word] = word_freqs.get(new_word, 0) + freq
            add_word(new_word, freq, pair_counts, pair_index)

        merges.append((best_pair[0], best_pair[1], new_id))
        if (i + 1) % log_every == 0:
            print(f"merge {i+1:5d}/{num_merges}  pair={best_pair} -> {new_id}  "
                  f"count={best_count}  words={len(word_freqs):,}  "
                  f"({time.time()-t0:.0f}s)")

    return merges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab_size", type=int, default=4000)
    ap.add_argument("--out", default="bpe_merges.json")
    args = ap.parse_args()

    text = open(args.data, encoding="utf-8").read()
    num_merges = args.vocab_size - 256
    assert num_merges > 0, "vocab_size must be > 256"

    t0 = time.time()
    merges = train_bpe(text, num_merges)
    vocab_size = 256 + len(merges)

    with open(args.out, "w") as f:
        json.dump({"type": "bpe", "merges": merges, "vocab_size": vocab_size}, f)
    print(f"saved {len(merges)} merges -> vocab_size {vocab_size} to {args.out} "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
