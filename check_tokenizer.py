import tokenizer as tokenizer_mod

tok = tokenizer_mod.load()
print("vocab_size:", tok.vocab_size)

for path in ["../data/train_corpus.txt", "../data/dev_eval.txt"]:
    text = open(path, encoding="utf-8").read()
    ids = tok.encode(text)
    n_bytes = len(text.encode("utf-8"))
    ok = tok.decode(ids) == text
    print(f"{path}: bytes={n_bytes:,} tokens={len(ids):,} "
          f"bytes/token={n_bytes/len(ids):.2f} lossless={ok}")

# targeted Devanagari + mixed-script + edge-case round trip checks
samples = [
    "Hello, world! This is a test.",
    "मुंबई भारत का एक शहर है।",
    "Mixed English aur हिन्दी text together, with numbers 12345 and symbols !@#$%^&*()",
    "",
    " ",
    "\n\n\ttabs and newlines\n",
    "emoji test \U0001F600 \U0001F4A9 done",
]
for s in samples:
    ids = tok.encode(s)
    back = tok.decode(ids)
    print(f"lossless={back == s!r:5} n_tokens={len(ids):3d}  sample={s!r}")
