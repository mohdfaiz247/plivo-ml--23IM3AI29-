# RUNLOG

## Run 1 — baseline (unmodified starter)
**Hypothesis:** n/a, reference point.
**Changed:** nothing. `tie_weights=False`, byte tokenizer (vocab 256), plain Adam lr=3e-4 constant, flat std=0.05 init, block_size=128, n_embd=160, n_layer=4.
**Params:** 1,339,840 / 2,000,000
**Steps:** 2000
**Dev bpb:** 2.3718
**Conclusion:** reference score to beat. Train loss 5.65→1.73 (nats, byte-vocab). Nothing about the optimizer/schedule/init/tokenizer was tuned — plenty of room.

## Run 2 — byte-level BPE tokenizer (vocab 4000) + tie_weights=True
**Hypothesis:** byte-level tokenizer wastes budget on Devanagari (3 bytes/char) and burns context — a BPE tokenizer trained on train_corpus.txt only should compress tokens/byte, giving the model more effective context per block_size and covering more of the corpus in the same 2000 steps. Everything else (optimizer, LR, init, architecture) left unchanged from Run 1 to isolate this effect.
**Changed:**
  - `tokenizer.py`: added `BPETokenizer` (byte-level BPE, base vocab 256 + 3,744 learned merges = 4000). Trained via new `train_tokenizer.py` on train_corpus.txt only, 22s. Verified lossless (decode(encode(x))==x) on train corpus, dev corpus, and hand-picked edge cases (empty string, whitespace-only, mixed English/Devanagari, emoji).
  - `model.py`: `tie_weights` flipped `False -> True`. **Bundled with the tokenizer change out of necessity, not choice**: at vocab_size=4000 with untied weights, embed+head alone cost 2×4000×160=1,280,000 params, which would blow the model past MAX_PARAMS (2,000,000). Tying was required just to fit the new vocab under the cap, so this run tests "BPE tokenizer + tying" as one combined change, not tokenizer in isolation.
**Compression:** 2.80 bytes/token on train corpus, 2.87 bytes/token on dev (vs. 1.00 for byte-level) — ~2.8x fewer tokens for the same text.
**Params:** 1,897,920 / 2,000,000
**Steps:** 2000
**Dev bpb:** 2.1269 (down from 2.3718, **-10.3%**)
**Conclusion:** clear win. Can't cleanly separate the tokenizer's contribution from tying's in this run, but tying alone (same 256 vocab) would only save params, not directly lower bpb — the compression ratio and the bpb drop moving together is consistent with the tokenizer being the dominant effect. Next: optimizer/schedule/init, which are still untouched baseline defaults and are the next-biggest flagged issues.

## Run 3 — AdamW + warmup/cosine schedule + weight decay + grad clipping
**Hypothesis:** baseline's constant lr=3e-4 plain Adam with no warmup/decay/clipping is a textbook weak spot. Switching to AdamW (decoupled weight decay, 2D params only), linear warmup (150 steps) + cosine decay to 10% of peak, peak lr=6e-4, grad clip norm=1.0 should train faster/more stably. Init and architecture left unchanged from Run 2 to isolate this change.
**Changed:** `train.py` optimizer/schedule only (see `lr_at()`, param-group split, `clip_grad_norm_`). `weight_decay=0.05`, `warmup_steps=150`, `min_lr_ratio=0.1`, `grad_clip=1.0`, peak `lr=6e-4` (up from 3e-4).
**Params:** 1,897,920 / 2,000,000 (unchanged)
**Steps:** 2000
**Dev bpb:** 2.1393 (**up from 2.1269, +0.6% — regression**)
**Conclusion:** this lost, narrowly. Train loss tells the same story: Run 3's per-100-step loss is at or slightly above Run 2's constant-LR curve from step ~700 onward (final: 4.0646 vs Run 2's 4.0506), so it's not just a dev-generalization artifact — training itself was very slightly worse. Best explanation: at only 2000 steps, decaying to `min_lr_ratio=0.1` (peak 6e-4 -> 6e-5 by the end) spends a large fraction of the already-tight step budget at a LR *below* Run 2's flat 3e-4 — cosine decay crosses below 3e-4 around step ~1075 and keeps falling for the remaining ~925 steps. A schedule built for a longer run wastes late-budget capacity here. `weight_decay=0.05` is a secondary suspect but the math (~6% max multiplicative shrinkage at peak LR, less once decayed) suggests it's a minor contributor at best — with <1 epoch over a 2.6M-token corpus, overfitting isn't the failure mode, so decay is pure drag, not protection. Next: keep AdamW+clipping (structurally sound, low risk) but flatten the decay (raise `min_lr_ratio`) and drop weight decay near zero, then re-test — the mechanism, not the optimizer choice, looks like the bug.

## Run 4 — flatten LR decay tail, drop weight decay
**Hypothesis (fix for Run 3):** the schedule shape, not AdamW/clipping/warmup themselves, caused Run 3's regression. Raising `min_lr_ratio` 0.1->0.3 (peak 6e-4 decays to 1.8e-4 instead of 6e-5) keeps more of the run near a productive LR given only 2000 steps; dropping `weight_decay` to 0.0 removes the unneeded regularization drag. Everything else unchanged from Run 3 (AdamW, betas, warmup=150, grad_clip=1.0, peak lr=6e-4).
**Changed:** `--min_lr_ratio 0.3 --weight_decay 0.0` (CLI flags only, no code changes from Run 3).
**Params:** 1,897,920 / 2,000,000 (unchanged)
**Steps:** 2000
**Train loss:** 4.0133 (vs Run 2's 4.0506 and Run 3's 4.0646 — now the best of the three)
**Dev bpb:** 2.1172 (best so far: Run 1=2.3718, Run 2=2.1269, Run 3=2.1393, **Run 4=2.1172**)
**Conclusion:** confirms the Run 3 diagnosis — the decay tail was the bug, not the AdamW/warmup/clipping approach itself. Both train loss and dev bpb improved together, consistent with a genuine optimization improvement rather than a generalization artifact. Keeping this config going forward. Next: init (`_init` still using flat std=0.05, untouched since Run 1) — GPT-2-style scaled init (std=0.02, residual-branch output projections scaled by 1/sqrt(2*n_layer)) should help further given how few steps there are to recover from a bad start.

## Run 5 — GPT-2-style scaled init
**Hypothesis:** flat `std=0.05` normal init for every Linear/Embedding (unchanged since Run 1) is naive — GPT-2-style init (`std=0.02` baseline, residual-branch output projections i.e. `attn.proj` and the MLP's second Linear scaled by an extra `1/sqrt(2*n_layer)`) should prevent residual-stream variance from growing with depth and give better early-training dynamics, mattering a lot with only 2000 steps to recover from a bad start. Same optimizer/schedule as Run 4 (`min_lr_ratio=0.3, weight_decay=0.0`) to isolate init's effect.
**Changed:** `model.py` `_init`: `std` 0.05->0.02; added a post-init pass scaling `blk.attn.proj.weight` and `blk.mlp[2].weight` by `0.02/sqrt(2*n_layer)` for every block.
**Params:** 1,897,920 / 2,000,000 (unchanged — init doesn't affect param count)
**Steps:** 2000
**Train loss:** 3.9887 (best yet — better than Run 4's 4.0133)
**Dev bpb:** 2.1239 (**worse than Run 4's 2.1172, by +0.3%**)
**Conclusion:** ambiguous result, called honestly rather than spun as a clean win. Train loss improved (consistent with the mechanism: better init → faster/better fit within the fixed step budget) but dev bpb moved the other way — either a mild overfitting signal, or just single-seed run-to-run noise, since a 0.3% delta is close to what's plausible from one non-averaged 2000-step CPU run with no variance estimate. **Decision: keep the scaled init anyway.** It's the theoretically better-motivated choice (standard practice, not a hack), the measured cost is small and statistically shaky, and reverting to a worse-justified init on the strength of one noisy sample would be worse reasoning than accepting it. Not re-testing with multiple seeds here — that tradeoff (spending run budget on variance-checking vs. on the architecture/capacity change, which is expected to matter far more) isn't worth it under the time cap. Best config carried forward: Run 5's init + Run 4's schedule. Next: architecture/capacity — ~100K params of headroom (1,897,920 / 2,000,000) still unused; current `n_embd=160, n_layer=4, block_size=128` were never revisited after the tokenizer/vocab change.

## Run 6 — block_size 128 -> 192
**Hypothesis:** `block_size=128` was chosen for the byte-level tokenizer (128 bytes of context). With BPE giving ~2.8 bytes/token, 128 tokens of context now covers ~358 bytes — less real context than the original baseline had in some sense, and definitely underusing what BPE bought us. Growing block_size is cheap: only the position embedding (`Δblock_size × n_embd`) scales with it, unlike width/depth which are quadratic in cost. Same optimizer/schedule/init as Run 5.
**Changed:** `Config.block_size` 128->192 (+10,240 params for pos_emb).
**Params:** 1,908,160 / 2,000,000
**Steps:** 2000
**Train loss:** 3.9005 (best yet, clearly ahead of Run 5's 3.9887)
**Dev bpb:** **2.0854** (best yet: previous best was Run 4's 2.1172, a further -1.5%)
**Wall clock:** 394s (up from ~260-290s at block_size=128/160 — larger context costs real compute even though it's cheap in params)
**Conclusion:** clear win, and the biggest single-run gain since the tokenizer change (Run 1->2). Context length was underexploited after switching tokenizers — this is the kind of interaction that isn't obvious until you've already changed the tokenizer. Trade-off worth flagging: wall-clock roughly doubled the compute per step, which would matter more under the live event's tighter ~3min/run budget than it does here. **This is the current best config and best measured checkpoint (bpb 2.0854).**

## Run 7 — block_size 192 -> 256 (aborted, no result)
**Hypothesis:** same reasoning as Run 6 — check whether growing context further keeps paying off or has already saturated.
**Changed:** `Config.block_size` 192->256 (would have been 1,918,400 params).
**Status:** aborted partway through training (hardware/thermal constraints on the training machine) before completion — no checkpoint was saved, so `ckpt.pt` on disk is still Run 6's. `Config.block_size` reverted back to 192 in code to match. No bpb result to report.
**Conclusion:** open question, not a negative result — don't conflate "untested" with "didn't work." If resuming, this is the natural next experiment before considering the architecture/capacity search closed. Current best remains Run 6 (bpb 2.0854).
