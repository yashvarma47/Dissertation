# Message to supervisor — 25 August 2026

*Send as a single email or Teams message. Figures are from commit `3d0d87b`;
supporting detail is in `docs/supervisor_note_full_search.md`.*

---

**Subject: Full-fidelity results after the 50×100 run, and responses to your cost-reduction plan**

Dear Professor,

I had prepared a note on the completed 50×100 run, but your computational-cost message arrived before I sent it, so I have held it back and combined everything into this single update. Since your message I have completed three further checks, all of which bear directly on your proposals.

## 1. The 50×100 NSGA-II run

Completed in **9.31 hours**: 5,050 evaluation slots, 4,370 evaluated and 680 served from cache (13.5%), 4,368 successes, 2 failures, 0 NaN. Capped loss-KL objectives as specified, seed 42. It produced a **50-member Pareto front on the debug subsets** (forget 512 / retain 1,024 / test 1,024). No LoRA, no RMIA reference models, no objective changes. The original checkpoint's SHA-256 was verified unchanged before and after the run.

## 2. Full-fidelity re-evaluation

All 50 front members were re-measured on forget = 5,000, retain = 45,000, test = 10,000. All 50 succeeded, at 64.4 s each, 54.7 minutes in total.

- The front is **47 members, not 50** — three were dominated once measured properly.
- **41–42 of 50 rank positions changed** on each objective.
- Balanced candidates dropped from **4 to 2**.
- `corr(debug, full) ≈ +0.91`, so the debug-subset search was sound for *screening* but not reliable enough for *reporting*. That is why I re-measured rather than reporting the debug numbers directly.

## 3. Selectivity — the main scientific result

Using S = (forget-loss gained) / (retain-loss paid):

| | best S | median S |
|---|---|---|
| debug front | 1.814 | 1.044 |
| **full-fidelity front** | **1.047** | **1.002** |

I also re-measured the ten most selective strategies from the entire 5,050 evaluations (none of them was a front member). The best, **S = 7.075, became S = 1.299**. More tellingly, **eight of the ten turned out to be near-inert** — full-fidelity forget losses of 0.001–0.012 against an original of 0.0009. Their high S was a ratio of two near-zero quantities. Among the two that changed the model measurably, the best S was 1.064.

**Conclusion: selective forgetting was not observed anywhere in the current operator library at full fidelity.** Every strategy that unlearns measurably trades forget loss against retain loss at roughly 1:1.

## 4. f2 and f3 — your concern is confirmed

`corr(f2, f3)` **tightened** from +0.9807 on the debug subsets to **+0.9945 at full fidelity**. The third objective is contributing almost no independent information. Your instinct here is supported by measurement, and more strongly at full fidelity than at debug scale.

## 5. Your cheap stage (64 forget / 256 retain) — measured

I tested it directly against full fidelity on the 50 front members:

| | 512/1024 (the search) | **64/256 (your cheap stage)** |
|---|---|---|
| Spearman f1 | +0.896 | **+0.648** |
| Spearman f2 | +0.918 | **+0.721** |
| Spearman f3 | +0.904 | **+0.658** |
| cost per strategy | 7.7 s | **4.2 s** |

Top-30% retention: f1 keeps 10/15 of the truly best (67%), f2 keeps 11/15 (73%), f3 keeps 10/15 (67%).

**The cheap stage is usable for screening.** Cost falls from 63 s to 4.2 s, a 15× reduction.

One caveat: **f1 cap saturation is inflated at 64 samples.**

```
512/1024:  2/50 capped
64/256:    9/50 capped
full:      3/50 capped
```

64 forget samples make 4.5× more strategies look maximally forgetting than really are. Because saturated strategies tie on f1 and are then separated only by f2 and f3, this mis-ranks that group in a consistent direction rather than randomly. I would suggest either **(A) 128 forget / 512 retain** for the cheap stage, or **(B) auto-promoting cap-saturated candidates to the medium stage** rather than screening them on f1.

## 6. Runtime profile — where acceleration can and cannot help

Fitted across all 4,368 uncached evaluations:

```
runtime = 1.035 s per action + 2.296 s fixed
≈ 70% operators, 30% measurement
```

Even if operator cost went to **exactly zero**, the run would fall from 9.31 h to about **2.79 h — a 3.34× ceiling**. Reaching 10 hours → 1 minute would need roughly **559×**. Adapter acceleration alone therefore cannot deliver that target, because it addresses only part of the runtime.

**Your informative instance selection and progressive multi-fidelity are the more important levers**, since instance selection reduces operator cost and measurement cost simultaneously — it is the only one of the three techniques that attacks both.

## 7. LoRA-XS — my concern is compatibility, not only runtime

This is the part I would most value your direction on, because the difficulty is structural rather than a matter of speed.

Our ResNet-18 is almost entirely convolutional:

```
total parameters   11,173,962
  Conv2d           11,159,232   99.87%   (20 modules)
  BatchNorm2d           9,600    0.09%
  Linear (fc)           5,130    0.05%   (1 module)
```

LoRA-XS derives its adapter from an SVD of a **2-D weight matrix**, whereas Conv2d kernels are **4-D**. As published, LoRA-XS would therefore attach essentially **only to the final `fc` layer**.

The consequence is not merely a smaller speedup. **Stem, layer1, layer2, layer3 and layer4 — the main body of the model, and five of the six layer groups the chromosome selects over — would have no adapter acceleration at all.** Since layer-wise evolution is the core of this design, confining adapters to `fc` would weaken what the chromosome actually means: the search would be evolving layer-group choices while acceleration applied to only one of them.

### Operator compatibility

Your division of labour is the right one, and it resolves a difficulty I had been carrying. Adapters should be used only for the **gradient-based operators** — `GA`, `FT`, `BS`, `NEGGRAD_PLUS`, `RL_FORGET` — while the **direct parameter-editing operators** — `SALUN`, `WFISHER`, `WNOISE`, `L1_SHRINK`, `EWC_PB` — continue to write to the model parameters. That is exactly right, since those five are defined as writes on the weights themselves and have no meaning on an adapter core.

This does create a **hybrid execution model**, and mixed chromosomes need an explicit merge rule. If a chromosome applies `GA` through an adapter and then `L1_SHRINK` on the same layer group, should `L1_SHRINK` see:

1. base weights only,
2. merged base + adapter weights, or
3. adapters kept separate until final evaluation?

The three give different results, and our atomicity rule requires the choice to be stated before implementation rather than discovered afterwards.

### Recommendation

If adapter acceleration is required, I believe **standard Conv2d-compatible LoRA is technically safer than LoRA-XS for this ResNet-18 setup** — unless you specifically want custom Conv2d LoRA-XS implemented and validated. Plain LoRA keeps all six layer groups reachable and preserves the meaning of layer-wise evolution, whereas LoRA-XS would first require custom Conv2d support, and that support would itself need validating before any search result based on it could be trusted.

So, directly: **should I implement custom Conv2d LoRA-XS, or may I use standard Conv2d-compatible LoRA as the adapter mechanism for gradient-based operators?**

One smaller note: the GPU is a GTX 1650 (TU117, `sm_75`) with **no tensor cores**, so BF16/FP16 will mainly reduce memory rather than deliver large speedups. Memory has not been a constraint — the full-fidelity pass over 45,000 retain images ran comfortably within 4.29 GB.

## 8. A correctness point on refreshing the instance subsets

Your scheme refreshes the selected instances per batch while holding them fixed within a batch. With the elitist (μ+λ) selection this search uses, surviving parents carry their objectives forward from earlier generations. If the subset changes between generations, those parents were scored on a **different measuring instrument** from their children, which makes dominance comparisons between them unsound. Our objective cache, keyed by canonical strategy, would also return values measured on the old subset.

Two clean fixes: **(A)** fix the selected subsets for the whole run, or **(B)** re-evaluate the entire population whenever subsets refresh, which costs the current 13.5% cache benefit. Which would you prefer?

A related question on the selection criterion: choosing instances by "ability to distinguish between candidate strategies" is circular at the start of a run, before any candidates have been evaluated. Would you like it seeded from a pilot population, or based on a strategy-independent proxy such as per-instance loss variance under the original model?

## 9. Where the bottleneck now appears to be

Since no selective forgetting was observed at full fidelity, the binding constraint appears to be **the operator library rather than computational cost**. Faster evaluation will let us explore far more quickly, but searching faster over the same operator library may converge more quickly to the same S ≈ 1 ceiling.

Your own sequence anticipated this — step 4 was *"if S > 1 remains unreachable, investigate/extend the operator library."* That condition appears to have been met at full fidelity, before the re-run rather than after it, which may save us a full search cycle.

I would also flag that a **selectivity-based third objective** is the one refinement I would now argue against for the current library. It can only select for strategies that exist, and on this evidence it would most likely reward the near-inert strategies that produced the spurious S = 7.075 in the first place.

## Questions

1. Should I prioritise **extending or changing the operator library first**, then apply informative instance selection and progressive multi-fidelity for cheaper iteration? Or implement the acceleration pipeline first? Or keep the current result and write it up as a negative finding?
2. For the cheap stage, do you prefer **64/256 with cap-saturated candidates auto-promoted**, or **128/512**?
3. For LoRA, should I implement **custom Conv2d LoRA-XS**, or is **standard Conv2d-compatible LoRA** acceptable as the adapter mechanism for gradient-based operators?
4. For refreshed informative subsets, should they be **fixed for the whole run**, or should the **whole population be re-evaluated each generation**?

I have kept the implementation state unchanged while collecting these measurements, so I can proceed in whichever direction you prefer.

Best regards,
Yash
