# Uncapped `loss_kl` pilot — recorded negative result

20 x 5, seed 42, `objective_mode: loss_kl`, **no cap on L_f**
(`forget_loss_cap: null` reproduces this run).

## Why only a console log

The per-individual CSVs from this run were **lost**: the capped re-run used the
same config file and therefore the same `results_dir`, overwriting them. The
console log below is the complete record of what was reported. To regenerate the
CSVs, set `forget_loss_cap: null` in `configs/search/nsga2_pilot_loss_kl.yaml`
and change `results_dir`, then re-run -- the pilot is deterministic (seed 42).

## Headline result

    best f1 reached          -1.80e+35
    exploded evaluations     21 of 119 successful (18%)
    exploded front members   13 of 20
    failed evaluations       1  (MIA could not be computed; objectives were nan)
    balanced candidates      0
    distinct normalised f1   1  (all 98 sane individuals collapsed to one value)

`f1 = -L_f` is unbounded above in `L_f`, so the search maximised forget loss
without limit until the model's losses stopped being representable numbers. One
extreme outlier then owned the min-max normalisation range, so f1 stopped
discriminating between real candidates entirely.

Fixed by capping at `ln(C) = 2.3026` -- see `../pilot_loss_kl/`.
