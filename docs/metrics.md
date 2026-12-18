# Metric definitions

Every score is oriented so that **higher is better** and the range is 0 to 1. `R` is real data, `S` is synthetic data.
Fidelity metrics compare against the real *training* rows; utility and privacy metrics also use the real *holdout* the
generator never saw. Each metric returns `None` ("n/a") with a note when it does not apply.

## Data fidelity

| metric | what it measures | formula |
|---|---|---|
| `ks_complement` | largest gap between the real and synthetic CDF of a numeric column, mean over columns | `1 − max_x |F_R(x) − F_S(x)|` |
| `tvd_complement` | half the total absolute difference of category frequencies, mean over categorical columns (missing is a category) | `1 − ½ Σ_c |P_R(c) − P_S(c)|` |
| `wasserstein` | distance the mass must move, scaled by the real range | `1 − min(1, W₁(R,S) / (max R − min R))` |
| `correlation` | Spearman correlation gap over numeric pairs with a real relationship | `1 − |ρ_R − ρ_S| / 2`, pairs with `|ρ_R| ≥ 0.3` |
| `cramers_v` | gap in association strength over column pairs (numeric columns binned) | `V = √(χ² / (n·min(r−1, c−1)))`; `1 − mean |V_R − V_S|` |
| `alpha_precision` | realism of individual synthetic rows (Alaa et al., ICML 2022) | `1 − 2∫|P(α) − α| dα`, `P(α)` = share of S inside the α-typical region of R |
| `beta_recall` | coverage of the real data by the synthetic data | `1 − 2∫|R(β) − β| dβ`; a real row counts if its nearest synthetic row is typical for S and close to it |
| `mar_test` | does missingness depend on the other columns the same way? | train "is missing" classifiers on R and on S: `1 − |AUC_R − AUC_S|`; details list the top predictors |
| `detection` (stage 6) | a boosted-tree classifier separates real from synthetic (5-fold) | `1 − (2·max(AUC, 0.5) − 1)`; also lists the columns that give the fakes away |

Blind spots: `ks_complement`/`tvd_complement` look at one column at a time, so a 2% cluster can vanish while they barely
move. `cramers_v` gives strength, not direction. `alpha_precision`/`beta_recall` here use the encoded row as the embedding
(the original learns one), so compare across generators, not with published values. `detection` scores a perfect copy as 1,
so read it next to the privacy metrics.

## Data utility

| metric | what it measures | formula |
|---|---|---|
| `tstr` | train five model types on S, test on the real holdout, compare with training on R | `1 − clip((AUROC_R − AUROC_S) / (AUROC_R − 0.5), 0, 1)`; regression uses R². Details: AUPRC, macro-F1, TPR at 1% FPR for the rare class |
| `model_ranking` | do the models rank the same when trained on S and on R? | Spearman of the two leaderboards, rescaled `(ρ + 1) / 2` |

Blind spot: an aggregate AUROC can hide the loss of a minority class, so the details carry the rare-class numbers.

## Data privacy

| metric | what it measures | formula |
|---|---|---|
| `dcr_holdout` | are synthetic rows closer to training rows than to unseen real rows? | `share_train` = fraction of S closer to train than to holdout; `min(1, 2·(1 − share_train))` |
| `authenticity` | are synthetic rows further from their nearest training row than that row is from its own neighbours? | `min(1, 2 · share)` (unseen real data lands near 0.5, so the score is rescaled) |
| `membership_inference` | a classifier tries to tell training rows from unseen rows using distances to the synthetic data | `1 − max(0, 2·AUC − 1)`; details: TPR at 1% and 10% FPR |
| `differential_privacy` | the (ε, δ) the generator was trained under; reported, not scored | n/a |

None of these is a guarantee. A weak attack gives false comfort, so read `tpr_at_1pct_fpr` as well as the AUC.
`differential_privacy` is the only formal one, and it is a property of training: an ε sweep (`epsilons: [...]`) trains
DP generators at several budgets so you can plot fidelity, rare-case retention and attack results against ε.

## Rare-case lens (stage 5)

The user defines the slice in the metadata (`query:` for any pandas filter, or `column` + `max_frequency`).

| metric | what it measures | formula |
|---|---|---|
| `rare_retention` | how often the slice appears in S versus R, and how many of its category patterns survive | mean of `min(rate_S, rate_R) / max(rate_S, rate_R)` and `patterns(S ∩ R) / patterns(R)` |
| `slice_fidelity` | the column-wise and pair-wise fidelity metrics computed only on slice rows | mean of `ks_complement`, `tvd_complement`, `wasserstein`, `correlation`, `cramers_v` on the slice; 0 if the slice is absent from S |

No standard tail-fidelity metric exists, so these two are a proposal. Small slices give noisy scores; both report row counts.
