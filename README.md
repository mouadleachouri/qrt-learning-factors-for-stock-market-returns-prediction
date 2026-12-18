# qrt-learning-factors-for-stock-market-returns-prediction

[Learning factors for stock market returns prediction](https://challengedata.ens.fr/challenges/72), a challenge by QRT on ENS Challenge Data: predict the next-day returns of 50 stocks with a linear factor model whose factors must be orthonormal. Final score: 0.0901 on the private leaderboard (rank 255 of 433, December 2026), against 0.0342 for the challenge's benchmark.

## The problem

The training data holds the daily returns of 50 stocks over 754 days. A model is a pair (A, β). A is a 250 × 10 matrix with orthonormal columns, a point of the Stiefel manifold: each column is a factor, a weighting of a stock's last 250 returns. β ∈ ℝ¹⁰ combines the 10 factors into a prediction, with the same (A, β) for every stock and every day.

The score is the cosine similarity between the predicted and the realized returns across stocks, averaged over days 250 to 753. It is computed on 50 other stocks over the same days. A matrix A that is not orthonormal (to 1e-6) scores -1.

## Approach

Everything is in `main.ipynb`.

**Exploration.** Daily returns are heavy-tailed. Jarque-Bera and Anderson-Darling tests reject normality for almost every stock, and a t-Student fit on stock 12 gives 5 to 6 degrees of freedom. With 754 days, p-values go to zero even for small deviations, so I also measured the effect size: t-Student fits on 1,000 random one-year blocks per stock. Most stocks stay heavy-tailed; stocks 7 and 24 are the exceptions. Correlations between stocks use Spearman ranks for the same reason, ordered by hierarchical clustering.

**Benchmark.** The challenge's baseline is a random search: 1,000 uniformly random Stiefel matrices (Householder QR of Gaussian matrices, with the sign fix that makes them uniform), β fitted by least squares, best train score kept.

**Only the direction of w = Aβ matters.** The predictions depend on (A, β) only through w = Aβ ∈ ℝ²⁵⁰. Any nonzero w can be written as Aβ with A orthonormal (put w/‖w‖ in the first column and complete it), and the cosine does not change when the predictions are scaled by a positive number. So w can be fitted by any method and converted to (A, β) at the end.

**Ridge.** w is fitted by ridge regression of the next-day return on the 250 lagged returns, pooled over all stocks and days. I compared two day weightings: plain, where volatile days dominate, and 1/‖Y_t‖², where each day counts equally as in the metric. The test set holds other stocks over the same days, so the penalty is chosen by cross-validation grouped by stock: 5 folds of 10 held-out stocks, averaged over 20 random partitions. AIC and BIC would not fit here, since the rows are far from independent.

**Smoothness penalty.** The ridge penalty is replaced by λ‖Δ²w‖², the squared second differences of w across lags, which pushes neighboring lags toward similar weights. The fit stays in closed form, through a generalized eigendecomposition.

**Cosine ascent on the sphere.** Ridge minimizes a squared error, which is only a proxy for the metric. Since only the direction of w matters, I maximize the mean cosine itself over the unit sphere of ℝ²⁵⁰, by Riemannian gradient ascent (Boumal, *An Introduction to Optimization on Smooth Manifolds*): gradient, projection onto the tangent space, fixed step, renormalization. The ascent starts from the day-weighted ridge. I planned to pick the number of iterations by CV, but the CV score kept rising through all 100.

**Smoothness on the sphere.** The same ascent on f(w) - μ‖Δ²w‖², with μ chosen by CV. This is the model I selected.

**Fixed factors.** To see whether the factor structure helps, I fixed A and fitted only β: the two factors named in the challenge description (5-day mean return and momentum), then blocks of lags. These models barely overfit, but they underfit badly. The score climbs with the number of blocks, all the way to one weight per lag.

## Results

| Model | CV (grouped by stock) | Train | Public | Private |
| --- | --- | --- | --- | --- |
| Benchmark: best of 1,000 random Stiefel matrices | - | 0.0493 | 0.0450 | - |
| Ridge, plain (α = 5.62) | 0.0406 | - | - | - |
| Ridge, day-weighted (α = 1.78) | 0.0469 | 0.1374 | 0.0812 | - |
| Second-difference penalty (α = 0.178) | 0.0496 | 0.1289 | 0.0736 | - |
| Cosine ascent on the sphere | 0.0518 | 0.1491 | **0.0838** | - |
| Cosine ascent with the second-difference penalty (μ = 0.008) | **0.0542** | 0.1394 | 0.0788 | **0.0901** |
| Fixed factors: 5-day mean and momentum | 0.0203 | 0.0221 | - | - |
| Fixed factors: 10 blocks of lags | 0.0107 to 0.0195 | 0.0309 to 0.0362 | - | - |

Train scores are in-sample and optimistic. The site only shows the private score of the selected submission.

## Model choice

Both smoothed models scored below their unsmoothed versions on the public leaderboard, against what the CV said. The public score uses only part of the test set, and the challenge does not say which part. A bootstrap over stocks, with out-of-fold predictions, puts the first drop 2 to 4 standard deviations below the expected gap, depending on whether the public part is half the stocks, half the days or all of the test set. So it is either unusual noise or test stocks unlike ours. The CV gain of the penalty is also thinner than it looks: the 20 partitions reuse the same 50 stocks, and when the stocks are resampled, the +0.0024 is about one standard deviation.

Before submitting the penalized sphere model, I set a rule: select it if its public score stays above 0.076. It scored 0.0788, so I kept it. Its private score of 0.0901 is about what other entries with a similar public score got. Whether the unpenalized model would have done better is unknown.

## Limits

The test stocks cover the same days as the training stocks, so w can learn what happened on those particular days. In a quick check outside the notebook, ridge fitted on the first half of the days scored about 0.003 on the second half. The leaderboard rewards fitting the shared days much more than it rewards forecasting.

## Running it

The data is not in the repository. Download `x_train.csv` and `y_train.csv` from the [challenge page](https://challengedata.ens.fr/challenges/72) (you need to be logged in and registered to the challenge) into `data/`, then:

```sh
uv sync
```

and open `main.ipynb` with the project's environment. The block bootstrap takes about 5 minutes the first time, then joblib caches it in `cache/`. The CV of the penalized sphere model takes about 3 minutes, and the fixed-factor section about 1 minute. The submission files are written to `data/`.
