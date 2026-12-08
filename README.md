# qrt-learning-factors-for-stock-market-returns-prediction

[Learning factors for stock market returns prediction](https://challengedata.ens.fr/challenges/72), a challenge by QRT on ENS Challenge Data: predict the next-day returns of 50 stocks with a linear factor model whose factors must be orthonormal. Work in progress. Best public score so far: 0.0812, against 0.0450 for the challenge's benchmark.

## The problem

The training data holds the daily returns of 50 stocks over 754 days. A model is a pair (A, β). A is a 250 × 10 matrix with orthonormal columns, a point of the Stiefel manifold: each column is a factor, a weighting of a stock's last 250 returns. β ∈ ℝ¹⁰ combines the 10 factors into a prediction, with the same (A, β) for every stock and every day.

The score is the cosine similarity between the predicted and the realized returns across stocks, averaged over days 250 to 753. It is computed on 50 other stocks over the same days. A matrix A that is not orthonormal (to 1e-6) scores -1.

## Approach

Everything is in `main.ipynb`.

**Exploration.** Daily returns are heavy-tailed. Jarque-Bera and Anderson-Darling tests reject normality for almost every stock, and a t-Student fit on stock 12 gives 5 to 6 degrees of freedom. With 754 days, p-values go to zero even for small deviations, so I also measured the effect size: t-Student fits on 1,000 random one-year blocks per stock. Most stocks stay heavy-tailed; stocks 7 and 24 are the exceptions. Correlations between stocks use Spearman ranks for the same reason, ordered by hierarchical clustering.

**Benchmark.** The challenge's baseline is a random search: 1,000 uniformly random Stiefel matrices (Householder QR of Gaussian matrices, with the sign fix that makes them uniform), β fitted by least squares, best train score kept.

**Only the direction of w = Aβ matters.** The predictions depend on (A, β) only through w = Aβ ∈ ℝ²⁵⁰. Any nonzero w can be written as Aβ with A orthonormal (put w/‖w‖ in the first column and complete it), and the cosine does not change when the predictions are scaled by a positive number. So w can be fitted by any method and converted to (A, β) at the end.

**Ridge.** w is fitted by ridge regression of the next-day return on the 250 lagged returns, pooled over all stocks and days. I compared two day weightings: plain, where volatile days dominate, and 1/‖Y_t‖², where each day counts equally as in the metric. The test set holds other stocks over the same days, so the penalty is chosen by cross-validation grouped by stock: 5 folds of 10 held-out stocks, averaged over 20 random partitions. AIC and BIC would not fit here, since the rows are far from independent.

## Results

| Model | CV (grouped by stock) | Train | Public |
|---|---|---|---|
| Benchmark: best of 1,000 random Stiefel matrices | - | 0.0493 | 0.0450 |
| Ridge, plain (α = 5.62) | 0.0406 | - | - |
| Ridge, day-weighted (α = 1.78) | 0.0469 | 0.1374 | **0.0812** |

Day weighting beats plain ridge on all 20 partitions (+0.0063 on average). The ridge train score is in-sample and optimistic.

## Next step

Ridge minimizes a squared error, which is only a proxy for the cosine metric. The next step is to maximize the mean cosine itself by Riemannian gradient ascent on the Stiefel manifold: project the gradient onto the tangent space at A, take a step, then retract back onto the manifold with a QR decomposition, while β takes plain gradient steps. It will start from the ridge solution and be tuned with the same stock-grouped cross-validation.

## Running it

The data is not in the repository. Download `x_train.csv` and `y_train.csv` from the [challenge page](https://challengedata.ens.fr/challenges/72) (you need to be logged in and registered to the challenge) into `data/`, then:

```
uv sync
```

and open `main.ipynb` with the project's environment. The block bootstrap takes about 5 minutes the first time, then joblib caches it in `cache/`. The submission files are written to `data/`.
