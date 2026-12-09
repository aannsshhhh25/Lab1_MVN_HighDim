# Lab1_MVN_HighDim

**The "Financial Crisis" Portfolio Architecture: High-Dimensional Covariance Estimation under Multivariate Normal (MVN) Assumptions**

STA504B-8: High Dimensional Data Analysis, Lab Tutorial 1 (Finance)
Author: Ansh Tripathi | Roll No. 2340209 | 8 BSc Statistics Honours

---

## 1. Scenario

A boutique investment firm manages a portfolio of **p = 50 sector ETFs**. We have only **n = 40 months** of historical returns. The portfolio manager wants Markowitz mean-variance optimisation, which needs the **inverse of the covariance matrix**.

Because p > n, the classical maximum likelihood estimator (MLE) of the covariance matrix is **singular**. It cannot be inverted, and the optimisation model crashes. As the Quantitative Data Architect, the task is to:

1. Explain mathematically why the MLE fails.
2. Explain why the sample eigenvalues make portfolio weights unstable.
3. Design and deploy regularised estimators that restore a valid, invertible covariance matrix.

---

## 2. Mathematical theory (Part A)

Notation: returns x₁, …, xₙ ~ N_p(μ, Σ), with n = 40 and p = 50. The sample mean is x̄ and the MLE candidate is

```
S = (1/n) Σᵢ (xᵢ − x̄)(xᵢ − x̄)ᵀ
```

### 2.1 Why the likelihood is unbounded when p > n

With the mean replaced by x̄, the log-likelihood is

```
ℓ(Σ) = −(np/2) log(2π) − (n/2) [ log|Σ| + tr(Σ⁻¹ S) ]
```

**Step 1: S is rank deficient.** After centring, 40 months of data span at most 39 independent directions, so

```
rank(S) = r ≤ n − 1 = 39 < p = 50
```

S therefore has at least 11 eigenvalues that are exactly zero.

**Step 2: build valid covariance matrices.** Let Σ_ε be S with every zero eigenvalue replaced by a small ε > 0. For every ε > 0 it is positive definite, so it is a legitimate covariance matrix.

**Step 3: watch the likelihood.**

```
log|Σ_ε|      = (sum of log λⱼ over the r non-zero eigenvalues) + (p − r) log ε
tr(Σ_ε⁻¹ S)   = r        (does not depend on ε)
```

The trace term stays fixed because the data have no variation in the empty directions. The log-determinant term goes to −∞ as ε shrinks, and the likelihood subtracts it. Therefore

```
ℓ(Σ_ε) → +∞   as ε → 0⁺,   because p − r > 0
```

**Conclusion.** The likelihood has no finite maximum over positive definite matrices, so the MLE does not exist in the usual sense.

**Why it lies on the boundary.** The sequence Σ_ε converges to S itself. S is positive semi-definite but has zero eigenvalues, so it is singular and sits on the **boundary of the positive definite cone**. Geometrically, the fitted Gaussian collapses onto the 39-dimensional subspace that contains the data and becomes infinitely tall at the observations.

When p ≤ n − 1, S is positive definite and is the unique maximiser. The problem is ill-posed only when p > n − 1.

### 2.2 The condition number and the Marchenko–Pastur law

Let γ = p/n. If all true eigenvalues were equal (to σ²), the sample eigenvalues would still spread over the Marchenko–Pastur band:

```
γ = p/n = 50/40 = 1.25
Band: from σ²(1 − √γ)²  to  σ²(1 + √γ)²
Upper edge: (1 + √1.25)² ≈ 4.49
```

When γ > 1, a share of the eigenvalues also collapses to exactly zero. For this lab:

- The largest sample eigenvalues are inflated by roughly 4.5 times.
- At least 11 eigenvalues are exactly zero.
- The condition number is infinite:

```
κ(S) = λ_max / λ_min = ∞   when λ_min = 0
```

(The Marchenko–Pastur law is an asymptotic result, so with n = 40 and p = 50 these numbers are approximate.)

**Why portfolio weights become unstable.** The Markowitz minimum-variance weights are

```
w = Σ⁻¹ 1 / (1ᵀ Σ⁻¹ 1)
Σ⁻¹ = Σⱼ (1/λⱼ) uⱼ uⱼᵀ
Relative error in w  ≲  κ × relative error in the covariance estimate
```

Tiny eigenvalues are amplified by 1/λⱼ. The optimiser treats these noise directions as nearly risk-free and builds extreme long and short positions that change wildly between samples. When p > n, the inverse does not exist at all.

### 2.3 The architect's fix: regularised estimators

**Architecture 1: Ledoit–Wolf linear shrinkage.** Blend S with a scaled identity target:

```
Σ̂_LW = (1 − α) S + α m I,   m = tr(S)/p,   0 < α ≤ 1
Eigenvalues: (1 − α) λⱼ + α m  ≥  α m  > 0
```

Even a zero eigenvalue is lifted above zero, so the matrix is positive definite and invertible. Shrinking pulls the over-spread eigenvalues toward their average, which is the correction the Marchenko–Pastur law calls for. Ledoit and Wolf give a closed-form α that minimises the expected Frobenius error, so no cross-validation is needed. The price is a small, deliberate bias in exchange for a large drop in variance.

**Architecture 2: Eigenvalue-floor regularisation (implemented in the R script).** Take the eigendecomposition of S and raise every eigenvalue below a floor to that floor:

```
floor = 0.10 × median(positive eigenvalues of S)
λ̃ⱼ = max(λⱼ, floor)
Σ̂_EF = Σⱼ λ̃ⱼ uⱼ uⱼᵀ
```

All eigenvalues are now at least the floor, so the matrix is positive definite and the condition number is bounded by λ_max / floor. It changes only the problematic (near-zero) eigenvalues, so it adds very little bias.

**Alternative discussed in the theory: graphical lasso.** Under the MVN assumption, a zero in the precision matrix Θ = Σ⁻¹ means two assets are conditionally independent given all others. The graphical lasso estimates Θ directly with an ℓ₁ penalty:

```
Θ̂ = argmax over Θ ≻ 0 of [ log det Θ − tr(SΘ) − λ Σ_{j≠k} |Θⱼₖ| ],   Σ̂_GL = Θ̂⁻¹
```

For any λ > 0 the penalised objective has a unique, finite, positive definite maximiser, which removes the unboundedness. It is a natural extension but is not implemented in the script.

| | Ledoit–Wolf | Eigenvalue floor | Graphical lasso |
|---|---|---|---|
| Idea | Shrink toward a scaled identity | Raise small eigenvalues to a floor | Sparse precision matrix |
| Tuning | Automatic formula | Floor = 10% of median eigenvalue | Cross-validation or EBIC |
| Implemented here | Yes | Yes | No (theory only) |

---

## 3. R deployment (Part B)

`Lab-1.1.R` performs the following:

1. Simulates a 40 × 50 return matrix from a multivariate normal distribution. The true covariance has unit variances and a constant correlation of 0.25; the true mean is 0.001.
2. Computes the classical MLE covariance and attempts the Markowitz weights. The inversion fails, so the weights are `NA`.
3. Computes the Ledoit–Wolf covariance (`corpcor::cov.shrink`) and the eigenvalue-floor covariance, then their Markowitz weights.
4. Runs a Monte Carlo evaluation (B = 200 replications) and reports the Frobenius MSE, squared bias and variance of each estimator, relative to the true covariance matrix.
5. Produces scree plots, a condition-number comparison, a weights comparison, covariance heatmaps and an eigenvalue distribution plot (10 figures in total).

---

## 4. Results

### 4.1 The classical MLE fails

| Quantity | Value |
|---|---|
| Matrix size | 50 × 50 |
| Rank of MLE | 39 |
| Near-zero eigenvalues | 11 |
| Determinant | ≈ −4.08 × 10⁻¹⁸⁷ (numerically zero) |
| Markowitz weights | `NA` for all 50 ETFs (inversion failed) |

### 4.2 Rank and condition number

| Method | Rank | Condition number |
|---|---|---|
| Classical MLE | 39 | ∞ |
| Ledoit–Wolf | 50 | 19.87 |
| Eigenvalue floor | 50 | 170.86 |

Both regularised estimators are full rank and invertible, and both produce portfolio weights that sum to 1.

### 4.3 Frobenius MSE, bias and variance (B = 200)

Values are divided by p² so they are per-entry averages.

| Method | MSE | Bias (squared) | Variance |
|---|---|---|---|
| Classical MLE | 0.02570 | 0.00017 | 0.02553 |
| Ledoit–Wolf | 0.01941 | 0.00668 | 0.01273 |
| Eigenvalue floor | 0.02568 | 0.00014 | 0.02554 |

**Reading the table.**

- Ledoit–Wolf cuts the MSE by about 24% and roughly halves the variance. It does so by accepting more bias (0.0067 against 0.0002), which is the expected bias–variance trade-off.
- The eigenvalue floor has almost the same MSE and variance as the MLE. It repairs the singularity (the matrix becomes invertible, with a finite condition number) but does not reduce sampling noise in the large eigenvalues.
- The MLE has the lowest bias, but its variance is far too high and it cannot be inverted.


### 4.4 Conclusion

With more assets than months, the MLE is singular and the Markowitz optimisation cannot run. Regularisation turns the ill-posed problem into a well-posed one. Ledoit–Wolf shrinkage gives the best overall accuracy and the best-conditioned matrix, while the eigenvalue floor is a simple fix that restores invertibility with minimal bias.

---


