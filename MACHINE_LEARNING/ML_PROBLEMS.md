# Machine Learning Problems

Companion practice problems for [ML.md](ML.md).

---

## Contents

### Foundations

1. [Covariance](#1-covariance) — 5 problems
2. [Correlation](#2-correlation) — 5 problems
3. [Entropy](#3-entropy) — 5 problems
4. Cross Entropy
5. Gradient Descent

---

## 1. Covariance

See [Covariance](ML.md#covariance) in `ML.md`. Use the **population** formula (divide by *n*) unless a problem says otherwise.

```text
                   Σ (xᵢ − mean_x)(yᵢ − mean_y)
    Cov(X, Y)  =  ─────────────────────────────
                               n
```

### Problem 1 — Ad spend and conversions

A growth team logs daily paid-ad spend (*X*, in hundreds of dollars) and sign-ups (*Y*) for 4 days:

| Day | Spend *X* | Sign-ups *Y* |
| --- | --------: | -----------: |
| Mon | 1 | 10 |
| Tue | 3 | 20 |
| Wed | 5 | 30 |
| Thu | 7 | 40 |

**(a)** Compute **mean_x** and **mean_y**.  
**(b)** For each day, compute *(x − mean_x)(y − mean_y)*.  
**(c)** Compute **Cov(X, Y)** (population).  
**(d)** Is the covariance positive, negative, or near zero? In one sentence, what does that mean for spend vs sign-ups?

**Solution**

**(a)** mean_x = (1+3+5+7)/4 = **4**; mean_y = (10+20+30+40)/4 = **25**.  

**(b)** Products:  
(1−4)(10−25) = (−3)(−15) = **45**  
(3−4)(20−25) = (−1)(−5) = **5**  
(5−4)(30−25) = (1)(5) = **5**  
(7−4)(40−25) = (3)(15) = **45**  

**(c)** Cov = (45+5+5+45)/4 = **25**.  

**(d)** **Positive** — when spend is above average, sign-ups tend to be above average too.

### Problem 2 — Same relationship, different units

You measure the same four days again, but record spend in **dollars** instead of hundreds of dollars. So the new feature is *X′ = 100 · X*:

```text
    X′:  100,  300,  500,  700
    Y:    10,   20,   30,   40     (unchanged)
```

**(a)** Without recomputing every product from scratch, explain how **Cov(X′, Y)** relates to **Cov(X, Y)** from Problem 1. Then give the new covariance.  
**(b)** Did the *real* relationship between spend and sign-ups change? Why is raw covariance awkward for comparing feature pairs in an ML pipeline?

**Solution**

**(a)** Scaling *X* by 100 scales every *(x − mean_x)* by 100, so Cov scales by 100: **Cov(X′, Y) = 100 × 25 = 2500**.  
**(b)** No — same days, same link. Covariance’s **magnitude depends on units**, so it is a poor way to compare unrelated feature pairs; prefer [correlation](ML.md#correlation).

### Problem 3 — Model latency vs error rate (negative cov)

An MLOps dashboard tracks average request latency in seconds (*X*) and model error rate in percent (*Y*) over 4 canary windows:

| Window | Latency *X* | Error % *Y* |
| --- | ----------: | ----------: |
| 1 | 1 | 40 |
| 2 | 2 | 30 |
| 3 | 3 | 20 |
| 4 | 4 | 10 |

**(a)** Compute **mean_x**, **mean_y**, and **Cov(X, Y)** (population).  
**(b)** Is Cov positive or negative? Interpret for latency vs errors.  
**(c)** A teammate says “negative covariance means the features are useless.” Agree or disagree in one sentence.

**Solution**

**(a)** mean_x = **2.5**; mean_y = **25**.  
Products: (−1.5)(15)=−22.5; (−0.5)(5)=−2.5; (0.5)(−5)=−2.5; (1.5)(−15)=−22.5.  
Cov = (−50)/4 = **−12.5**.  

**(b)** **Negative** — when latency is above average, error rate tends to be below average (here: slower windows look more accurate).  

**(c)** **Disagree** — negative co-movement is still a real association; it just goes in opposite directions.

### Problem 4 — Near-zero co-movement

Three users’ weekly training hours (*X*) and score on an unrelated pop quiz (*Y*):

```text
    X:  1,  2,  3
    Y:  5,  1,  5
```

**(a)** Compute population **Cov(X, Y)**.  
**(b)** Why is “near zero” a reasonable description here even though *Y* is not constant?  
**(c)** In feature EDA, what does near-zero covariance with the **label** suggest (cautiously)?

**Solution**

**(a)** mean_x = 2; mean_y = (5+1+5)/3 = **11/3**.  
Products: (1−2)(5−11/3) = (−1)(4/3) = −4/3  
(2−2)(1−11/3) = 0  
(3−2)(5−11/3) = (1)(4/3) = 4/3  
Sum = 0 → **Cov = 0**.  

**(b)** *Y* still varies, but its ups/downs are **not aligned** with whether *X* is above or below its mean — deviations cancel.  

**(c)** Little **linear** co-movement with the label — the feature may be weak for a linear model (still check nonlinear effects / other metrics).

### Problem 5 — Reading a 2×2 covariance matrix

For features `f1` and `f2`, a training pipeline prints:

```text
    Cov =  |  4.0   −1.2 |
           | −1.2    1.0 |
```

**(a)** What are **Var(f1)** and **Var(f2)**?  
**(b)** What is **Cov(f1, f2)**? Positive or negative co-movement?  
**(c)** Why must the matrix be **symmetric**?  
**(d)** If you only care about direction of association and comparable scale, what would you compute next, and why?

**Solution**

**(a)** Diagonal entries: Var(f1) = **4.0**, Var(f2) = **1.0**.  
**(b)** Off-diagonal: **−1.2** — **negative** co-movement.  
**(c)** Cov(f1, f2) = Cov(f2, f1) by definition, so the off-diagonals match.  
**(d)** **Correlation** (or a correlation matrix) — unitless and bounded in [−1, 1], so pairs are easier to compare than raw covariances.

---

## 2. Correlation

See [Correlation](ML.md#correlation) in `ML.md`.

```text
              Cov(X, Y)
    r  =  ─────────────────
            SD_X  ×  SD_Y
```

### Problem 1 — Hours on site and purchase amount

Before fitting a simple model, an analyst summarizes two features:

```text
    Cov(hours_on_site, purchase_$)  =  24
    SD(hours_on_site)               =   2
    SD(purchase_$)                  =  16
```

**(a)** Compute Pearson’s **r**.  
**(b)** Interpret *r* in plain language (strength and direction).  
**(c)** If you switch `hours_on_site` to **minutes** (*hours × 60*), what happens to **covariance** vs **correlation**? (Qualitative is enough.)

**Solution**

**(a)** *r* = 24 / (2 × 16) = 24/32 = **0.75**.  
**(b)** Moderately strong **positive** linear association: more hours on site tend to go with higher purchase amounts.  
**(c)** Covariance **grows** with the scale change; correlation **stays the same** (Cov and SD of the time feature scale together and cancel in *r*).

### Problem 2 — Feature redundancy check

You are building a churn model. Pairwise correlations among candidate numeric features:

| Feature pair | *r* |
| --- | ---: |
| `monthly_charge` vs `total_charge` | 0.91 |
| `monthly_charge` vs `support_tickets_30d` | 0.08 |
| `tenure_months` vs `logins_last_week` | −0.12 |
| `age` vs `satisfaction_score` | 0.02 |

**(a)** Which pair is most likely **redundant** for a linear model, and why?  
**(b)** A teammate says “*r* ≈ 0 means the two features are unrelated for modeling.” Give one reason that can be **wrong**.  
**(c)** `tenure_months` vs `logins_last_week` has *r* = −0.12. Does that mean a strong inverse relationship? Explain briefly.

**Solution**

**(a)** **`monthly_charge` vs `total_charge` (*r* = 0.91)** — very strong linear overlap; they likely carry nearly the same information.  
**(b)** Pearson *r* only captures **linear** association. A strong U-shaped or other nonlinear link can have *r* ≈ 0.  
**(c)** No — |0.12| is **weak**; near zero on the −1…+1 scale.

### Problem 3 — From variances to *r*

For two features:

```text
    Cov(X, Y) = −6
    Var(X)    =  4      →  SD_X = 2
    Var(Y)    =  9      →  SD_Y = 3
```

**(a)** Compute **r**.  
**(b)** Classify the association: strength and direction.  
**(c)** Can *r* be less than −1 with valid Cov/SD inputs? Why or why not?

**Solution**

**(a)** *r* = −6 / (2 × 3) = −6/6 = **−1**.  
**(b)** **Perfect negative** linear association.  
**(c)** **No** — by construction |*r*| ≤ 1; |*r*| > 1 means inconsistent Cov/SD (or a bug).

### Problem 4 — Rank the pairs for modeling triage

An EDA notebook shows:

| Pair | Cov | SD_X | SD_Y |
| --- | ---: | ---: | ---: |
| A | 50 | 10 | 10 |
| B | 50 | 50 | 50 |
| C | −8 | 4 | 4 |
| D | 0.3 | 1 | 1 |

**(a)** Compute *r* for each pair.  
**(b)** Which pair has the **strongest** linear association (largest |*r*|)?  
**(c)** Why is Pair A’s large covariance **misleading** if you only stare at Cov and ignore the SDs?

**Solution**

**(a)** A: 50/(10×10) = **0.50**; B: 50/(50×50) = **0.02**; C: −8/(4×4) = **−0.50**; D: 0.3/(1×1) = **0.30**.  
**(b)** **A and C** tie at |*r*| = 0.50 (strongest here).  
**(c)** Pair A and Pair B share Cov = 50, but B’s features are much more spread out, so *r* collapses to 0.02 — **scale hides in Cov**.

### Problem 5 — Nonlinear trap

A synthetic feature *X* and label *Y* satisfy *Y = X²* on *X ∈ {−2, −1, 0, 1, 2}*:

```text
    X:  −2, −1,  0,  1,  2
    Y:   4,  1,  0,  1,  4
```

**(a)** By symmetry, argue that **Cov(X, Y)** (and thus *r*) should be **0** without a full grind — or compute it.  
**(b)** Are *X* and *Y* “unrelated” for prediction?  
**(c)** What modeling takeaway does this give about relying on Pearson correlation alone in feature selection?

**Solution**

**(a)** mean_x = 0; mean_y = 2. Products *(x−0)(y−2)*: (−2)(2)=−4; (−1)(−1)=1; (0)(−2)=0; (1)(−1)=−1; (2)(2)=4. Sum = 0 → **Cov = 0**, so **r = 0**.  

**(b)** **No** — *Y* is a deterministic function of *X*; the link is **nonlinear**.  

**(c)** *r* ≈ 0 does **not** prove a feature is useless; check plots, mutual information, tree/model-based importance, etc.

---

## 3. Entropy

See [Entropy](ML.md#entropy) in `ML.md`. Use **log base 2** (answer in **bits**).

```text
    H(X)  =  − Σ  p(x)  log₂ p(x)
```

(Use *p log p* = 0 when *p* = 0. Round to **3 decimal places** if needed.)

### Problem 1 — Pure, fair, and skewed bags

A binary class label (Positive / Negative) appears in three datasets:

| Dataset | *p*(Positive) | *p*(Negative) |
| --- | ---: | ---: |
| A (pure) | 1.0 | 0.0 |
| B (fair) | 0.5 | 0.5 |
| C (skewed) | 0.9 | 0.1 |

**(a)** Compute **H** for A, B, and C.  
**(b)** Which has the most uncertainty? Which is easiest to “guess”?  
**(c)** What is the **maximum** entropy for a 2-class label, and when is it achieved?

**Solution**

**(a)** A: **0** bits. B: **1** bit. C: ≈ **0.469** bits.  
**(b)** **B** most uncertain; **A** easiest to guess (always Positive).  
**(c)** Maximum is **1 bit**, at the fair **50/50** mix.

### Problem 2 — Class mix in a decision-tree node

A fraud-detection tree is about to split. The current node has **20** transactions:

- **Fraud:** 5  
- **Legit:** 15  

**(a)** Write *p(fraud)* and *p(legit)*, then compute parent entropy **H**.  
**(b)** After a split on `device_new`, the children are:

| Child | Fraud | Legit | Total |
| --- | ---: | ---: | ---: |
| `device_new = true` | 4 | 1 | 5 |
| `device_new = false` | 1 | 14 | 15 |

Compute entropy of **each** child.  
**(c)** Compute **information gain** = parent *H* − weighted average of child *H* (weights = child size / 20).  
**(d)** Did this split make the data **purer** on average? How do you know?

**Solution**

**(a)** *p* = 0.25, 0.75 → *H* ≈ **0.811** bits.  

**(b)** `true`: ≈ **0.722** bits; `false`: ≈ **0.353** bits.  

**(c)** Weighted child *H* ≈ (5/20)(0.722) + (15/20)(0.353) ≈ **0.446**.  
IG ≈ 0.811 − 0.446 ≈ **0.366** bits.  

**(d)** **Yes** — positive gain means average child entropy fell below the parent.

### Problem 3 — Three-class intent labels

A support-ticket classifier has intents {Billing, Tech, Cancel} with counts **70 / 20 / 10** (n = 100).

**(a)** Write the three probabilities and compute **H**.  
**(b)** If the intents were perfectly balanced (1/3 each), what would *H* be? (Exact expression or decimal.)  
**(c)** Is the real dataset more or less uncertain than the balanced one? Why does that matter for a majority-class baseline?

**Solution**

**(a)** *p* = 0.7, 0.2, 0.1 → *H* ≈ **1.157** bits.  
**(b)** *H* = log₂ 3 ≈ **1.585** bits.  
**(c)** **Less** uncertain (lower *H*) — a majority baseline that always predicts Billing is already fairly strong because the label is skewed.

### Problem 4 — Compare two candidate splits

Parent node: **16** emails, **12 spam / 4 ham** (*H* ≈ 0.811 bits, same formula as Problem 2a).

**Split S1** (`has_link`):

| Child | Spam | Ham | Total |
| --- | ---: | ---: | ---: |
| Yes | 10 | 0 | 10 |
| No | 2 | 4 | 6 |

**Split S2** (`length > 50`):

| Child | Spam | Ham | Total |
| --- | ---: | ---: | ---: |
| Yes | 6 | 2 | 8 |
| No | 6 | 2 | 8 |

**(a)** Compute information gain for **S1**.  
**(b)** Compute information gain for **S2**.  
**(c)** Which split should the tree prefer, and why?

**Solution**

**(a)** Child Yes: pure → *H* = **0**. Child No: *p* = 2/6, 4/6 → *H* ≈ **0.918**.  
Weighted ≈ (10/16)(0) + (6/16)(0.918) ≈ **0.344**.  
IG ≈ 0.811 − 0.344 ≈ **0.467** bits.  

**(b)** Each child has *p* = 0.75/0.25 → *H* ≈ **0.811**; weighted *H* = 0.811; **IG = 0**.  

**(c)** Prefer **S1** — much higher information gain (actually separates a pure spam leaf).

### Problem 5 — Imbalanced production labels

A production fraud stream is **99% legit / 1% fraud** (n = 1000 → 990 / 10).

**(a)** Compute label entropy **H**.  
**(b)** Compare to a balanced 50/50 stream (*H* = 1). Which is “easier” in the entropy sense?  
**(c)** Why can low label entropy still mean a **hard ML problem** in fraud detection?

**Solution**

**(a)** *H* = −(0.99 log₂ 0.99 + 0.01 log₂ 0.01) ≈ **0.081** bits.  
**(b)** The imbalanced stream has **much lower** entropy — a majority “always legit” guess is rarely surprised.  
**(c)** Entropy of the label mix ≠ task difficulty: the rare class is what you care about, so accuracy can look great while recall on fraud is terrible — you need precision/recall/PR-AUC, not just low *H*.
