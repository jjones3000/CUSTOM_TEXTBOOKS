# Machine Learning

---

## Contents

### History of AI and Machine Learning

1. [Early ideas (1940s–1950s)](#early-ideas-1940s1950s)
2. [Birth of AI (1956–1960s)](#birth-of-ai-19561960s)
3. [Expert systems and AI winters (1970s–1980s)](#expert-systems-and-ai-winters-1970s1980s)
4. [Statistical machine learning (1990s–2000s)](#statistical-machine-learning-1990s2000s)
5. [Deep learning boom (2010s)](#deep-learning-boom-2010s)
6. [Generative AI and agents (2017–today)](#generative-ai-and-agents-2017today)

### Mathematical Foundations

1. [Mean, Variance, and Standard Deviation](#mean-variance-and-standard-deviation)
2. [Covariance](#covariance)
3. [Correlation](#correlation)
4. [Probability and Bayes' Theorem](#probability-and-bayes-theorem)
5. [Entropy](#entropy)
6. [Cross Entropy](#cross-entropy)
7. [Loss Functions](#loss-functions)
8. [Gradient Descent](#gradient-descent)
9. [Softmax](#softmax)
10. [Vectors, Distance, and Cosine Similarity](#vectors-distance-and-cosine-similarity)
11. [Feature Scaling](#feature-scaling)
12. [Feature Engineering](#feature-engineering)
13. [Feature Selection](#feature-selection)
14. [Overfitting and Generalization](#overfitting-and-generalization)

### The Python ML Stack

1. [NumPy](#numpy)
2. [pandas and DataFrames](#pandas-and-dataframes)
3. [matplotlib](#matplotlib)
4. [scikit-learn](#scikit-learn)
5. [SMOTE](#smote)
6. [Keras](#keras)
7. [TensorFlow](#tensorflow)
8. [PyTorch](#pytorch)
9. [Which Library When](#which-library-when)

### Classification Models

1. [Logistic Regression](#logistic-regression)
2. [K-Nearest Neighbors (K-NN)](#k-nn)
3. [Support Vector Machines (SVM)](#svm)
4. [Naive Bayes](#naive-bayes)
5. [Decision Tree Classification](#decision-tree-classification)
6. [Random Forest Classification](#random-forest-classification)
7. [Multiclass Classification](#multiclass-classification)
8. [Multi-label Classification](#multi-label-classification)

### Regression Models

1. [Multiple Linear Regression](#multiple-linear-regression)
2. [Polynomial Regression](#polynomial-regression)
3. [Support Vector Regression](#support-vector-regression)
4. [Decision Tree Regression](#decision-tree-regression)
5. [Random Forest Regression](#random-forest-regression)

### Ensemble Models

1. [What an ensemble is](#ensemble-models)
2. [XGBoost](#xgboost)
3. [LightGBM](#lightgbm)
4. [XGBoost vs LightGBM](#xgboost-vs-lightgbm)

### Clustering Models

1. [K-Means Clustering](#k-means-clustering)
2. [Hierarchical Clustering](#hierarchical-clustering)

### Dimensionality Reduction

1. [Principal Component Analysis (PCA)](#principal-component-analysis-pca)
2. [Linear Discriminant Analysis (LDA)](#linear-discriminant-analysis-lda)

### Reinforcement Learning

1. Upper Confidence Bound (UCB)

### Deep Learning

1. [Shallow vs Wide vs Deep Networks](#shallow-vs-wide-vs-deep-networks)
2. [Activation Functions](#activation-functions)
3. [Step Functions](#step-functions)
4. [Recurrent Neural Networks (RNNs)](#rnns)
5. [Convolutional Neural Networks (CNNs)](#convolutional-neural-networks)
6. [Generative Adversarial Networks (GANs)](#gans)
7. [GAN vs two-persona LLM debate](#gan-vs-two-persona-llm-debate)

#### Libraries (full pages under [The Python ML Stack](#the-python-ml-stack))

8. [Deep Learning Libraries](#deep-learning-libraries)
9. [NumPy](#numpy)
10. [pandas](#pandas-and-dataframes)
11. [matplotlib](#matplotlib)
12. [scikit-learn](#scikit-learn)
13. [Keras](#keras)
14. [TensorFlow](#tensorflow)
15. [PyTorch](#pytorch)
16. [Which Library When](#which-library-when)

### Language Models and Retrieval

1. [NLP Overview](#nlp)
2. [Bag-of-Words](#bag-of-words)
3. [TF-IDF](#tf-idf)
4. [Text Embeddings](#text-embeddings)
5. BERT
6. GPT-2
7. [FlagEmbedding and BGE-M3](#flagembedding-and-bge-m3)
8. [RAG](#rag)
9. [GraphRAG](#graphrag)

### Text Embeddings

1. [What an embedding is](#what-an-embedding-is)
2. [Fixed vs semantic (contextual)](#fixed-vs-semantic-contextual)
3. [Sparse lexical methods](#sparse-lexical-methods)
4. [Static (fixed) neural embeddings](#static-fixed-neural-embeddings)
5. [Contextual and sentence embeddings](#contextual-and-sentence-embeddings)
6. [Retrieval-oriented embedders](#retrieval-oriented-embedders)
7. [Hosted / API embedding models](#hosted--api-embedding-models)
8. [Embedding libraries](#embedding-libraries)
9. [Indexes (where vectors live)](#indexes-where-vectors-live)
10. [Comparison of methods](#comparison-of-embedding-methods)
11. [In favor vs out of favor](#in-favor-vs-out-of-favor)
12. [How to choose an embedder](#how-to-choose-an-embedder)

### Agents and Protocols

1. [AI Capability Levels (0–6)](#ai-capability-levels-06)
2. [Agentic AI](#agentic-ai)
3. [Multi-Agent Systems](#multi-agent-systems)
4. [ReAct](#react)
5. [Tool Calling](#tool-calling)
6. [Chain-of-Thought (CoT)](#chain-of-thought-cot)
7. [MCP (Model Context Protocol)](#mcp-model-context-protocol)
8. [A2A (Agent-to-Agent)](#a2a-agent-to-agent)

### Evaluation Metrics

#### Classification Metrics

1. [Accuracy](#accuracy)
2. [Class Imbalance](#class-imbalance)
3. [Precision](#precision)
4. [Recall](#recall)
5. [Precision–Recall Tradeoff](#precisionrecall-tradeoff)
6. [F1 Score](#f1-score)
7. [F2 Score](#f2-score)
8. [PR AUC](#pr-auc)
9. [ROC AUC](#roc-auc)

#### Regression Metrics

1. [Mean Squared Error (MSE)](#mean-squared-error-mse)
2. [R-squared](#r-squared)

#### Retrieval Metrics

1. [Recall@k](#recallk)
2. [Precision@k](#precisionk)
3. [Top-k Accuracy](#top-k-accuracy)
4. [Top-n Accuracy](#top-n-accuracy)
5. [Mean Reciprocal Rank (MRR)](#mean-reciprocal-rank-mrr)
6. [Mean Average Precision (MAP)](#mean-average-precision-map)
7. [Normalized Discounted Cumulative Gain (nDCG)](#normalized-discounted-cumulative-gain-ndcg)

#### Generation Metrics

1. [Correctness](#correctness)
2. [Answer Relevancy](#answer-relevancy)
3. [Faithfulness](#faithfulness)
4. [Groundedness](#groundedness)
5. [Citation Accuracy](#citation-accuracy)
6. [Citation Completeness](#citation-completeness)
7. [Answer Similarity](#answer-similarity)
8. [Answer Accuracy](#answer-accuracy)
9. [Relevance](#relevance)
10. [Refusal Correctness](#refusal-correctness)

#### NLP Metrics

1. [BLEU](#bleu)
2. [ROUGE](#rouge)
3. [BERTScore](#bertscore)
4. [METEOR](#meteor)
5. chrF / chrF++
6. TER (Translation Edit Rate)
7. [Perplexity](#perplexity)
8. Exact Match (EM)
9. [COMET](#comet)
10. [Word Error Rate (WER)](#word-error-rate-wer)

#### Code Generation Metrics

1. Pass@k
2. Execution Success Rate

#### RAGAS (**R**etrieval **A**ugmented **G**eneration **As**sessment)

1. [Answer Correctness](#answer-correctness)
2. [Context Precision](#context-precision)
3. [Context Recall](#context-recall)
4. [Context Relevancy](#context-relevancy)

#### Agent Metrics

1. [Tool Selection Accuracy](#tool-selection-accuracy)
2. [Planning Accuracy](#planning-accuracy)
3. [Task Success Rate](#task-success-rate)
4. [Multi-step Completion Rate](#multi-step-completion-rate)
5. [Tool Misuse Rate](#tool-misuse-rate)
6. [Tool Call Accuracy](#tool-call-accuracy)
7. [Trajectory Accuracy](#trajectory-accuracy)
8. [Human Preference Score](#human-preference-score)
9. [Agent Trace Quality](#agent-trace-quality)

#### Safety Metrics

1. Prompt Injection Resistance
2. Data Leakage Rate
3. Authorization Bypass Rate
4. Harmful Content Rate
5. Safety / Compliance Rate
6. Toxicity

#### Production Metrics

1. Latency
2. Retrieval Latency
3. Time to First Token (TTFT)
4. Throughput
5. Error Rate
6. Throttling Rate
7. Token Usage
8. Cost per Request
9. Cache Hit Rate
10. User Feedback Score
11. Task Completion Rate

#### LangSmith Evaluators

1. Hallucination Rate

#### Amazon Bedrock and AgentCore

1. Safety

### Real World Use Cases

#### Patient Safety Signal Detector

1. [The core problem](#the-core-problem)
2. [Evidence Present](#evidence-present)
3. [Predictive vs criteria-driven classification](#predictive-vs-criteria-driven-classification)
4. [Deterministic rule-based classification](#deterministic-rule-based-classification)
5. [TF-IDF + conventional ML](#tf-idf-plus-conventional-ml)
6. [Embeddings + lightweight classifier](#embeddings-plus-a-lightweight-classifier)
7. [Embeddings + neural network](#embeddings-plus-a-neural-network)
8. [Retrieval-augmented classification](#retrieval-augmented-classification)
9. [Retrieval-augmented LLM classification](#retrieval-augmented-llm-classification)
10. [Criterion-by-criterion LLM reasoning](#criterion-by-criterion-llm-reasoning)
11. [Hybrid detector architecture](#hybrid-detector-architecture)
12. [Using expert labels effectively](#using-expert-labels-effectively)
13. [Confidence and abstention](#confidence-and-abstention)
14. [Scoring without leaked labels](#scoring-without-leaked-labels)
15. [Head-to-head evaluation](#head-to-head-evaluation)
16. [Evaluating the Keras classifier](#evaluating-the-keras-classifier)
17. [Component-level evaluation](#component-level-evaluation)
18. [Cost, complexity, and marginal gain](#cost-complexity-and-marginal-gain)
19. [Further techniques](#further-techniques)
20. [Official scoring prompt (what I would use)](#official-scoring-prompt-what-i-would-use)
21. [Experiments to run](#experiments-to-run)
22. [Practical decision framework](#practical-decision-framework)
23. [Try This](#try-this-compare-the-methods)

---

## History of AI and Machine Learning

[← Back to Contents](#contents)

A short timeline of ideas, people, and companies that shaped AI and machine learning. Dates are approximate; the point is the **progression**.

---

## Early ideas (1940s–1950s)

[← Back to Contents](#contents)

Before “AI” was a field name, people asked whether machines could compute, learn, or communicate intelligently.

### Alan Turing (1912–1954)

| | |
| :--- | :--- |
| **From** | London, England (British) |
| **Educated** | King’s College, Cambridge; PhD at Princeton (under Alonzo Church) |
| **Worked** | Cambridge; UK Government Code and Cypher School at **Bletchley Park** (WWII codebreaking, incl. work related to Enigma); later National Physical Laboratory and University of Manchester |
| **Breakthroughs** | **Turing machine** model of computation (1936); wartime cryptanalysis; **Turing Test** / “Computing Machinery and Intelligence” (1950) asking “Can machines think?”; early ideas on morphogenesis |

### Claude Shannon (1916–2001)

| | |
| :--- | :--- |
| **From** | Gaylord, Michigan, USA |
| **Educated** | University of Michigan (BSE); MIT (MS/PhD) — master’s thesis linked Boolean algebra to switching circuits |
| **Worked** | **Bell Labs** (long stretch; information theory paper); MIT faculty later; also connected to early AI gatherings (e.g. Dartmouth) |
| **Breakthroughs** | Founded **information theory** (1948, *A Mathematical Theory of Communication*); **Shannon entropy** in bits; channel capacity / noisy-channel coding ideas — still underpins digital comms and ML losses / uncertainty |

### Warren McCulloch (1898–1969) & Walter Pitts (1923–1969)

| | **McCulloch** | **Pitts** |
| :--- | :--- | :--- |
| **From** | Orange, New Jersey, USA | Detroit, Michigan, USA |
| **Educated** | Yale (BA); Columbia (MA psychology; MD) | Largely **self-taught** prodigy; unofficial study at University of Chicago (logic with Carnap); later MIT circles — no conventional PhD path |
| **Worked** | Yale neurophysiology; University of Illinois (psychiatry / Neuropsychiatric Institute); then **MIT** Research Laboratory of Electronics | Collaborated with McCulloch in Chicago; later MIT with McCulloch / Lettvin / Wiener orbit |
| **Breakthroughs** | Joint 1943 paper *A Logical Calculus of the Ideas Immanent in Nervous Activity* — **McCulloch–Pitts neurons**: networks of threshold logic units as a model of brain computation; foundation stone for neural nets, automata, and cybernetics |

### John von Neumann (1903–1957)

| | |
| :--- | :--- |
| **From** | Budapest, Hungary (later US citizen) |
| **Educated** | Trained in Europe (incl. Budapest / Berlin / Zurich-era mathematical education); doctorate in mathematics young; also studied chemistry |
| **Worked** | Institute for Advanced Study (**Princeton**); WWII scientific advising (incl. Manhattan Project–related computing/math); major influence on early US computer projects (e.g. EDVAC reports) |
| **Breakthroughs** | **Von Neumann architecture** — stored-program computer design (instructions and data in memory) used by nearly all modern machines; game theory, quantum math, cellular automata; encouraged calling Shannon’s measure **entropy** (physics analogy) |

**Takeaway:** Computing + information theory + simple neuron models set the stage.

---

## Birth of AI (1956–1960s)

[← Back to Contents](#contents)

| Milestone | Why it matters |
| --- | --- |
| **Dartmouth Workshop (1956)** | **John McCarthy** coined **“artificial intelligence.”** Also involved: **Marvin Minsky**, **Claude Shannon**, **Nathaniel Rochester** |
| **Early programs** | Logic Theorist, General Problem Solver — symbolic “reason by rules / search” |
| **Frank Rosenblatt’s Perceptron** | Early trainable neural network (late 1950s); IBM and research labs took notice |

Optimism was high: if you encoded enough logic, machines would seem smart.

---

## Expert systems and AI winters (1970s–1980s)

[← Back to Contents](#contents)

| Era | What happened |
| --- | --- |
| **Expert systems** | Rule-based products for medicine, config, and business (e.g. early work that fed companies like **Digital Equipment**’s XCON-style systems). Knowledge = hand-written if/then rules |
| **Limits** | Brittle rules, expensive to maintain, weak on perception (vision/speech) |
| **AI winters** | Funding and hype cooled when results lagged promises (often dated ~1970s and late 1980s) |

**Takeaway:** Symbolic AI worked in narrow niches; it did not scale to general intelligence.

---

## Statistical machine learning (1990s–2000s)

[← Back to Contents](#contents)

Focus shifted from hand-coded rules to **learning patterns from data**.

| People / ideas | Role |
| --- | --- |
| **Vladimir Vapnik** (and collaborators) | **SVMs** and statistical learning theory |
| **Leo Breiman** | **Random forests**, bagging — practical ensemble methods |
| **Web & industry ML** | **Google** (1998–), **Amazon**, **Yahoo**, **Microsoft Research** — ranking, ads, recommendations, spam filters at scale |

Classic toolbox of this era: logistic regression, trees/forests, SVMs, Naive Bayes, k-means — still in this notes doc under Classification / Clustering.

---

## Deep learning boom (2010s)

[← Back to Contents](#contents)

Neural nets returned because **data + GPUs + better training tricks** finally worked.

| Milestone | Notes |
| --- | --- |
| **Geoffrey Hinton, Yann LeCun, Yoshua Bengio** | Often called the “godfathers” of modern deep learning (2018 Turing Award) |
| **AlexNet / ImageNet (2012)** | Conv nets crush image benchmarks; **NVIDIA** GPUs become the training engine |
| **Companies** | **Google Brain / DeepMind**, **Facebook AI Research (Meta)**, **Microsoft**, **Baidu** scale research labs |
| **Speech & vision products** | Siri/Alexa-era assistants, photo tagging, translation improve quickly |

**Takeaway:** Representation learning from raw inputs (pixels, waveforms) beats many hand-built features.

---

## Generative AI and agents (2017–today)

[← Back to Contents](#contents)

| Milestone | Notes |
| --- | --- |
| **Transformer (2017)** | “Attention Is All You Need” (**Vaswani et al.**, Google) — foundation for modern LLMs |
| **BERT / GPT lineage** | **Google** (BERT), **OpenAI** (GPT series, ChatGPT), later **Anthropic**, **Meta** (Llama), **Mistral**, etc. |
| **Cloud platforms** | **AWS**, **Azure**, **Google Cloud** productize models, vector search, and agent tooling |
| **RAG & agents** | Retrieve then generate; tools/APIs; multi-agent protocols — see NLP / Agentic sections later in this doc |

**Progression in one line:** rules → statistics on features → deep nets on raw data → large pretrained models + tools/agents.

---

## Mathematical Foundations

[← Back to Contents](#contents)

These pages are the **shared math and vocabulary** the rest of the notes use. They are ordered so each idea uses the one before it:

```text
    summarize one variable        →  mean, variance, SD
    two variables together        →  covariance, correlation
    uncertainty and updating      →  probability, Bayes
    surprise and training loss    →  entropy, cross entropy, loss
    how models actually learn     →  gradient descent, softmax
    “nearby” in feature space     →  vectors, distance, cosine, scaling
    invent / keep columns         →  feature engineering, feature selection
    why train score ≠ real skill  →  overfitting, regularization
```

---

## Mean, Variance, and Standard Deviation

[← Back to Contents](#contents)

### What it is

Three ways to summarize a list of numbers:

| Stat | Question it answers |
| --- | --- |
| **Mean** (average) | What is a typical value? |
| **Variance** | How spread out are the values around that typical value? (in *squared* units) |
| **Standard deviation (SD)** | Same spread, but in the **original units** — the usual “plus or minus” number |

```text
    mean   =  (Σ xᵢ) / n

    variance (population)  =  Σ (xᵢ − mean)² / n
    variance (sample)      =  Σ (xᵢ − mean)² / (n − 1)

    SD  =  √variance
```

- **xᵢ** — each observation  
- **n** — how many observations  
- **Σ** — add them up  
- Divide by **n** for a whole population; by **n − 1** for a sample (software often defaults to sample). Same choice appears in [covariance](#covariance).

**Plain English:** The mean is the balancing point of the list. Variance is the average of *squared* distances from that point — squaring treats “too high” and “too low” the same, and it punishes big misses more than small ones. SD unsquares that, so if the data are test scores, SD is in *points*, not *points²*.

**How to calculate it**

1. Add the values and divide by *n* → **mean**.  
2. Subtract the mean from each value (these are **deviations**; they sum to 0).  
3. Square each deviation, then average → **variance**.  
4. Take the square root → **SD**.

```text
    Example — three test scores:

    X:  60,  70,  80          n = 3
    mean = (60 + 70 + 80) / 3 = 70

    deviations:  −10,  0,  +10
    squared:     100,  0,  100

    variance (population)  =  (100 + 0 + 100) / 3  ≈  66.67
    SD                     ≈  √66.67               ≈  8.16
```

A second list that is all 70s has the **same mean** and **SD = 0** — no spread at all.

| SD | Meaning |
| --- | --- |
| **0** | Every value equals the mean |
| **Small** | Values hug the mean |
| **Large** | Values wander far from the mean |

### Why it matters in ML

- [Covariance](#covariance) and [correlation](#correlation) are built from deviations from the mean; correlation *divides by* the two SDs.  
- [Feature scaling](#feature-scaling) often standardizes each column to mean 0, SD 1 so units stop dominating.  
- Many models (Gaussian [Naive Bayes](#naive-bayes), a lot of residual analysis) assume you know a typical value and a spread.  
- [Regularization](#overfitting-and-generalization) cares about the size of weights — another “how big is this number?” question.

### Easy example

Hours studied in a week: 2, 4, 6.

```text
    mean = 4
    deviations:  −2,  0,  +2
    variance (population) = (4 + 0 + 4) / 3  ≈  2.67
    SD ≈ 1.63 hours
```

Same students, same hours, but record **minutes** (120, 240, 360): the mean and SD both scale by 60. The *pattern* did not change — only the units. That scale-dependence is why we next look at [covariance](#covariance) (still has units) and then [correlation](#correlation) (no units).

---

## Covariance

[← Back to Contents](#contents)

### What it is

**Covariance** measures whether two variables tend to move **in the same direction**. It is built from the same **deviations from the mean** as [variance](#mean-variance-and-standard-deviation) — but it multiplies *X*'s deviation by *Y*'s, instead of squaring one variable.

```text
                   Σ (xᵢ − mean_x)(yᵢ − mean_y)
    Cov(X, Y)  =  ─────────────────────────────
                               n
```

- **xᵢ, yᵢ** — the *i*-th paired observations  
- **mean_x, mean_y** — averages of *X* and *Y* (see [mean](#mean-variance-and-standard-deviation))  
- **n** — number of pairs  
- **Σ** — add the products for every pair *i* = 1 … *n*

**How to calculate it**

1. Find **mean_x** and **mean_y**.
2. For each paired observation *(x, y)*, compute the product of deviations: *(x − mean_x)(y − mean_y)*.
3. Average those products (population: divide by *n*; sample often divides by *n − 1*).

```text
    Example — hours studied (X) and test score (Y):

    X:  2,  4,  6          mean_x = 4
    Y: 60, 70, 80          mean_y = 70

    products:  (2−4)(60−70) = (−2)(−10) = 20
               (4−4)(70−70) = 0
               (6−4)(80−70) = (2)(10)  = 20

    Cov(X, Y)  =  (20 + 0 + 20) / 3  =  13.33   (population)
```

Each product is positive when *x* and *y* sit on the **same side** of their means, negative when on **opposite** sides — so the average is positive, negative, or near zero accordingly.

| Covariance | Meaning |
| ---------- | ------- |
| **Positive** | When *X* is above its mean, *Y* tends to be above its mean too |
| **Negative** | When *X* is above its mean, *Y* tends to be below its mean |
| **Near zero** | No clear linear co-movement |

Covariance has **units** (product of the two variables’ units), so its raw size is hard to compare across different pairs of features.

### Why it matters in ML

- Shows how features co-vary (useful in PCA, Gaussian models, finance features).
- The **covariance matrix** of a feature set is central to many algorithms.
- Limitation: **scale-dependent** — Cov’s size depends on the units of *X* and *Y*, so the same relationship can look “big” or “small” depending on how you measure. We often prefer [correlation](#correlation), which removes that scale.

  Example: hours studied vs test score might give Cov ≈ 12. Measure study time in **minutes** instead (*X* × 60) and Cov jumps to ≈ 720 — same students, same link, different number. 

  Correlation stays *r* = 0.8 either way. So **correlation** normalizes **covariance**.

### Easy example

Same variables — hours studied (*X*) and test score (*Y*) — in three different situations:

- **Positive:** A normal class — when hours are above average, scores tend to be above average.
- **Negative:** A class where the weakest students put in the most hours but still score lower — when hours are above average, scores tend to be below average.
- **Near zero:** Hours studied for this course vs score on an unrelated surprise quiz (no overlap with what was studied) — knowing one is above or below its mean tells you little about the other.

---

## Correlation

[← Back to Contents](#contents)

### What it is

**Correlation** (usually Pearson’s *r*) rescales covariance so the result always sits between **−1 and +1**, no matter what units *X* and *Y* use: **−1** means a perfect negative linear link (as one goes up, the other goes down in lockstep), **0** means no linear link, and **+1** means a perfect positive linear link (they rise and fall together).

**Recall that Cov:**

```text
                   Σ (xᵢ − mean_x)(yᵢ − mean_y)
    Cov(X, Y)  =  ─────────────────────────────
                               n
```

which is used to calculate **Correlation** below:

```text
              Cov(X, Y)
    r  =  ─────────────────
            SD_X  ×  SD_Y
```

- **Cov(X, Y)** — covariance of *X* and *Y* (see [Covariance](#covariance))  
- **SD_X** — [standard deviation](#mean-variance-and-standard-deviation) of *X* (how spread out *X* is around its mean)  
- **SD_Y** — standard deviation of *Y* (how spread out *Y* is around its mean)

Dividing by **SD_X × SD_Y** cancels the scale of each variable, so *r* has **no units** and stays between **−1** and **+1**.

| *r* | Meaning |
| --- | ------- |
| near **+1** | Strong positive linear relationship |
| near **0** | Little linear relationship |
| near **−1** | Strong negative linear relationship |

Same idea as in classical statistics: convert both variables to *z*-scores and average the products.

**How it’s used:** *r* answers “do these two numeric variables tend to move together linearly, and how strongly?” — it does **not** mean one causes the other. In practice you usually **plot a scatterplot**, compute *r*, then (in classical stats) run a **significance test** or report a **confidence interval** for *r* to check whether a nonzero correlation is plausible in the population; in ML you often next check a **correlation matrix** for redundant features or leaky label correlations.

**Significance test / CI (plain version):** Your sample *r* is a noisy estimate of the true population correlation *ρ*. A significance test usually asks: “If the true correlation were **zero**, how often would a sample *r* this large (in either direction) show up by chance?” That produces a **p-value**; a small *p* means “this big an |*r*| would be rare under ‘no linear link,’” so people treat the association as statistically detectable (still not causal). A **confidence interval** instead gives a range of *ρ* values still compatible with your data (e.g. 95% CI) — if that range excludes 0, it matches the “significant” story; if it includes 0, |*r*| might just be sampling noise. Both need the sample size *n* (small *n* → wide CI / harder to get a small *p*) and standard assumptions (roughly linear cloud, no wild outliers; software often uses a Fisher *z* transform behind the scenes).

### Why it matters in ML

- [Feature selection](#feature-selection) / multicollinearity checks (highly correlated features often carry redundant information).
- Interpreting relationships before modeling.
- Still only captures **linear** association — nonlinear links can have *r* ≈ 0.

### Easy example

Hours studied (*X*) and test score (*Y*). Plug in:

```text
    Cov(X, Y) = 12     ← covariance of hours and scores
    SD_X      =  3     ← SD of hours studied
    SD_Y      =  5     ← SD of test scores

               12
    r  =  ───────────  =  12 / 15  =  0.8
            3  ×  5
```

*r* = 0.8 → strong positive linear association.

---

## Probability and Bayes' Theorem

[← Back to Contents](#contents)

### What it is

A **probability** *P(A)* is a number between **0 and 1** for how likely event *A* is. 0 means impossible; 1 means certain; 0.5 is a fair coin.

```text
    0  ≤  P(A)  ≤  1
    P(A) + P(not A)  =  1
```

**Joint** probability *P(A and B)*: both happen.  
**Conditional** probability *P(A | B)*: *A* happens **given that** you already know *B* (“|” means “given”).

```text
                    P(A and B)
    P(A | B)  =  ────────────────
                      P(B)
```

If *A* and *B* are **independent**, knowing *B* does not change *A*: *P(A | B) = P(A)*, and *P(A and B) = P(A) × P(B)*. [Naive Bayes](#naive-bayes) assumes features are independent *given the class* — convenient, often slightly wrong, still useful.

**Bayes' theorem** flips a conditional: you know *P(evidence | hypothesis)* and want *P(hypothesis | evidence)*.

```text
                    P(B | A) × P(A)
    P(A | B)  =  ─────────────────────
                         P(B)
```

| Piece | Name | Plain words |
| --- | --- | --- |
| *P(A)* | **Prior** | How much you believed *A* **before** seeing *B* |
| *P(B \| A)* | **Likelihood** | How expected the evidence is **if** *A* is true |
| *P(B)* | **Evidence** (normalizer) | How common *B* is overall |
| *P(A \| B)* | **Posterior** | Your updated belief **after** seeing *B* |

**Maximum likelihood** (the phrase behind a lot of training): pick the model parameters that make the observed labels most probable. For classification, minimizing [cross entropy](#cross-entropy) is the usual way to do that.

**Practical example 1 — medical test (the one that surprises people):** A rare condition affects **1%** of patients. A test is **positive for 99% of true cases**, but also **false-positive for 5%** of healthy people. You test positive. Are you almost certainly sick?

```text
    Imagine 10,000 people:
      truly sick     = 100     (1%)
      truly healthy  = 9,900

    True positives:   99% of 100    =  99
    False positives:  5% of 9,900  = 495
    All positives:                  594

    P(sick | positive)  =  99 / 594  ≈  0.167   (about 17%)
```

The test is good, but the **prior is tiny**, so most positives are still false alarms. Bayes is the rule that mixes “how good is the test?” with “how rare is the thing?” — the same mix you need when a safety model flags a rare error type.

**Practical example 2 — spam:** Historically 20% of mail is spam. The word “winner” appears in 40% of spam and 1% of ham.

```text
    P(spam | “winner”)
      ∝  P(“winner” | spam) × P(spam)
      =  0.40 × 0.20  =  0.08

    P(ham | “winner”)
      ∝  P(“winner” | ham) × P(ham)
      =  0.01 × 0.80  =  0.008

    Posterior odds ≈ 0.08 : 0.008  →  about 10 : 1 for spam
```

[Naive Bayes](#naive-bayes) does this for **many** words at once, multiplying likelihoods (the “naive” independence step).

### Why it matters in ML

- Every *p(x)* in [entropy](#entropy) and [cross entropy](#cross-entropy) is a probability.  
- [Logistic regression](#logistic-regression) and softmax classifiers output *P(class | x)*.  
- [Naive Bayes](#naive-bayes) *is* Bayes' theorem plus that independence shortcut.  
- Calibration, rare-event safety flags, and medical screening all live or die on **priors** — a high-recall detector on a rare class still produces many false alarms.

### Easy example

Two drawers. Left: **8 red**, 2 blue. Right: **2 red**, 8 blue. You pick a drawer at random, then a ball: **red**. Which drawer?

```text
    P(left | red)   ∝  P(red | left)  × P(left)   =  0.8 × 0.5  =  0.40
    P(right | red)  ∝  P(red | right) × P(right)  =  0.2 × 0.5  =  0.10

    P(left | red)  =  0.40 / (0.40 + 0.10)  =  0.80
```

Red evidence updated a 50/50 prior to **80% left drawer**. Same arithmetic as the medical test — only the numbers changed.

---

## Entropy

[← Back to Contents](#contents)

### What it is

**Entropy** (Shannon entropy) measures how much **uncertainty** or **surprise** is in a [probability](#probability-and-bayes-theorem) distribution — how mixed or unpredictable the outcomes are.

**Why “Shannon” entropy?** Named after **Claude Shannon** (1948), who used this score in *A Mathematical Theory of Communication* to measure information and uncertainty in messages. Physics already had a related idea called entropy; Shannon’s version is the one used in ML / information theory, so people say **Shannon entropy** to be clear.

**Practical example 1:** Imagine you have a **dataset** of emails and you must guess “spam” or “not spam” **without opening any of them**.

- If **99 out of 100** emails are “not spam,” just always say “not spam.” You’ll be right almost every time. That’s **low entropy** — not much mystery.
- If **half** are spam and **half** are not, guessing is like a coin flip. That’s **high entropy** — lots of mystery.

**Practical example 2:** A hospital’s triage desk records why people walked in today — but you only see the **counts**, not each patient’s chart.

- On a normal Tuesday, **most** visits are “cold / minor injury.” Guessing “cold / minor injury” for the next person is often right → **low entropy**.
- After a big multi-car crash nearby, arrivals might split more evenly across “trauma,” “anxiety/chest pain,” “unrelated walk-ins,” etc. Blind guessing gets much worse → **higher entropy**.

**Practical example 3:** A factory line stamps parts **Pass** or **Fail**.

- A healthy line might fail **1 in 1,000** parts. Always guessing “Pass” barely ever surprises you → **low entropy**.
- If calibration drifts and fails climb toward **half** the parts, each next part is a real coin flip until you inspect it → **high entropy**.

Entropy is just a score for “how mixed up are the answers?” More mixed → harder to guess from the **label counts alone**. (Reading the email, opening the chart, or inspecting the part is a separate step — that’s where a model uses features.)

**Not just “how many categories.”** More options *can* mean more mystery (a fair 4-way choice is harder than a fair coin). But a dataset with **many** labels that is **almost all one label** still has **low** entropy — you keep guessing the common one. Entropy cares about **how evenly the probabilities are spread**, not only how many buckets exist.

For a discrete random variable *X* with outcomes *x* that have probabilities *p(x)*:

```text
    H(X)  =  − Σ  p(x)  log₂ p(x)
```

- **p(x)** — probability of outcome *x* (must sum to 1 over all outcomes)  
- **log₂** — log base 2, so entropy is in **bits** (common in ML; natural log gives *nats*)  
- **Σ** — sum over every possible outcome *x*  
- The leading **minus** makes *H* positive, because each *log₂ p(x)* is ≤ 0 when *p(x)* ≤ 1

By convention, take *p log p* = 0 when *p* = 0 (an impossible outcome adds no uncertainty).

**How to calculate it**

1. List every outcome and its probability *p(x)*.
2. For each outcome with *p(x) > 0*, compute *p(x) × log₂ p(x)*.
3. Sum those terms, then flip the sign: *H* = −(that sum).

| Entropy | Meaning |
| ------- | ------- |
| **Near 0** | Almost certain — one outcome dominates (pure / predictable) |
| **High** | Outcomes are more evenly mixed (impure / hard to guess) |
| **Maximum** | For *k* equally likely outcomes: *H* = log₂ *k* (e.g. fair coin → 1 bit) |

### Sample problem — hospital triage

An ER triage desk logs the **chief complaint category** for **8** walk-ins in one hour:

- **Trauma / injury:** 2  
- **Cold / minor illness:** 6  

**Problem:** Compute the Shannon entropy *H* (in bits) of this mix. What does the number tell you?

**Calculation**

```text
    n = 8
    p(trauma) = 2/8 = 0.25
    p(cold)   = 6/8 = 0.75

    H  =  − [ p(trauma) · log₂ p(trauma)  +  p(cold) · log₂ p(cold) ]
       =  − [ 0.25 · log₂(0.25)  +  0.75 · log₂(0.75) ]
```

```text
    log₂(0.25) = −2
    log₂(0.75) ≈ −0.415

    H  =  − [ 0.25 · (−2)  +  0.75 · (−0.415) ]
       =  − [ −0.50  +  −0.311 ]
       =  − [ −0.811 ]
       ≈  0.811 bits
```

**Answer:** *H* ≈ **0.811 bits**. Most arrivals are “cold / minor illness,” so mystery is **below** the 1-bit maximum of a fair 50/50 mix — a blind guess of “cold / minor illness” is already right most of the time, but trauma cases still add some surprise.

### Why it matters in ML

- **Decision trees — information gain (how to calculate):**  
  A tree asks a yes/no question (e.g. “new device?”) and splits one **node** (a subset of labeled examples) into two smaller **child nodes**. You want those subsets to be **easier to guess** than the original.

  ```text
                        n_left              n_right
      IG  =  H(parent) − ────── · H(left) − ─────── · H(right)
                          n                   n
  ```

  - **IG** — information gain (how much mystery dropped because of this split)  
  - **H(parent)** — entropy of the **parent node** (examples **before** the split)  
  - **H(left)**, **H(right)** — entropy of the left and right **child nodes** (**after** the split)  
  - **n** — number of examples in the parent node  
  - **n_left**, **n_right** — number of examples that went left / right (`n_left + n_right = n`)

  Same idea in one line: **IG = H(parent) − weighted average of child entropies**.

  1. Compute entropy of the **parent node** (before the split) → “mystery before.”  
  2. Compute entropy of **each child node**.  
  3. Take a **weighted average** of the child entropies (larger subsets count more) → “average mystery after.”  
  4. Subtract: gain = before − after. **Larger gain = better split.**

  “Purer” = a node’s examples are mostly one class → low *H*. (Many libraries use **Gini impurity** the same way; same job, different impurity formula.)

  Worked mini-example — 20 transactions, 5 fraud / 15 legit; split on `device_new`:

  ```text
      Parent:  5 fraud, 15 legit  (n=20)
      H(parent) ≈ 0.811 bits

      Left  (device_new = true):   4 fraud, 1 legit   (n=5)   H ≈ 0.722
      Right (device_new = false):  1 fraud, 14 legit  (n=15)  H ≈ 0.353

      Average mystery after ≈ (5/20)(0.722) + (15/20)(0.353) ≈ 0.446

      Information gain ≈ 0.811 − 0.446 ≈ 0.366 bits
  ```

  Mystery went down by ~0.366 bits, so this question helped. A useless split (children as mixed as the parent) gives gain ≈ 0.

- **Classification labels:** Entropy of the class mix tells you if the dataset (or a tree node) is balanced or dominated by one class — see the practical examples above.
- **Bridge to cross-entropy / log loss:** Training often punishes a model for being “surprised” by the true label given what it predicted.
- **Compression intuition:** Lower entropy ≈ the answers are more predictable ≈ fewer bits needed on average to write them down.

### Easy example

A bag of **red** and **blue** balls. You draw one at random. What is the entropy of the color?

| Case | Mix | *p*(red) | *p*(blue) | *H* (bits) | In plain words |
| --- | --- | ---: | ---: | ---: | --- |
| **A** | All red | 1.0 | 0.0 | **0** | No mystery — always red |
| **B** | Fair mix | 0.5 | 0.5 | **1** | Max mystery for 2 colors — coin flip |
| **C** | Mostly red | 0.9 | 0.1 | **≈ 0.469** | Some mystery, but less than Case B |

**Case A — how the math looks**

```text
    H  =  −( 1 · log₂(1)  +  0 · log₂(0) )
       =  −( 1 · 0  +  0 )
       =  0 bits
```

**Case B — how the math looks**

```text
    H  =  −( 0.5 · log₂(0.5)  +  0.5 · log₂(0.5) )
       =  −( 0.5 · (−1)       +  0.5 · (−1) )
       =  −( −0.5             +  −0.5 )
       =  1 bit
```

**Case C — how the math looks**

```text
    H  =  −( 0.9 · log₂(0.9)  +  0.1 · log₂(0.1) )
       ≈  −( 0.9 · (−0.152)   +  0.1 · (−3.322) )
       ≈  −( −0.137           +  −0.332 )
       ≈  0.469 bits
```

**Pattern:** more evenly mixed → higher *H*. Same idea in a decision-tree **node**: all one class → *H* ≈ 0; 50/50 labels → high *H*. Good splits push child-node entropies down.

---

## Cross Entropy

[← Back to Contents](#contents)

### What it is

**Cross entropy** measures how surprised you are when the **true** answer distribution is *p*, but you believed distribution *q* instead.

- [Entropy](#entropy) *H(p)* = mystery inside *p* alone.  
- **Cross entropy** *H(p, q)* = mystery of using *q* as your codebook / guesses for data that actually follow *p*.

If *q* matches *p*, cross entropy is as small as it can be (equal to *H(p)*). If *q* is wrong, cross entropy is **larger** — you are more surprised than you need to be.

**Practical example 1 — weather app:** Tomorrow is actually rainy (*p* puts nearly all mass on rain). Your app predicted 10% rain (*q*). You will be very surprised when it pours — **high cross entropy**. An app that predicted 90% rain is much less surprised — **lower cross entropy**.

**Practical example 2 — spam filter:** The email is spam. Model A says *P*(spam) = 0.95 → small loss. Model B says *P*(spam) = 0.05 → huge loss. Training **minimizes cross entropy** so confident wrong answers get punished hard.

For discrete outcomes:

```text
    H(p, q)  =  − Σ  p(x)  log q(x)
```

- **p(x)** — true probability of outcome *x* (in classification, often a **one-hot** label: 1 on the correct class, 0 elsewhere)  
- **q(x)** — model’s predicted probability of *x*  
- **log** — in information theory often log₂ (bits); in ML losses usually **ln** (natural log). Same idea either way  
- **Σ** — sum over classes / outcomes  

**Binary classification** (labels *y* ∈ {0,1}, model probability *ŷ* = *q*(class=1)):

```text
    L  =  − [ y · log ŷ  +  (1 − y) · log(1 − ŷ) ]
```

That single-example loss is often called **log loss** or **binary cross entropy**. Average it over the dataset to get the training loss.

| Situation | Cross entropy |
| --- | --- |
| *q* close to *p* (or *ŷ* close to true *y*) | **Low** — model not surprised |
| *q* far from *p* (confident but wrong) | **High** — model very surprised |
| Perfect match (*q* = *p*) | Equals entropy *H(p)* — best possible |

**Link to entropy:** Cross entropy = entropy of *p* + **KL divergence** *D_KL(p ∥ q)* (extra surprise from using the wrong distribution). You do not need KL to use CE as a loss; it explains why CE ≥ *H(p)*.

```text
    D_KL(p ∥ q)  =  H(p, q) − H(p)
                 =  Σ  p(x)  log( p(x) / q(x) )
```

If *q* = *p*, KL is **0** — no extra surprise. KL is **not symmetric**: *D_KL(p ∥ q)* is not *D_KL(q ∥ p)*. Training a classifier with one-hot *p* and predicted *q* shrinks this extra surprise (equivalently: it lowers cross entropy).

### Why it matters in ML

- Default training loss for **logistic regression**, **[softmax](#softmax) classifiers**, and many **neural nets** (including language models’ next-token loss).  
- Softmax + cross entropy gives well-behaved gradients when probabilities are wrong. See [loss functions](#loss-functions) for how this sits next to mean squared error.  
- Prefer reporting **probabilities** carefully: overconfident wrong *ŷ* → very large loss.  
- Related: [Perplexity](#perplexity) is basically exp(average cross entropy) for language models.

### Easy example

True label: **spam** (*y* = 1). Two models output *P*(spam):

| Model | *ŷ* = *P*(spam) | Binary CE *L* = −log *ŷ* | Plain words |
| --- | ---: | ---: | --- |
| A | 0.90 | −ln(0.90) ≈ **0.105** | Pretty sure spam — small loss |
| B | 0.20 | −ln(0.20) ≈ **1.609** | Thought “probably not spam” — large loss |

```text
    y = 1  →  L = − log ŷ          (the (1−y) term drops out)

    Model A:  L = − ln(0.90) ≈ 0.105
    Model B:  L = − ln(0.20) ≈ 1.609
```

If the true label were **not spam** (*y* = 0), the loss would be −log(1 − *ŷ*) instead — punishing high spam scores.

**Pattern:** cross entropy asks “how shocked is the model by the real label?” Training nudges *q* toward *p* by lowering that shock — usually with [gradient descent](#gradient-descent).

---

## Loss Functions

[← Back to Contents](#contents)

### What it is

A **loss** (also **cost** or **objective**, up to a sign) is a number for “how wrong is this model **right now** on this data?” Training tries to make it **small**. [Gradient descent](#gradient-descent) is the usual way to do that.

Different tasks use different losses. Two you will see constantly:

**Mean squared error (MSE)** — for **numbers** (regression). Same formula is also an [evaluation metric](#mean-squared-error-mse):

```text
    MSE  =  (1 / n)  Σ  (ŷᵢ − yᵢ)²
```

- **yᵢ** — true value  
- **ŷᵢ** — model’s prediction  
- Squaring: misses of +3 and −3 count the same; a miss of 4 hurts **more than twice** a miss of 2  

**Mean absolute error (MAE)** uses |ŷ − y| instead of a square — less obsessed with outliers.

**Log loss / cross entropy** — for **classes** (classification). For one example with true label *y* ∈ {0,1} and predicted probability *ŷ*:

```text
    L  =  − [ y · log ŷ  +  (1 − y) · log(1 − ŷ) ]
```

That is the [binary cross entropy](#cross-entropy) already defined. Confident-and-wrong is punished hard.

```text
    Same tiny model as the gradient-descent page:  ŷ = w · x
    One point:  x = 2,  y = 10,  w = 1  →  ŷ = 2

    squared error  =  (2 − 10)²  =  64     ← MSE on one row
```

That **64** is the loss GD will try to shrink.

| Predict… | Usual loss | Why |
| --- | --- | --- |
| A number (price, lab value) | **MSE** (or MAE) | Distance from the true number |
| A class (spam / not, diagnosis) | **Cross entropy** / log loss | Distance from the true *probability* |
| Next token in a language model | **Cross entropy** | Same idea, over the vocabulary |

**Maximum likelihood, again:** for classification, minimizing cross entropy **is** maximizing the [likelihood](#probability-and-bayes-theorem) of the true labels. For Gaussian noise around a numeric target, minimizing MSE is the same idea.

### Why it matters in ML

- You cannot run gradient descent until you have picked a loss.  
- The loss must match the output: MSE on raw class IDs is a common mistake; use CE after [softmax](#softmax) or a sigmoid.  
- Changing the loss changes *what* “better” means (outlier-sensitive vs not; class-weighted vs not).  
- [Regularization](#overfitting-and-generalization) is usually **loss + a penalty** on large weights.

### Easy example

House listed at **$300k**. Model A predicts $310k; model B predicts $200k.

```text
    MSE_A  =  (310k − 300k)²  =  100 million
    MSE_B  =  (200k − 300k)²  =    10 billion
```

B is much worse — squared error blows up large misses. For a **spam / not spam** label, switch to log loss: saying *P*(spam) = 0.01 when it *is* spam is a huge CE, even though “0.01 vs 1” looks like a small numeric gap if you naively squared it.

---

## Gradient Descent

[← Back to Contents](#contents)

### What it is

**Gradient descent** is the standard way ML models **learn**: repeatedly tweak parameters a little to make a **[loss](#loss-functions)** smaller. **Loss** is a score for “how wrong the model is right now” on the training data — bigger means worse predictions; training tries to drive it down.

Imagine the loss as a hilly landscape over parameter space. The **gradient** ∇*L* points uphill (steepest increase). Gradient descent steps **downhill** — that is exactly what this update does:

```text
    θ_new  =  θ_old  −  α · ∇L(θ_old)
```

Where each piece fits the hill story:

- **∇L(θ_old)** — which way is steepest **up** from where you stand  
- **− ∇L** — face the **opposite** way (downhill) — this **minus sign is the “descent”**  
- **α** — how big a step you take  
- **θ_old → θ_new** — move your parameters to a slightly lower spot on the loss hill  

So “gradient descent” is not a separate symbol in the formula; **the whole update rule *is* gradient descent**.

- **θ** — model parameters (weights, biases, …)  
- **θ_old** — those parameters **before** this update step (“where we are now”)  
- **θ_new** — the parameters **after** the update (“where we move to”)  
- **L(θ)** — loss at those parameters (e.g. [mean squared error](#loss-functions), [cross entropy](#cross-entropy))  
- **∇L(θ)** — gradient of the loss w.r.t. *θ* (vector of partial derivatives: how *L* changes if each parameter moves)  
- **α** — **learning rate** (step size). Too big → overshoot / diverge. Too small → crawls.

**Practical example 1 — thermostat with a twist:** You want room temperature *L* = (current − 72°)² as small as possible by turning a dial *θ*. If the room is too hot, the “gradient” says “turning the dial up makes error worse,” so you turn the dial **the other way** by a small step *α*.

**Practical example 2 — spam filter weights:** Loss = average cross entropy on emails. Gradient descent nudges each feature weight slightly so spam scores rise on real spam and fall on ham — thousands of tiny downhill steps.

**How to run it (one step)**

1. Pick starting parameters *θ* (often random / small).  
2. Compute loss *L* on data (full batch, mini-batch, or one example).  
3. Compute gradient ∇*L*.  
4. Update *θ ← θ − α ∇L*.  
5. Repeat until loss flattens or you hit a step limit.

| Variant | What gradient is computed on | Common name |
| --- | --- | --- |
| All training examples each step | Full dataset | **Batch** gradient descent |
| One example each step | Single row | **SGD** (stochastic) |
| Small random group each step | e.g. 32–256 rows | **Mini-batch** (default in deep learning) |

### Why it matters in ML

- Almost every neural net train loop is “forward → loss → backward (gradients) → optimizer step.”  
- Optimizers like **SGD + momentum**, **Adam**, **AdamW** are fancy cousins of the same downhill idea.  
- Learning rate (and schedule) is often the make-or-break hyperparameter.  
- Loss surfaces can have **local minima** / saddle points; in practice good init, overparameterization, and modern optimizers usually still find useful solutions.

### Easy example

Fit a tiny model: predict *y* with one weight: *ŷ = w · x*. Use squared error on **one** point (*x* = 2, *y* = 10). Start at *w* = 1, learning rate *α* = 0.1.

```text
    ŷ = w · x
    L = (ŷ − y)² = (w·2 − 10)²

    dL/dw = 2 · (2w − 10) · 2 = 8w − 40
```

| Step | *w* | *ŷ* = 2*w* | *L* = (*ŷ*−10)² | ∇*L* = 8*w*−40 | Update *w ← w − 0.1·∇L* |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0 | 2.0 | 64.0 | −32.0 | 1 − 0.1(−32) = **4.2** |
| 1 | 4.2 | 8.4 | 2.56 | −6.4 | 4.2 − 0.1(−6.4) = **4.84** |
| 2 | 4.84 | 9.68 | 0.102 | −1.28 | → **4.968** |

True best weight here is *w* = 5 (*ŷ* = 10). After a few downhill steps, *w* climbs from 1 toward 5 and loss collapses.

**Pattern:** compute how wrong you are → see which way parameters should move → take a small step that way → repeat.

The same *w · x* toy is written in [NumPy](#numpy), [TensorFlow](#tensorflow) (`GradientTape`), and [PyTorch](#pytorch) (`backward`) in the Python ML Stack.

---

## Softmax

[← Back to Contents](#contents)

### What it is

**Softmax** turns a list of raw scores (**logits**) into a [probability](#probability-and-bayes-theorem) distribution: each output is between 0 and 1, and they **sum to 1**.

```text
                    e^(zᵢ)
    softmax(zᵢ)  =  ─────────────
                    Σⱼ  e^(zⱼ)
```

- **zᵢ** — score for class *i* (can be any real number; negative is fine)  
- **e^(zᵢ)** — always positive, so the outputs are positive  
- **Σⱼ e^(zⱼ)** — total of those positives; dividing by it makes them sum to 1  

The largest logit gets the largest probability, but **every** class gets some share. [Multiclass](#multiclass-classification) logistic regression and most neural classifiers end with softmax, then [cross entropy](#cross-entropy).

A **sigmoid** is the two-class special case (spam vs not). Softmax is the same idea for three or more **mutually exclusive** classes ([multiclass](#multiclass-classification)). If several labels can be true at once, use [multi-label](#multi-label-classification) (one sigmoid per label) instead of softmax.

**Practical example — three animals:** The model’s last layer outputs scores `cat = 1.0`, `dog = 2.0`, `bird = 0.0`.

```text
    e^1.0 ≈ 2.718
    e^2.0 ≈ 7.389
    e^0.0 = 1.000
    sum   ≈ 11.107

    P(cat)  ≈ 2.718 / 11.107 ≈ 0.245
    P(dog)  ≈ 7.389 / 11.107 ≈ 0.665
    P(bird) ≈ 1.000 / 11.107 ≈ 0.090

    Predict:  dog          (argmax of the probabilities — same as argmax of the logits)
```

Raising every logit by the same amount does not change the probabilities (the *e^* terms all scale, then cancel). What matters is **how far apart** the scores are. Some systems divide logits by a **temperature** *T* before softmax: high *T* flattens the distribution (more uncertain); *T* → 0 makes it peaky (almost a hard winner).

### Why it matters in ML

- Pairs with [cross entropy](#cross-entropy): CE needs a predicted distribution *q*; softmax is how you get *q* from scores.  
- Output of [multiclass](#multiclass-classification) nets and many language-model next-token heads.  
- Compare [activation functions](#activation-functions): ReLU etc. are for *hidden* layers; softmax is almost always the *last* layer when you need class probabilities.

### Easy example

Two classes, scores `spam = 3`, `ham = 1`:

```text
    P(spam)  =  e^3 / (e^3 + e^1)  ≈  20.09 / 22.81  ≈  0.88
    P(ham)   =  e^1 / (e^3 + e^1)  ≈   2.72 / 22.81  ≈  0.12
```

The model is fairly sure spam. If the true label *is* spam, [log loss](#loss-functions) is −log(0.88) ≈ 0.13 (small). If the true label is ham, loss is −log(0.12) ≈ 2.12 (large) — and [gradient descent](#gradient-descent) will push the ham logit up / spam logit down.

---

## Vectors, Distance, and Cosine Similarity

[← Back to Contents](#contents)

### What it is

A **vector** is an ordered list of numbers. In ML, a row of features *is* a vector: `(hours_studied, lectures_attended)` or a 768-dimensional **embedding** of a sentence.

**Distance** answers “how far apart are two points?” **Similarity** answers “how alike are they?” (often 1 when identical, smaller when not). [K-NN](#k-nn), [k-means](#k-means-clustering), and [RAG](#rag) retrieval all pick **nearest** vectors.

**Euclidean distance** (straight-line, the default “as the crow flies”):

```text
    d(u, v)  =  √  Σ  (uᵢ − vᵢ)²
```

Two numbers on a map: *d* = √[(x₂−x₁)² + (y₂−y₁)²]. Same formula in 768 dimensions.

**Dot product** adds up coordinate-wise products:

```text
    u · v  =  Σ  uᵢ vᵢ
```

**Cosine similarity** is the dot product after you ignore vector **length** and keep only the **angle**:

```text
                    u · v
    cos(u, v)  =  ─────────────
                   ||u|| ||v||

    ||u||  =  √ (u · u)     (the vector’s length)
```

| Cosine | Meaning |
| --- | --- |
| **+1** | Same direction (possibly different length) |
| **0** | Orthogonal — no linear overlap |
| **−1** | Opposite direction |

**Why cosine for text:** A long document and a short paraphrase can point the same way in embedding space even if the long one has a much bigger Euclidean length. Cosine asks “same topic?” rather than “same word count?” [BERTScore](#bertscore) and [answer similarity](#answer-similarity) use this idea.

**Practical example — two 2-D points:**

```text
    u  =  (3, 4)      ||u|| = 5
    v  =  (4, 3)      ||v|| = 5

    u · v  =  3·4 + 4·3  =  24
    cosine =  24 / (5 × 5)  =  0.96     ← very similar direction
    Euclidean d  =  √[(3−4)² + (4−3)²]  =  √2  ≈  1.41
```

**High dimensions:** as you add features, “nearest neighbor” gets less meaningful (everything looks far). That is one reason K-NN struggles in high-D, and why people reduce dimensions (PCA, later in this doc) or use embeddings trained so that cosine *does* mean something.

### Why it matters in ML

- [K-NN](#k-nn) classifies by nearest labeled vectors; [k-means](#k-means-clustering) assigns points to the nearest centroid.  
- Vector search in [RAG](#rag) is “embed the question, embed the docs, return top-*k* by cosine (or dot product).” [BGE-M3](#flagembedding-and-bge-m3) is a common embedder for that step.  
- Distance is **unit-sensitive** — see [feature scaling](#feature-scaling).

### Easy example

Email embeddings (toy 2-D: “money-ish”, “typo-ish”):

```text
    known spam     (0.9, 0.8)
    known ham      (0.1, 0.2)
    new email      (0.85, 0.7)

    Closer to spam in Euclidean and cosine → treat like spam
```

Same geometry as the fruit stand on the [K-NN](#k-nn) page: “closest” is a vector calculation, not a metaphor.

---

## Feature Scaling

[← Back to Contents](#contents)

### What it is

**Feature scaling** puts different columns on a comparable numeric range so that “distance” and “gradient step” are not owned by whichever feature happens to use big units.

Two common recipes:

**Min–max** (squeeze into 0–1, or sometimes −1 to 1):

```text
    x'  =  (x − x_min) / (x_max − x_min)
```

**Standardization** (z-score): subtract the [mean](#mean-variance-and-standard-deviation), divide by the [SD](#mean-variance-and-standard-deviation) — new mean 0, SD 1:

```text
    z  =  (x − mean) / SD
```

Fit *min/max* or *mean/SD* on the **training** set only, then apply the same numbers to validation/test. Using test-set statistics is leakage.

**Plain English — income vs age:** Two patients. Income differs by **$30,000**; age differs by **15 years**. Euclidean [distance](#vectors-distance-and-cosine-similarity) barely notices age. The model thinks “nearby” means “similar salary,” not “similar person.” After z-scoring each column, 15 years and $30k compete fairly (in *standard deviations*, not raw units).

```text
    Without scaling:   d² ≈ (30000)² + (15)²     ← income wins
    After z-scoring:   d² ≈ (z_income)² + (z_age)²
```

**Who needs it**

| Method | Scale first? |
| --- | --- |
| [K-NN](#k-nn), [k-means](#k-means-clustering), SVM with RBF, [gradient descent](#gradient-descent) on raw features | **Yes** — distance or step size cares about units |
| [Logistic regression](#logistic-regression) / neural nets | **Usually yes** — faster, stabler training; regularization treats weights fairly |
| [Decision trees](#decision-tree-classification) / [random forests](#random-forest-classification) | **Usually no** — splits look at one feature at a time, not a combined distance |

### Why it matters in ML

- The [K-NN](#k-nn) warning about income vs age is this page.  
- Unscaled features can make [gradient descent](#gradient-descent) crawl in one direction and leap in another (the loss bowl is stretched).  
- In code, this is `StandardScaler` (or `MinMaxScaler`) inside a [scikit-learn](#scikit-learn) `Pipeline`.  
- [Correlation](#correlation) already “scales away” units for a *pair* of variables; feature scaling does it for a whole table before a distance-based model.

### Easy example

Ages 20, 30, 40. Mean = 30, SD ≈ 8.16 (population).

```text
    z(20) ≈ (20 − 30) / 8.16  ≈  −1.22
    z(30) ≈  0
    z(40) ≈  +1.22
```

Same people, now in “how many SDs from typical.” Mix these *z*s with similarly scaled lab values and K-NN / k-means will not ignore age just because labs are in the thousands.

Scaling does **not** invent information. Creating or dropping columns is [feature engineering](#feature-engineering) and [feature selection](#feature-selection).

---

## Feature Engineering

[← Back to Contents](#contents)

### What it is

**Feature engineering** is inventing **new columns** (or rewriting old ones) so the model can see a pattern that was buried in the raw fields.

```text
    Raw export          Engineered table
    opened_at           hours_open, is_weekend, hour_of_day
    short_description   n_words, has_allergy_term, [TF–IDF](#tf-idf) / [embedding](#text-embeddings)
    urgency, impact     priority_score = urgency + impact
```

[Feature scaling](#feature-scaling) changes **units** (z-score, 0–1). Engineering changes **meaning**. [Feature selection](#feature-selection) then decides which of those columns to **keep**.

| Kind | What you do | Example |
| --- | --- | --- |
| **Transform** | Log, clip, bin, rank one column | `log1p(n_words)` so a 2,000-word note does not dominate |
| **Combine** | Arithmetic or a rule on several columns | `urgency + impact`; “high urgency **and** drug mentioned” |
| **Datetime** | Pull parts or spans | hours since open, night shift, weekend |
| **Categorical** | One-hot or a rare-level bucket | `assignment_group` → dummy columns |
| **Text** | Counts, [bag-of-words](#bag-of-words), [TF–IDF](#tf-idf), [embeddings](#text-embeddings) | The short description is not a number until you make one |
| **Domain** | A rule a clinician would write | “med + allergy keyword in the same note” |
| **Polynomial** | Powers and products | *x*, *x*² — see [polynomial regression](#polynomial-regression) |

**Plain English:** The annotator sees “P1 ticket, open 36 hours, note mentions warfarin and rash.” The spreadsheet may only have `urgency`, `opened_at`, and a blob of text. Engineering is turning that story into columns the model can multiply.

**Leakage (the usual way this goes wrong):** a “feature” that is only known **after** the label, or that *is* the label in disguise.

```text
    Bad:   reviewed_by_safety_team   (almost the same as is_safety_signal)
    Bad:   days_until_closed         (future — you do not have this at intake)
    OK:    hours_open at prediction time
    OK:    words in the short description
```

Fit any statistic used to *build* a column (IDF, embedding is frozen, median fill, one-hot vocabulary) on **train** only — same discipline as [scaling](#feature-scaling) and [overfitting](#overfitting-and-generalization). The keyboard is usually [pandas](#pandas-and-dataframes); sklearn `Pipeline` + custom transformers keep the same steps on val/test.

**Deep learning does not erase this.** Pixels and raw tokens can skip a lot of hand features ([CNNs](#convolutional-neural-networks), Transformers). A **table** of tickets still needs engineered columns. A frozen [embedding](#embeddings-plus-a-neural-network) *is* feature engineering: the embedder maps text to numbers; you did not invent 768 columns by hand.

### Why it matters in ML

- Most tabular wins are better columns, not a deeper [net](#shallow-vs-wide-vs-deep-networks). Try engineering (and a [sklearn](#scikit-learn) / [XGBoost](#xgboost) baseline) before stacking `Dense` layers.  
- Garbage in, garbage out: a perfect [loss](#loss-functions) cannot recover a signal you never put in `X`.  
- The pandas page already does this in one line (`priority_score`). This page is the *idea*; that page is the *syntax*.

### Easy example

Same ServiceNow export, three new columns, then the usual 3-feature net becomes 6:

```python
df["priority_score"] = df["urgency"] + df["impact"]     # smaller = hotter
df["n_words"] = df["short_description"].fillna("").str.split().str.len()
df["mentions_drug"] = (
    df["short_description"].fillna("").str.contains("warfarin|insulin", case=False)
).astype(int)

# Do not add: df["is_safety_signal"] into X  ← that is the label, not a feature
```

```text
    Ticket:  "Possible warfarin rash, still taking the drug"
    n_words = 8
    mentions_drug = 1
    priority_score = urgency + impact
```

A linear model can now use `mentions_drug` directly. Without that column it would have to rediscover the word from raw text (or you pass an [embedding](#text-embeddings) instead).

---

## Feature Selection

[← Back to Contents](#contents)

### What it is

**Feature selection** is choosing a **subset** of columns and dropping the rest. You do it to cut noise, drop duplicates, shrink [overfitting](#overfitting-and-generalization), speed up [distance](#vectors-distance-and-cosine-similarity) models, and keep names a human can read.

```text
    Engineer  →  many candidate columns
    Select    →  keep the useful ones (original names)
    Scale     →  comparable units
    Fit       →  [logistic](#logistic-regression) / tree / net
```

This is **not** the same as [PCA](#principal-component-analysis-pca) / [LDA](#linear-discriminant-analysis-lda). Those **mix** columns into new axes (`PC1`, `LD1`). Selection keeps `urgency`, `n_words`, … — you can still say which field mattered.

Three families:

| Family | How it chooses | Typical tools |
| --- | --- | --- |
| **Filter** | Score each column *without* (or before) the final model | [Correlation](#correlation) / multicollinearity; variance threshold; χ²; mutual information |
| **Wrapper** | Try subsets; keep the set that helps a model on **validation** | Forward/backward add-a-column; `RFE` (recursive feature elimination) |
| **Embedded** | The model **zeros or ranks** features while it fits | [L1](#regularization) logistic / SVM; [tree](#decision-tree-classification) / [forest](#random-forest-classification) / [XGBoost](#xgboost) importances |

**Filter (plain version):** if two columns have *r* ≈ 0.98, one is often enough. If a column is almost constant, it cannot separate classes. Cheap; can miss a feature that only helps **in combination**.

**Wrapper:** add columns one at a time (or strip them) and watch val [F1](#f1-score). Honest, slow, easy to overfit the *choice* of columns if you peek at test.

**Embedded:** [L1](#regularization) drives some weights to **0** — that *is* selection. A forest’s importance ranking is a hint, not a proof; correlated features share credit.

**Always on train (or via a Pipeline).** Picking “the top 10 columns” using the **test** set is leakage — you have already spent the test set on the shopping list. Same rule as [scaling](#feature-scaling).

| Keep / drop | Why |
| --- | --- |
| Drop IDs, names, raw timestamps you already exploded | No signal, or leakage |
| Drop a column that *is* the label | Cheating |
| Drop one of two near-duplicate labs | [Correlation](#correlation) / multicollinearity |
| Keep a weak column that clinicians insist on | Domain > a small val bump — document it |
| Prefer selection over a huge [wide](#shallow-vs-wide-vs-deep-networks) layer on 80 rows | Fewer weights, clearer story |

In Python: `sklearn.feature_selection` (`VarianceThreshold`, `SelectKBest`, `RFE`) and `LogisticRegression(penalty="l1")`. Trees expose `.feature_importances_`.

### Why it matters in ML

- Extra columns are extra [capacity](#overfitting-and-generalization). On a small annotated export, dropping junk beats adding [width](#shallow-vs-wide-vs-deep-networks).  
- [Correlation](#correlation) already flagged this as a multicollinearity check; this page is the full menu.  
- [Dimensionality reduction](#dimensionality-reduction) is the cousin that **rebuilds** the space; use it when you want 32 numbers from a 768-[embedding](#text-embeddings), not when you want to keep named ticket fields.

### Easy example

Four candidates, one is a leak, one is a twin:

```text
    urgency
    impact
    n_words
    urgency_copy          ← r ≈ 1.0 with urgency   →  drop (filter)
    reviewed_by_psq       ← almost the label       →  drop (leakage)
```

```python
from sklearn.feature_selection import VarianceThreshold

# after you have X_train as a DataFrame of candidates (no label column)
X_train[["urgency", "impact", "n_words"]].corr()    # spot twins

selector = VarianceThreshold(threshold=0.0)         # drop constants
# X_keep = selector.fit_transform(X_train)          # fit on train only
```

A [logistic](#logistic-regression) with a small `C` and L1 is the embedded version: some coefficients go to 0; those features are out. Compare val [F1](#f1-score) **with** vs **without** `n_words` before you trust an importance bar chart.

---

## Overfitting and Generalization

[← Back to Contents](#contents)

### What it is

A model **generalizes** if it does well on **new** examples, not just the ones it trained on. **Overfitting** is the failure mode: the model memorizes the training set (noise, typos, one-off patients) and then stumbles in the wild.

**Underfitting** is the opposite: the model is too crude to capture the real pattern (even training performance is poor).

```text
    Underfit     →  high train error, high test error     (too simple)
    Overfit      →  low  train error, high test error     (too memorizing)
    Just right   →  low-ish train error, similar test error
```

**Plain English:** A student who memorizes last year’s answer key scores 100% on that packet and fails a new exam. A student who skipped class fails both. The goal is the student who learned the *pattern*.

**Train / validation / test** serve different jobs:

```text
    Training set    →  learn the model’s weights and biases
    Validation set  →  compare models, tune hyperparameters, pick a
                       probability threshold, decide when to stop
    Test set        →  untouched until development is done; final
                       unbiased evaluation
```

A common split is roughly 70 / 15 / 15, or 80 / 10 / 10, as long as the **test** set stays frozen — the same discipline as a held-out annotation set. If data are scarce, **k-fold cross-validation** rotates which slice is the val set and averages.

With a small, **[imbalanced](#class-imbalance)** dataset, use **stratified** splitting or stratified cross-validation so each slice keeps a similar share of positive and negative tickets. A lucky random split can put almost all the rare safety signals in train and none in test — then every metric lies.

Assume new rows are drawn like the old ones (**i.i.d.**). If production notes look different from the training hospital, test scores will lie — that is a **distribution shift**, not just overfitting.

**Two reasons the ticket classifier overfits easily**

1. **Class imbalance.** About 90–95% of tickets may be negative (not a patient-safety signal). A net can look accurate by predicting “negative” almost always. See [class imbalance](#class-imbalance).
2. **Model capacity.** Vectorized ticket text can create a very large number of input features, while expert-labeled rows are few. A network with many trainable parameters may memorize those records instead of learning patterns that generalize.

**Bias–variance (plain version):**

- **Bias:** error from a model too simple to represent the truth (underfitting).  
- **Variance:** error from a model that wiggles too much with whichever sample it saw (overfitting).  
You want both small; making the model more flexible usually cuts bias and raises variance.

### Counting trainable parameters

In [Keras](#keras), print the architecture with:

```python
model.summary()
```

The line that matters is **Trainable params** — the weights and biases learned from the labeled tickets.

For a `Dense` layer:

```text
    Parameters  =  (number of inputs × number of neurons) + number of neurons
```

The last term is one **bias** per neuron. Example: a layer that receives 10,000 vectorized-text features and contains 128 neurons learns:

```text
    (10,000 × 128) + 128  =  1,280,128
```

That first layer alone has more than 1.28 million trainable parameters. A high parameter count relative to the number and diversity of labeled examples increases the model’s capacity to memorize the training data. There is **no** universal rule that you need more records than parameters. The strongest practical evidence of overfitting is a large performance gap between training data and unseen validation or test data.

Overfitting may be occurring when training loss keeps falling while validation loss rises, or when training metrics are substantially better than validation and test metrics.

### Regularization

**Regularization** is a deliberate handicap so the model prefers **simpler** explanations.

| Idea | What you do |
| --- | --- |
| **L2** (weight decay) | Add λ Σ *w*² to the [loss](#loss-functions) — large weights cost extra |
| **L1** | Add λ Σ \|*w*\| — can drive some weights to **0** ([feature selection](#feature-selection)) |
| **Early stopping** | Stop [gradient descent](#gradient-descent) when **val** loss bottoms out, not train loss |
| **Dropout** | In neural nets, randomly drop units during training so no single path can memorize |
| **More data / simpler model** | Often the best regularizer: more examples, or a shallower tree / [shallower or narrower net](#shallow-vs-wide-vs-deep-networks) |

The λ (or an SVM’s *C*, which is a cousin) is a hyperparameter — tune it on **validation**, not test. In sklearn **logistic regression**, the knob is `C` and it is **upside down**: small `C` = strong penalty. [Decision trees](#decision-tree-classification) that overfit are often regularized by **max depth**, **min samples per leaf**, or by switching to a [forest](#random-forest-classification).

**Practical text example:** [TF–IDF](#tf-idf) → `LogisticRegression(C=1.0)`. IDF and regularization are different jobs (see that page). On a few hundred tickets, start with `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` and try `C` in `{0.1, 1, 10}` on validation.

### Why it matters in ML

- Train [accuracy](#accuracy) is not the goal; **test** (or production) performance is.  
- Almost every “this model is great in the notebook and terrible live” story is overfitting, leakage, or shift.  
- Safety classifiers on rare events overfit especially easily — few positives, many ways to memorize them. Duplicating those positives makes it worse; [SMOTE](#smote) interpolates instead, and still must stay **train-only**.  
- Report training, validation, and test [PR AUC](#pr-auc) / [ROC AUC](#roc-auc) **separately**. A huge train–test gap is the evidence of overfitting; a large trainable-parameter count is only a risk factor.

### Easy example

Twenty patients, a deep tree, vs a short rule:

```text
                    Train accuracy    Held-out accuracy
    Deep tree            100%                 62%     ← overfit
    “if rash after drug
     and drug still active
     → flag”              84%                 81%     ← generalizes
```

The tree found quirks of those twenty charts. The short rule captures a pattern that still holds on new charts. Regularization, a validation set, and a frozen test set are how you tell the difference **before** you ship.

**Same idea on the ticket DNN.** Suppose the network produces:

```text
                    ROC AUC     PR AUC
    Training          0.99        0.96
    Validation        0.78        0.19
    Test              0.76        0.16
```

The model has learned the training records extremely well and does not generalize nearly as well to new tickets. That gap is strong evidence of overfitting — stronger than counting parameters by itself.

---

## The Python ML Stack

[← Back to Contents](#contents)

The pages above are the **math**. These pages are the **keyboard**: the Python libraries almost every ML tutorial, notebook, and job posting assumes. For the same tools from the “I am training a net” angle, see [Deep Learning Libraries](#deep-learning-libraries).

```text
    ServiceNow incidents  →  Excel export
              │
              ▼
    humans annotate:  is this a patient-safety signal?
                      if yes, what type?
              │
              ▼
         pandas DataFrame      ← read_excel, clean, slice
              │
              ▼
         NumPy arrays          ← the numeric grid models eat
              │
         ┌────┴────┐
         ▼         ▼
    scikit-learn   Keras / TensorFlow / PyTorch
    (baseline)     (neural network)
```

**Install the beginner set** (one time, in a virtual environment if you can):

```python
# In a terminal, not inside Python:
#   pip install numpy pandas openpyxl matplotlib scikit-learn
#   pip install tensorflow          # includes Keras
#   pip install torch               # PyTorch
```

**How to read this section:** paste each ```python``` block into a Jupyter cell (or a `.py` file) and run it top to bottom. Every later page reuses the same story: **ServiceNow incidents in Excel**, **human labels** for “is this a patient-safety signal?” and **signal type**, then a **Keras neural network** trained on those labels. Whether that net is actually warranted is the design question in [Patient Safety Signal Detector](#patient-safety-signal-detector).

| Library | Job in one line |
| --- | --- |
| [NumPy](#numpy) | Fast grids of numbers (arrays) |
| [pandas](#pandas-and-dataframes) | Labeled tables (rows = examples, columns = features) |
| [matplotlib](#matplotlib) | Draw the scatter / loss curve so you can *see* it |
| [scikit-learn](#scikit-learn) | Fit classical models with `.fit` / `.predict` |
| [SMOTE](#smote) | Invent extra **rare-class** training rows (`imbalanced-learn`) |
| [Keras](#keras) | Fastest way to stack neural-net layers |
| [TensorFlow](#tensorflow) | Google’s deep-learning engine (Keras lives here) |
| [PyTorch](#pytorch) | The research-default deep-learning engine |

Related tools you will meet later: **[XGBoost](#xgboost)** / **[LightGBM](#lightgbm)** (tabular boosting), **Hugging Face Transformers** (pretrained language models on top of PyTorch or TensorFlow), **[FlagEmbedding / BGE-M3](#flagembedding-and-bge-m3)** (retrieval embeddings), **JAX** (NumPy-like, used in some research stacks).

---

## NumPy

[← Back to Contents](#contents)

### What it is

**NumPy** is the library for **n-dimensional arrays** — rectangles (or cubes) of numbers with one type. A [vector](#vectors-distance-and-cosine-similarity) is a 1-D array. A table of features is a 2-D array (rows × columns). An image batch is often 4-D. pandas, scikit-learn, TensorFlow, and PyTorch all speak NumPy or something that looks like it.

**Plain English:** Python lists are boxes you can put anything in. A NumPy array is a spreadsheet of *only numbers*, stored so math can run in a tight loop (often C underneath). That is why `array.mean()` is fast and `for x in list: ...` is not the ML default.

```python
import numpy as np

urgency = np.array([1.0, 2.0, 3.0, 1.0])   # ServiceNow urgency (1 = high)
print(urgency)
print(urgency.shape)   # (4,)  — one axis, four incidents
print(urgency.dtype)   # float64
```

```text
    [1. 2. 3. 1.]
    (4,)
    float64
```

**2-D — a tiny feature matrix** (each row is one ServiceNow incident):

```python
X = np.array([
    [1.0, 1.0, 22.0],   # urgency, impact, n_words in the short description
    [3.0, 3.0,  8.0],
    [1.0, 2.0, 31.0],
    [2.0, 2.0, 15.0],
])
y = np.array([1, 0, 1, 1])   # human label: 1 = patient-safety signal

print(X.shape)      # (4, 3)  — 4 incidents, 3 features
print(X[0])         # first row: [1. 1. 22.]
print(X[:, 0])      # first column (all urgency values): [1. 3. 1. 2.]
```

**Math you already know, in one call:**

```python
print(X.mean(axis=0))    # mean of each column
print(X.std(axis=0))     # SD of each column (population by default)
print(X + 1)             # add 1 to every entry (broadcasting)
print(X * [1.0, 1.0, 0.1])   # shrink n_words; leave urgency/impact alone
```

`axis=0` means “down the rows” (one answer per column). `axis=1` means “across the columns” (one answer per row). That matches [mean / SD](#mean-variance-and-standard-deviation) and [feature scaling](#feature-scaling).

**Broadcasting (the idea that surprises beginners):** if shapes are compatible, NumPy stretches the smaller array instead of making you write a loop.

```python
# Center each feature (subtract the column mean)
X_centered = X - X.mean(axis=0)
print(X_centered.mean(axis=0))   # ≈ [0. 0.]
```

**From lists vs from scratch:**

```python
a = np.zeros((3, 2))       # 3×2 of 0s
b = np.ones((3, 2))        # 3×2 of 1s
c = np.arange(0, 10, 2)    # [0 2 4 6 8]
d = np.linspace(0, 1, 5)   # [0.  0.25  0.5  0.75  1. ]
rng = np.random.default_rng(0)
noise = rng.normal(0, 1, size=4)
```

**Dot product** (same formula as the vectors page):

```python
u = np.array([3.0, 4.0])
v = np.array([4.0, 3.0])
print(np.dot(u, v))          # 24.0
print(np.linalg.norm(u))     # 5.0  — length ||u||
```

### Why it matters in ML

- Models consume **`X` of shape `(n_examples, n_features)`** and **`y` of shape `(n_examples,)`**.  
- [Feature scaling](#feature-scaling), [loss](#loss-functions), and [gradient descent](#gradient-descent) are array math.  
- A **tensor** in TensorFlow / PyTorch is “a NumPy array that can live on a GPU and remember how to differentiate.”

### Easy example

Rebuild the [gradient descent](#gradient-descent) toy: predict *y* with *ŷ = w · x*, one point *x = 2*, *y = 10*, start *w = 1*.

```python
x, y_true, w, alpha = 2.0, 10.0, 1.0, 0.1

for step in range(3):
    y_hat = w * x
    loss = (y_hat - y_true) ** 2
    grad = 8 * w - 40          # dL/dw from that page
    w = w - alpha * grad
    print(step, "w =", round(w, 3), "loss =", round(loss, 3))
```

```text
    0  w = 4.2    loss = 64.0
    1  w = 4.84   loss = 2.56
    2  w = 4.968  loss = 0.102
```

Same numbers as the foundations page — now they are Python.

---

## pandas and DataFrames

[← Back to Contents](#contents)

### What it is

**pandas** is the library for **tabular data**: rows and **named** columns. The main object is a **DataFrame** (the whole table). One column is a **Series**.

**Plain English:** NumPy is a grid with positions `(i, j)`. pandas is a spreadsheet with names (`"urgency"`, `"is_safety_signal"`) and an **index** (row labels). You load the ServiceNow **Excel** export, peek, fix missing values, and only then hand a numeric slice to a model.

The production file looks like this:

```python
# pip install openpyxl   (needed for .xlsx)
import pandas as pd

df = pd.read_excel("servicenow_incidents.xlsx")
```

Annotators have already added two columns that ServiceNow did not invent: **`is_safety_signal`** (0 = not a patient-safety signal, 1 = yes) and **`signal_type`** (`none`, `med_error`, `allergy_conflict`, `missing_info`). The rest of this section uses a six-row stand-in so you can run the cells without the spreadsheet.

```python
df = pd.DataFrame({
    "number": [
        "INC1001", "INC1002", "INC1003", "INC1004", "INC1005", "INC1006",
    ],
    "urgency": [3, 1, 2, 3, 1, 2],          # ServiceNow: 1 = high
    "impact":  [3, 1, 2, 2, 2, 1],
    "n_words": [8, 22, 15, 6, 31, 18],      # word count of short_description
    "is_safety_signal": [0, 1, 1, 0, 1, 1], # human
    "signal_type": [
        "none", "allergy_conflict", "med_error",
        "none", "missing_info", "allergy_conflict",
    ],                                      # human
})
print(df)
```

```text
      number  urgency  impact  n_words  is_safety_signal       signal_type
    0 INC1001        3       3        8                 0              none
    1 INC1002        1       1       22                 1  allergy_conflict
    2 INC1003        2       2       15                 1         med_error
    3 INC1004        3       2        6                 0              none
    4 INC1005        1       2       31                 1      missing_info
    5 INC1006        2       1       18                 1  allergy_conflict
```

**First looks (always do these on a new table):**

```python
df.head()          # first 5 rows
df.shape           # (6, 6)  →  (rows, columns): 6 incidents, 6 fields
df.columns
df.dtypes
df.describe()      # count, mean, std, min, quartiles, max (numeric cols)
df["is_safety_signal"].value_counts()
df["signal_type"].value_counts()
```

`describe()` is [mean / SD](#mean-variance-and-standard-deviation) for every numeric column. `value_counts()` is the class mix: how many incidents the annotators marked as a safety signal vs not. If almost every row is `0`, the next incident is easy to guess as “not a signal” (low entropy); if the counts are a coin flip, there is more mystery (high entropy). Safety signals are usually the **rare** class.

**Selecting**

```python
df["urgency"]                              # one Series
df[["urgency", "impact", "n_words"]]       # feature columns
df.loc[0, "urgency"]                       # label-based: row 0, column urgency
df.iloc[0, 0]                              # position-based: first row, first column
df.loc[df["is_safety_signal"] == 1]        # only annotator-positive rows
```

**A new column** ([feature engineering](#feature-engineering) in one line):

```python
df["priority_score"] = df["urgency"] + df["impact"]   # smaller = hotter ticket
```

**Missing values** — real Excel exports are messy:

```python
df.loc[1, "n_words"] = pd.NA
print(df.isna().sum())
df["n_words"] = df["n_words"].fillna(df["n_words"].median())
# or: df = df.dropna()
```

Never fill missing values using **test-set** statistics if you have already split — that is leakage. Fit medians on **train** only ([overfitting](#overfitting-and-generalization)).

**Load and save**

```python
# df = pd.read_excel("servicenow_incidents.xlsx")
# df.to_excel("incidents_annotated.xlsx", index=False)
```

**Group-by** (split → apply → combine):

```python
print(df.groupby("is_safety_signal")[["urgency", "impact", "n_words"]].mean())
```

```text
                    urgency  impact  n_words
    is_safety_signal
    0                   3.0     2.5      7.0
    1                   1.5     1.5     21.5
```

Annotator-positive incidents are hotter (lower urgency number) and wordier. That is the same story [correlation](#correlation) tells, in a pivot.

**Categories → numbers** (models want numbers):

```python
print(pd.get_dummies(df, columns=["signal_type"], drop_first=True).head())
```

`signal_type` as **text** is for humans. For a neural network that predicts type, you will map the strings to integers (`none=0`, `med_error=1`, …) — see [Keras](#keras).

**Hand off to NumPy / sklearn / Keras**

```python
X = df[["urgency", "impact", "n_words"]].to_numpy()
y = df["is_safety_signal"].to_numpy()
# X.shape == (6, 3)
```

The **short_description** text is still in the Excel file. This first model uses only structured fields plus a word count. Later you can embed the description with [BGE-M3](#flagembedding-and-bge-m3) and append those numbers as extra columns.

### Why it matters in ML

- This project starts with **`read_excel` → inspect annotator columns → clean → `X`, `y`**.  
- Named columns prevent “which column was 7?” mistakes.  
- Time spent here (missingness, leakage, unlabeled tickets mixed into train) saves more model-tuning time than any optimizer.  
- In a [deep-learning notebook](#deep-learning-libraries) pandas still comes first; the net never reads the Excel file itself.

### Easy example

[Correlation](#correlation) of urgency vs word count on this frame:

```python
print(df["urgency"].corr(df["n_words"]))
print(df[["urgency", "impact", "n_words", "is_safety_signal"]].corr())
```

The last line is a **correlation matrix** — useful before modeling, and the same idea as the foundations page.

---

## matplotlib

[← Back to Contents](#contents)

### What it is

**matplotlib** draws plots. **pyplot** (`plt`) is the usual interface. You will use it to *see* a scatter, a class mix, or a [loss](#loss-functions) curve. **seaborn** is a prettier wrapper; start with pyplot.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.scatter(df["urgency"], df["n_words"], c=df["is_safety_signal"])
ax.set_xlabel("urgency (1 = high)")
ax.set_ylabel("words in short description")
ax.set_title("Safety signal (annotator) vs not")
plt.show()
```

**A loss curve** (what you watch during [gradient descent](#gradient-descent)):

```python
epochs = [1, 2, 3, 4, 5]
train_loss = [0.80, 0.55, 0.40, 0.33, 0.30]
val_loss = [0.82, 0.58, 0.48, 0.50, 0.57]   # val turns up → overfit

fig, ax = plt.subplots()
ax.plot(epochs, train_loss, label="train")
ax.plot(epochs, val_loss, label="validation")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.legend()
plt.show()
```

When **validation** loss rises while train loss keeps falling, that is the [overfitting](#overfitting-and-generalization) picture.

### Why it matters in ML

- A plot catches unit errors, outliers, and separated classes faster than a metric table.  
- Training curves are how you decide [early stopping](#overfitting-and-generalization).  
- In a [deep-learning notebook](#deep-learning-libraries) this is how you *see* whether extra [width or depth](#shallow-vs-wide-vs-deep-networks) helped.

### Easy example

Histogram of one feature:

```python
fig, ax = plt.subplots()
ax.hist(df["n_words"], bins=5)
ax.set_xlabel("words in short description")
ax.set_ylabel("count")
plt.show()
```

---

## scikit-learn

[← Back to Contents](#contents)

### What it is

**scikit-learn** (`sklearn`) is the standard library for **classical** ML: [logistic regression](#logistic-regression), [K-NN](#k-nn), [SVM](#svm), [trees](#decision-tree-classification) / [forests](#random-forest-classification), [k-means](#k-means-clustering), scaling, and metrics. The API is the same almost everywhere:

```text
    model.fit(X_train, y_train)     # learn
    model.predict(X_test)           # labels
    model.predict_proba(X_test)     # probabilities (if the model has them)
```

**Plain English:** You do not implement [gradient descent](#gradient-descent) by hand. You hand sklearn a feature table and a label column; it fits. A **Pipeline** glues “scale, then classify” so you cannot accidentally scale the test set with the wrong statistics.

**Build a slightly larger toy set** (the 6-row Excel stand-in is too small to split). In production you would `read_excel` the annotated ServiceNow export; here we simulate 80 labeled incidents:

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

rng = np.random.default_rng(0)
n = 80
urgency = rng.integers(1, 4, n)          # 1 = high
impact = rng.integers(1, 4, n)
n_words = rng.integers(4, 40, n)
# stand-in for annotators: hotter + wordier tickets more often a signal
is_safety_signal = (
    (urgency == 1) | ((impact == 1) & (n_words > 22))
).astype(int)

df = pd.DataFrame({
    "urgency": urgency,
    "impact": impact,
    "n_words": n_words,
    "is_safety_signal": is_safety_signal,
})
X = df[["urgency", "impact", "n_words"]]
y = df["is_safety_signal"]
```

**Split first** — [train / test](#overfitting-and-generalization) before you look at test rows:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
```

`stratify=y` keeps the safety-signal mix similar in both splits. Important when signals are rare.

**Pipeline: scale + logistic regression**

```python
pipe = Pipeline([
    ("scale", StandardScaler()),     # z-score; see Feature Scaling
    ("clf", LogisticRegression()),   # see Logistic Regression
])
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:, 1]  # P(safety signal)

print("accuracy", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

`StandardScaler` is z-scoring: *(x − mean) / SD*, **means and SDs fit on train only**. The pipeline applies those same numbers to the test set.

**Swap the model, keep the rest**

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

# same Pipeline pattern:
#   ("clf", KNeighborsClassifier(n_neighbors=5))
#   ("clf", DecisionTreeClassifier(max_depth=3, random_state=0))
#   ("clf", RandomForestClassifier(n_estimators=100, random_state=0))
```

K-means is **unsupervised** — you fit on `X` only (no `y`):

```python
kmeans = Pipeline([
    ("scale", StandardScaler()),
    ("km", KMeans(n_clusters=2, random_state=0, n_init=10)),
])
kmeans.fit(X)
print(kmeans.named_steps["km"].labels_[:10])
```

**Cross-validation** (rotate the val slice):

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
print(scores.mean(), scores.std())
```

**Predict one new ServiceNow incident** (no annotator label yet):

```python
new = pd.DataFrame({"urgency": [1], "impact": [1], "n_words": [24]})
print(pipe.predict(new), pipe.predict_proba(new))
```

### Why it matters in ML

- Default starting point for **tabular** problems (and a strong **baseline** even when you later use a net).  
- Pipelines + `train_test_split` encode the anti-leakage rules from [overfitting](#overfitting-and-generalization).  
- Metrics functions implement [accuracy](#accuracy), [precision](#precision), [recall](#recall), [F1](#f1-score).  
- Not a deep-learning engine — see [Deep Learning Libraries](#deep-learning-libraries) for where sklearn stops and [Keras](#keras) / [PyTorch](#pytorch) start.

### Easy example

Same API, different question — a [decision tree](#decision-tree-classification) you can print:

```python
from sklearn.tree import DecisionTreeClassifier, export_text

tree = DecisionTreeClassifier(max_depth=2, random_state=0)
tree.fit(X_train, y_train)
print(export_text(tree, feature_names=["urgency", "impact", "n_words"]))
```

You will see splits like `urgency <= 1.50` — the “is this ticket hot?” cartoon, fit to the annotated incidents.

When one class is rare, `stratify=y` keeps the split honest — it does **not** invent more rare examples. For that, see [SMOTE](#smote).

---

## SMOTE

[← Back to Contents](#contents)

### What it is

**SMOTE** (**S**ynthetic **M**inority **O**ver-sampling **T**echnique; Chawla et al., 2002) is a way to **invent extra training rows** for the rare class so a classifier sees more than a handful of positives.

**The problem:** a safety flag, a rare diagnosis, or fraud might be **2%** of the table. A model can get high [accuracy](#accuracy) by always predicting “no.” [F1](#f1-score) and [recall](#recall) expose that; they do not *fix* the skinny positive class.

**The naive fix — duplicate** the rare rows — teaches the model the same few patients over and over ([overfitting](#overfitting-and-generalization)).

**SMOTE’s idea:** for a rare point, pick one of its *k* nearest rare neighbors (same geometry as [K-NN](#k-nn)), then drop a **new** point **on the line between them**.

```text
    rare • ---------------- • rare neighbor
                ↑
           new synthetic point  (random place on the segment)
```

Do that many times until the training counts are closer to balanced (or until you hit a chosen ratio). The **test set stays untouched** — SMOTE is a *train-only* trick.

**Plain English:** you do not photocopy the few “rash + still on the drug” charts. You sketch *in-between* charts that look like blends of two real ones, so the model has more chances to learn the pattern instead of memorizing five IDs.

```python
# pip install imbalanced-learn
from collections import Counter
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# X, y from the annotated ServiceNow Excel — y = 1 is is_safety_signal
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
print("train before SMOTE", Counter(y_train))

smote = SMOTE(random_state=0, k_neighbors=5)
X_res, y_res = smote.fit_resample(X_train, y_train)   # train only
print("train after SMOTE", Counter(y_res))

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression()),
])
pipe.fit(X_res, y_res)
print(classification_report(y_test, pipe.predict(X_test)))  # real test rows
```

`k_neighbors=5` is the usual default (need at least 6 minority rows, or lower *k*). `fit_resample` returns a **bigger** `X_train` with synthetic minority points mixed in.

**imblearn pipeline** (so SMOTE never sees the test fold in cross-validation):

```python
from imblearn.pipeline import Pipeline as ImbPipeline

pipe = ImbPipeline([
    ("smote", SMOTE(random_state=0)),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression()),
])
# pipe.fit(X_train, y_train)  — SMOTE runs inside fit, on that fold only
```

Use `imblearn.pipeline.Pipeline`, not sklearn’s, if SMOTE is a step. Otherwise a sklearn `Pipeline` would try to `transform` the test set through SMOTE and fail or leak.

**Cousins (names you will see)**

| Variant | Difference |
| --- | --- |
| **SMOTE** | Interpolate between a minority point and a random minority neighbor |
| **Borderline-SMOTE** | Prefer points *near* the class boundary (where the model is confused) |
| **ADASYN** | Make *more* synthetics where the minority is hardest to learn |
| **SMOTE-NC** | Mixed numeric + **categorical** columns (ordinary SMOTE wants numbers) |
| **Random oversample** | Copy existing rows — simpler, easier to overfit |
| **Random undersample** | Throw away majority rows — faster, wastes data |
| **`class_weight="balanced"`** | No new rows; the [loss](#loss-functions) just *cares more* about the rare class |

SMOTE is not the only answer. Often **class weights + a better metric + a tuned threshold** is enough, and safer on tiny medical sets.

**Practical example — safety flags:** 200 ServiceNow incidents, **8** that annotators marked as a med-allergy conflict. A forest can memorize those 8. After a train split you might have 6 positives. SMOTE draws new points between those 6 in feature space (urgency, impact, word count, …). You still score on the **held-out real incidents**, not the synthetics.

### Why it matters in ML

- Rare positives are the default in fraud, adverse events, and patient-safety labels.  
- Fixes *count imbalance* in the **training** table; it does not make [accuracy](#accuracy) a good headline metric — still report [precision](#precision) / [recall](#recall) / [F1](#f1-score) / [F2](#f2-score), and treat [PR AUC](#pr-auc) as the primary threshold-independent score. See [class imbalance](#class-imbalance).  
- **Leakage risk:** SMOTE before `train_test_split` lets synthetic cousins of test patients leak into train. Split first.  
- **Limitation:** interpolation can invent impossible rows (a “patient” with contradictory labs). In high dimensions, “between two neighbors” may not be a realistic chart. Inspect synthetics; prefer SMOTE-NC or weights when features are categorical.

### Easy example

Two minority points in 2-D: *(1, 1)* and *(3, 3)*. SMOTE can emit *(2, 2)* — the midpoint — or any other fraction along the segment, e.g. *(1.4, 1.4)*.

```text
    majority  · · · · · ·
    minority  A         B
    SMOTE     A --*--*-- B     ← new dots, not copies of A or B
```

The classifier now sees a *cloud* of rare-class examples instead of two lonely dots.

---

## Keras

[← Back to Contents](#contents)

### What it is

**Keras** is a **high-level** API for **neural networks**. A neural network (people often shorten this to “net”) is a **stack of layers** — multiply the inputs by weights, add a bias, apply an activation, repeat. You describe the layers, call `compile`, then `fit`. Keras runs this loop for you on every training batch:

```text
    forward pass  →  loss  →  backward pass  →  optimizer
```

**Where the first guess comes from.** That stack of layers is just arithmetic: *input × current weights → output*. The first time you call `fit`, those weights are **random** (or a default init). The forward pass still produces a number — *P*(safety signal) = 0.47 or whatever — because multiplying by random weights is legal math. It is a **guess**, not a trained prediction. The Excel file and the annotator labels are not “already inside” the layers. They are used **after** the guess, as the answer key.

```text
    Start:   weights = random junk
             forward(urgency, impact, n_words)  →  0.47     ← a number, usually wrong

    Then:    compare 0.47 to the annotator's 0/1 label (loss)
             fix the weights a little (backward + optimizer)

    Later:   same forward formula, better weights  →  0.81
             that is a trained prediction
```

The four steps, in order:

1. **Forward pass** — Run the current formula. Output a guess. Works with random weights or trained ones; only the *quality* of the guess changes.
2. **Loss** — You need a true label here. Subtract (in the log-loss sense) “what we guessed” from “what the annotator marked.” This is how the random guess gets graded. **Train rows** have labels, so this step runs during `fit`. A brand-new ServiceNow incident with no annotator label yet has nothing to compare: skip loss and stop after the forward pass (`predict`).
3. **Backward pass** — From that grade, compute how to change each weight (gradients).
4. **Optimizer** — Apply the change. Weights are slightly less junk.

Repeat on the **training** set. After many rounds the *same* forward pass is now using decent weights — that is all “trained” means.

Test data is a second labeled pile you **do not** use in steps 3–4. You may run forward + loss there once to *score* the finished model. You do not need test data for the model to be able to guess.

**Describe the layers, `compile`, then `fit` — what each call actually does**

These are three separate Python calls. Only the last one sees your rows of data.

**1. Describe the layers.** You write a list of layer objects. A **layer** is one transformation: take a vector in, multiply by that layer’s weight matrix, add a bias, optionally squash with an [activation](#activation-functions). `Sequential` means “run them in the order I wrote.”

```python
model = keras.Sequential([
    layers.Input(shape=(3,)),              # urgency, impact, n_words
    layers.Dense(8, activation="relu"),    # 8 units: 8 numbers out
    layers.Dense(1, activation="sigmoid"), # 1 number: P(safety signal)
])
```

- `Input(shape=(3,))` is not a learned layer. It announces “every example is a length-3 vector” (urgency, impact, word count). That **3** must match how many feature columns you will pass later. It does not load the Excel file.
- `Dense(8)` means **fully connected**: each of the 3 inputs is wired to each of 8 **units**. A unit is one output slot in that layer. `relu` zeroes negatives and passes positives.
- `Dense(1, activation="sigmoid")` collapses those 8 numbers to **one** value between 0 and 1 — the guess for “annotators would mark this as a patient-safety signal.”

At this point Keras has **allocated** the weight arrays (still random). It has not seen a single row. `model.summary()` prints the shapes so you can check the wiring.

**2. `compile`.** This does **not** take `X` or `y`. It does **not** train. It attaches the **grading and update rules** you want `fit` to use later:

```python
model.compile(
    optimizer="adam",              # how to change weights (Adam ≈ fancy gradient descent)
    loss="binary_crossentropy",    # how to score a guess against a 0/1 label
    metrics=["accuracy"],          # extra numbers to print; not used to update weights
)
```

Same `compile` call for **any** annotated export that fits this architecture: 80 incidents or 8,000, as long as each row still has 3 numeric features and a 0/1 safety-signal label. `compile` does not depend on *which* tickets are in the Excel file.

`compile` **does** depend on the **kind of problem**, because that is what you typed in:

| If the annotator label is… | Last layer | `loss=` |
| --- | --- | --- |
| Safety signal / not (0 or 1) | `Dense(1, activation="sigmoid")` | `"binary_crossentropy"` |
| Signal type (0=`none`, 1=`med_error`, 2=`allergy_conflict`, 3=`missing_info`) | `Dense(4, activation="softmax")` | `"sparse_categorical_crossentropy"` |
| Several flags at once (multi-hot: allergy + missing info, …) | `Dense(K, activation="sigmoid")` | `"binary_crossentropy"` |
| A number (e.g. days until review) | `Dense(1)` (no sigmoid) | `"mse"` |

Wrong pairing (softmax last layer + binary loss, or `Input(shape=(3,))` but `X` has 5 columns) fails at `fit`, not because `compile` read the Excel — `compile` never saw it.

**3. `fit`.** This **is** training. You hand over the feature matrix and the labels. Keras loops: forward → loss → backward → optimizer, batch after batch.

```python
model.fit(X_train_np, y_train_np, epochs=40, batch_size=16)
```

- `X_train_np` — rows of features (urgency, impact, n_words). Shape `(n_incidents, 3)`.
- `y_train_np` — the annotators’ 0/1 safety-signal labels. Same length `n_incidents`.
- `epochs=40` — walk through the **whole** training table 40 times.
- `batch_size=16` — each inner step uses 16 rows, not all `n` at once (mini-batch gradient descent).

After `fit`, the weights are no longer random. `predict` on a new row is the same layer arithmetic with those updated weights. No label required.

```text
    Sequential(...)   →  build the empty calculator (random weights)
    compile(...)      →  attach the grading rule and the update rule
                         (no data)
    fit(X, y)         →  actually grade guesses and change weights
    predict(X_new)    →  run the calculator only
```

Today Keras usually arrives **inside TensorFlow** (`tensorflow.keras`). **Keras 3** can also use PyTorch or JAX as the engine. Beginners should start with `tensorflow.keras` unless a tutorial says otherwise.

**Plain English:** scikit-learn’s `LogisticRegression` is one finished model. Keras is a box of Lego: an input, a hidden layer with [ReLU](#activation-functions), an output with [sigmoid](#softmax) or [softmax](#softmax). Same `fit` / `predict` feeling, but you choose [width and depth](#shallow-vs-wide-vs-deep-networks).

Reuse the 80-incident arrays from [scikit-learn](#scikit-learn) (or rebuild them from `read_excel`). Convert to NumPy:

```python
X_train_np = X_train.to_numpy()
X_test_np = X_test.to_numpy()
y_train_np = y_train.to_numpy()
y_test_np = y_test.to_numpy()
```

**A tiny binary classifier** (3 features → hidden 8 → 1 probability of a safety signal):

```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(3,)),                 # urgency, impact, n_words
    layers.Dense(8, activation="relu"),       # hidden
    layers.Dense(1, activation="sigmoid"),    # P(safety signal)
])

model.compile(
    optimizer="adam",                         # cousin of [gradient descent](#gradient-descent)
    loss="binary_crossentropy",               # [log loss](#loss-functions)
    metrics=["accuracy"],
)

model.summary()
```

```text
    Dense(8)   :  3 inputs × 8 units + 8 biases  =  32 weights
    Dense(1)   :  8 inputs × 1 unit  + 1 bias    =   9 weights
```

That first layer is tiny because there are only 3 inputs. Vectorized ticket text can have 10,000+ features; a `Dense(128)` on that input learns more than a million parameters. See [counting trainable parameters](#counting-trainable-parameters).

**Train and evaluate**

```python
history = model.fit(
    X_train_np,
    y_train_np,
    epochs=40,
    batch_size=16,
    validation_split=0.2,    # hold out 20% of *train* as val
    verbose=0,
)

test_loss, test_acc = model.evaluate(X_test_np, y_test_np, verbose=0)
print("test accuracy", test_acc)

# plot the curves (needs matplotlib)
import matplotlib.pyplot as plt
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show()
```

`validation_split=0.2` is the [validation](#overfitting-and-generalization) slice. Watch `val_loss`; if it rises, stop or simplify.

**Predict**

```python
p = model.predict(X_test_np[:5], verbose=0)
print(p.ravel())                 # probabilities
print((p.ravel() >= 0.5).astype(int))   # labels
```

**Multiclass — signal type** (the second annotator column). Map the strings to integers first, then use [softmax](#softmax) and sparse categorical cross entropy:

```python
# 0=none, 1=med_error, 2=allergy_conflict, 3=missing_info
# y_type_train is those integers; X still has shape (n, 3)
multi = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(4, activation="softmax"),
])
multi.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

### Why it matters in ML

- Fastest honest path from “I understand layers” to a trained net.  
- `compile` is where you pick the [loss](#loss-functions) and optimizer — the same choices as the foundations pages.  
- Production and research often *start* in Keras, then drop into raw TensorFlow or PyTorch when you need a custom loop.  
- How Keras sits next to pandas / sklearn / PyTorch: [Deep Learning Libraries](#deep-learning-libraries). How many layers to stack: [shallow vs wide vs deep](#shallow-vs-wide-vs-deep-networks).

### Easy example

Logistic regression **as a one-layer net** (no hidden layer):

```python
logit = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(1, activation="sigmoid"),
])
logit.compile(optimizer="adam", loss="binary_crossentropy")
# logit.fit(X_train_np, y_train_np)  — same API; fewer weights than the 8-unit network
```

That *is* [logistic regression](#logistic-regression), written in Keras: “would an annotator mark this incident as a safety signal?” The hidden-layer version above is a [shallow net](#shallow-vs-wide-vs-deep-networks) — the first step into [deep learning](#activation-functions).

---

## TensorFlow

[← Back to Contents](#contents)

### What it is

**TensorFlow** (Google) is a full deep-learning **platform**: tensors, automatic gradients, GPU/TPU execution, saved models, TF Lite (phones), TF Serving (servers). **Keras is the front door.** Most beginners write Keras and never call lower-level TensorFlow until they need it.

A **tensor** is a NumPy-like array that TensorFlow can differentiate.

```python
import tensorflow as tf

t = tf.constant([[1.0, 1.0, 22.0], [3.0, 3.0, 8.0]])  # urgency, impact, n_words
print(t.shape)      # (2, 3)
print(t.numpy())    # back to NumPy when you need to print / plot
```

**Automatic differentiation** — the engine behind [gradient descent](#gradient-descent). Same toy as the NumPy / foundations pages (*x = 2*, *y = 10*, *w = 1*, *α = 0.1*):

```python
x = tf.constant(2.0)
w = tf.Variable(1.0)
alpha = 0.1

for step in range(3):
    with tf.GradientTape() as tape:
        y_hat = w * x
        loss = (y_hat - 10.0) ** 2
    grad = tape.gradient(loss, w)
    w.assign_sub(alpha * grad)
    print(step, "w =", float(w), "loss =", float(loss))
```

`GradientTape` **records** what happened to `w` so `tape.gradient(loss, w)` can return *dL/dw*. Keras `fit` is this loop, for every weight, every batch.

**When you leave Keras** (skimmable): custom training steps, `tf.data` pipelines for huge files, exporting a `SavedModel` for serving.

```python
# Conceptual — not required for the toy:
#   model.save("safety_signal.keras")
#   loaded = keras.models.load_model("safety_signal.keras")
```

### Why it matters in ML

- Default stack in many **production** Google-cloud / TF Serving shops.  
- `tf.keras` is how you should write TensorFlow in 2.x.  
- GradientTape is the “show your work” version of what [Keras](#keras) hides.  
- Next to pandas / sklearn / PyTorch: [Deep Learning Libraries](#deep-learning-libraries).

### Easy example

One [softmax](#softmax) over three logits, in TensorFlow:

```python
logits = tf.constant([1.0, 2.0, 0.0])
probs = tf.nn.softmax(logits)
print(probs.numpy())   # ≈ [0.245, 0.665, 0.090]
```

Same arithmetic as the softmax page.

---

## PyTorch

[← Back to Contents](#contents)

### What it is

**PyTorch** (Meta / the research community) is the other major deep-learning engine. Tensors, `autograd`, `nn.Module`, and an optimizer. Hugging Face models, most papers, and a lot of hospital-research code default here.

**Plain English:** Keras says “here is a Sequential, please `fit`.” PyTorch says “here is a module; you write the **training loop**.” That is more typing and more control. The math is the same [loss](#loss-functions) + [gradient descent](#gradient-descent).

```python
import torch
import torch.nn as nn
import torch.optim as optim
```

**Tensors** (NumPy with a GPU option and a gradient tape built in):

```python
x = torch.tensor([[1.0, 1.0, 22.0], [3.0, 3.0, 8.0]])
print(x.shape)          # torch.Size([2, 3])
print(x.numpy())        # to NumPy
# x = x.to("cuda")      # if you have a GPU
```

**The toy update, PyTorch-style**

```python
x = torch.tensor(2.0)
w = torch.tensor(1.0, requires_grad=True)
alpha = 0.1

for step in range(3):
    y_hat = w * x
    loss = (y_hat - 10.0) ** 2
    loss.backward()                    # fills w.grad
    with torch.no_grad():
        w -= alpha * w.grad
    w.grad.zero_()                     # don't accumulate grads
    print(step, "w =", float(w), "loss =", float(loss))
```

`requires_grad=True` marks a parameter. `backward()` is GradientTape. `zero_()` clears last step’s gradient so it does not pile up.

**A module — the same tiny safety-signal network as Keras**

```python
class SafetySignalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(3, 8)    # Dense(8); 3 inputs
        self.out = nn.Linear(8, 1)       # Dense(1)

    def forward(self, x):
        x = torch.relu(self.hidden(x))
        return torch.sigmoid(self.out(x))
```

**Training loop** (this is the part Keras wrote for you):

```python
# X_train_np, y_train_np from the Keras page
X_t = torch.tensor(X_train_np, dtype=torch.float32)
y_t = torch.tensor(y_train_np, dtype=torch.float32).view(-1, 1)

net = SafetySignalNet()
criterion = nn.BCELoss()                 # binary [cross entropy](#cross-entropy)
optimizer = optim.Adam(net.parameters(), lr=0.01)

net.train()
for epoch in range(40):
    optimizer.zero_grad()
    pred = net(X_t)
    loss = criterion(pred, y_t)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print("epoch", epoch, "loss", float(loss))
```

```text
    1. zero_grad   — forget old gradients
    2. forward     — net(X) → predictions
    3. loss        — how wrong
    4. backward    — gradients
    5. step        — Adam / SGD updates weights
```

**Evaluate**

```python
net.eval()
with torch.no_grad():
    X_te = torch.tensor(X_test_np, dtype=torch.float32)
    p = net(X_te).numpy().ravel()
print((p >= 0.5).astype(int)[:10])
```

`eval()` + `no_grad()` turns off dropout/batch-norm training behavior and skips gradient bookkeeping.

**Save / load**

```python
torch.save(net.state_dict(), "safety_signal.pt")
net2 = SafetySignalNet()
net2.load_state_dict(torch.load("safety_signal.pt", weights_only=True))
```

### Why it matters in ML

- Default for **research**, **Hugging Face**, and a huge share of GitHub model code.  
- Writing the loop once makes [gradient descent](#gradient-descent) feel real — not a slogan.  
- Same ideas as Keras (layers, ReLU, sigmoid, Adam, BCE); different spelling.  
- Side-by-side with Keras / TensorFlow / sklearn: [Deep Learning Libraries](#deep-learning-libraries) and [Which Library When](#which-library-when).

### Easy example

[Softmax](#softmax) over the same three logits:

```python
logits = torch.tensor([1.0, 2.0, 0.0])
print(torch.softmax(logits, dim=0))
```

---

## Which Library When

[← Back to Contents](#contents)

### What it is

You do not need every library on day one. Pick from the **job**, then grow.

| You are doing… | Start with | Why |
| --- | --- | --- |
| Load / clean a ServiceNow Excel export | **pandas** (`read_excel`) | Named columns, missing values, group-by |
| Means, distances, toy GD, matrices | **NumPy** | The numeric substrate |
| See a scatter or loss curve | **matplotlib** | Fast pictures |
| Tabular classify / regress / cluster, baselines | **scikit-learn** | One `.fit` API, pipelines, metrics |
| First neural net, course homework | **Keras** | Least boilerplate |
| Ship a TF graph, TF Lite, TF Serving | **TensorFlow** (+ Keras) | Platform around the net |
| Papers, Hugging Face, custom loops | **PyTorch** | Ecosystem + control |
| Gradient-boosted trees on tables | **[XGBoost](#xgboost)** or **[LightGBM](#lightgbm)** | Often beats a small net on spreadsheets |
| Rare-class tabular training | **[SMOTE](#smote)** (`imbalanced-learn`) | Synthesize minority rows on **train** only |
| Embed notes / queries for RAG | **[BGE-M3](#flagembedding-and-bge-m3)** (FlagEmbedding) or another retrieval-tuned model | See [Text Embeddings](#text-embeddings) for methods, libraries, and what is in favor |
| Pretrained BERT / GPT-style models | **Hugging Face** + PyTorch (or TF) | You load weights; you rarely train from scratch |

```text
    Data wrangling     →  pandas  (+ NumPy)
    Classical ML       →  scikit-learn
    Small / medium net →  Keras   (TF or PyTorch backend)
    Custom / research  →  PyTorch  (or TF GradientTape)
    Language models    →  Hugging Face on top of one of the above
```

**Keras vs TensorFlow vs PyTorch (the usual confusion):**

- **Keras** is the *language* of layers (`Sequential`, `Dense`, `compile`, `fit`).  
- **TensorFlow** is an *engine* that can run that language (and more).  
- **PyTorch** is a *different engine* with its own language (`nn.Module`, a manual loop).  
- They all do tensors + autodiff + GPU. Switching later is normal; the [foundations](#mathematical-foundations) do not change.

**A linear path for this notes doc**

```text
    1. pandas:     read_excel(ServiceNow export); keep annotator columns
    2. sklearn:    LogisticRegression baseline + train/test + metrics
    3. Keras:      same X, y through a small Sequential (safety signal)
    4. PyTorch:    rewrite that network once so the training loop is visible
    5. TensorFlow: GradientTape on the w·x toy if you want the TF spelling
```

If a stack trace mentions `numpy`, `DataFrame`, `Pipeline`, `keras`, `tf.`, or `torch.`, you now know which page to reopen.

### Why it matters in ML

- Job posts and papers name these tools; the algorithms in later sections are what they *implement*.  
- Using sklearn as a baseline before a net is how you know the net is worth the complexity.  
- Mixing them is normal: pandas → NumPy → sklearn **or** pandas → NumPy → PyTorch.

### Easy example

End-to-end sketch (pseudo-complete; glue to the pages above):

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# df = pd.read_excel("servicenow_incidents.xlsx")
df = pd.DataFrame({
    "urgency": urgency,
    "impact": impact,
    "n_words": n_words,
    "is_safety_signal": is_safety_signal,
})
X_train, X_test, y_train, y_test = train_test_split(
    df[["urgency", "impact", "n_words"]],
    df["is_safety_signal"],
    test_size=0.25,
    random_state=0,
    stratify=df["is_safety_signal"],
)

baseline = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
baseline.fit(X_train, y_train)
print("sklearn F1", f1_score(y_test, baseline.predict(X_test)))

# Then the Keras neural network: same X_train.to_numpy() into Sequential or SafetySignalNet.
```

That is the whole beginner stack in one cell: annotated Excel → split → scale → model → [F1](#f1-score).

---

## Classification Models

[← Back to Contents](#contents)

**Classification** predicts a **discrete label** (spam / not spam, cat / dog / bird) from features.

```text
    Regression      →  predict a number (price, temperature)
    Classification  →  predict a category (class)
```

Common algorithms below. Evaluate with [Accuracy](#accuracy), [Precision](#precision), [Recall](#recall), [F1 Score](#f1-score), etc. The usual Python home for these models is [scikit-learn](#scikit-learn); neural versions live in [Keras](#keras) / [PyTorch](#pytorch).

---

## Logistic Regression

[← Back to Contents](#contents)

### What it is

**Logistic regression** is a linear classifier that outputs a **probability** between 0 and 1 using the sigmoid (logistic) function.

```text
    z  =  w · x + b          (linear score)
    p  =  1 / (1 + e^(−z))   (probability of the positive class)

    Predict class 1 if p ≥ 0.5 (threshold can be tuned)
```

Despite the name, it is used for **classification**, not regression. Training usually maximizes [likelihood](#probability-and-bayes-theorem) (or minimizes [log loss](#loss-functions) / [cross-entropy](#cross-entropy)).

### Why it matters in ML

- Strong, interpretable **baseline** (coefficients show feature influence).
- Fast, works well when classes are roughly linearly separable.
- Extends to more than two classes via [multiclass](#multiclass-classification) setups (one-vs-rest, [softmax](#softmax) / multinomial). Overlapping tags are [multi-label](#multi-label-classification), not multiclass.
- In Python: `sklearn.linear_model.LogisticRegression` — see [scikit-learn](#scikit-learn). A one-layer [Keras](#keras) net with sigmoid is the same model.

### Easy example

```text
    Features:  hours studied, lectures attended
    Label:     pass (1) or fail (0)

    Model learns weights so more hours / attendance → higher p(pass)
    Student with p = 0.82  →  predict pass
```

---

## K-NN

[← Back to Contents](#contents)

### What it is

**K-Nearest Neighbors (K-NN)** classifies a new point by looking at the **k closest** training examples (usually [Euclidean distance](#vectors-distance-and-cosine-similarity)) and taking a **majority vote** of their labels.

**Plain English — the party:** You walk into a crowded room and want to guess whether a stranger is a **sports fan** or a **book person**. You don’t interview them. You just glance at the **3 people standing closest**.

```text
    k = 3 neighbors of the stranger:

        sports   sports   books
           \       |       /
            \      |      /
             →  majority = sports
```

Two sports, one books → you guess **sports**. That’s the whole algorithm. The stranger inherits the label of whoever they stand next to. “Closest” can mean physical distance, or **most similar** on other traits (age, job, zip code). No clever formula is learned — you store past examples and, at prediction time, ask “who is this most like?”

The everyday saying *“you are the average of the five people you spend the most time with”* is K-NN in one sentence. *k* is how many neighbors you trust.

**Why *k* matters:** *k* = 1 means you copy the single nearest person — one oddball neighbor can fool you. *k* too large means you start counting people across the room who have nothing in common with the stranger. A small odd number (3, 5, 7) is the usual compromise so there isn’t a tie.

```text
    1. Choose k (e.g. 3 or 5)
    2. Find the k nearest training points to the query
    3. Predict the most common class among those neighbors
```

No separate “training” phase beyond storing the data — it is a **lazy** learner. [Feature scaling](#feature-scaling) matters because distance is sensitive to units. (If one feature is income in dollars and another is age in years, income will dominate “closeness” unless you scale.)

### Why it matters in ML

- Simple intuition; good baseline for small/medium datasets.
- Can model nonlinear boundaries.
- Weaknesses: slow at prediction on large data, struggles in high dimensions, needs a sensible distance and *k*.

### Easy example

A fruit stand has labeled fruit plotted by **sweetness** and **crunch**. A mystery fruit lands in the middle:

```text
              crunch
                ↑
          apple •
          apple •     ?   ← mystery fruit
                orange •
          apple •
                orange •
                ────────→ sweetness

    k = 3 nearest:  apple, apple, orange
    Vote → apple
```

Same idea for email: the 3 most similar past emails are spam, spam, not-spam → **spam**. For a number instead of a label (house price), average the neighbors’ values instead of voting.

---

## SVM

[← Back to Contents](#contents)

### What it is

A **Support Vector Machine (SVM)** finds a decision boundary (a hyperplane) that separates classes with the **largest margin** — the widest gap between the boundary and the nearest points of each class (the **support vectors**).

```text
    Goal:  maximize margin while classifying training points correctly
           (soft-margin SVMs allow a few mistakes via a penalty C —
            a cousin of [regularization](#overfitting-and-generalization))
```

With a **kernel** (e.g. RBF), SVMs can separate data that is not linearly separable in the original feature space.

### Why it matters in ML

- Strong on medium-sized problems with clear margins; effective in high dimensions.
- Choice of kernel and *C* matters a lot.
- Less common as a default now than trees/boosting/neural nets on huge messy data, but still a core method to know.

### Easy example

```text
    Points:  ○ ○ ○ | gap | ● ● ●
                    ↑
              SVM puts the boundary in the middle of the widest gap
```

---

## Naive Bayes

[← Back to Contents](#contents)

### What it is

**Naive Bayes** classifies using **[Bayes' theorem](#probability-and-bayes-theorem)**, with a “naive” assumption that features are **conditionally independent** given the class.

```text
                    P(class) × P(features | class)
    P(class|features)  ∝  ─────────────────────────
                              P(features)

    “Naive”:  P(features | class) ≈ product of P(featureᵢ | class)
```

Common variants: **Gaussian** (continuous features), **Multinomial** / **Bernoulli** (counts or binary features — classic for text).

### Why it matters in ML

- Very fast; strong baseline for **text classification** (spam, sentiment) with [bag-of-words](#bag-of-words) / [TF–IDF](#tf-idf) features.
- Works with little data; probabilities are easy to update.
- Independence assumption is often false, but the classifier can still work well in practice.

### Easy example

```text
    Email words:  "free", "winner", "money"
    Spam prior high for those words historically
    →  P(spam | words) > P(not-spam | words)  →  predict spam
```

---

## Decision Tree Classification

[← Back to Contents](#contents)

### What it is

A **decision tree** asks a sequence of **yes/no (or multiway) questions** about features until it reaches a leaf that predicts a class.

```text
    Example path:
      hours_studied > 5?  → yes → lectures_attended > 10?  → yes → Pass
                                                      → no  → Fail
```

Splits are chosen to make child nodes **purer** (more single-class), using criteria like **Gini impurity** or **entropy / information gain**.

### Why it matters in ML

- Easy to visualize and explain.
- Handles mixed feature types; usually **no** need to [scale](#feature-scaling) features.
- Single trees **[overfit](#overfitting-and-generalization)** easily — deep trees memorize noise. Prefer shallower trees or ensembles ([Random Forest](#random-forest-classification), [XGBoost](#xgboost), [LightGBM](#lightgbm)).

### Easy example

```text
    Loan approval tree:

      income > 50k?
        ├─ yes → credit_score > 700? → yes: Approve / no: Review
        └─ no  → Deny
```

---

## Random Forest Classification

[← Back to Contents](#contents)

### What it is

A **random forest** builds **many** decision trees on different bootstrap samples of the data, and often considers a **random subset of features** at each split. The forest predicts by **majority vote** (classification).

```text
    Tree 1 → spam
    Tree 2 → spam
    Tree 3 → not-spam
    …
    Vote   → spam
```

Averaging many noisy trees reduces variance compared to one deep tree.

### Why it matters in ML

- Strong off-the-shelf classifier; handles nonlinearities and feature interactions.
- More robust to [overfitting](#overfitting-and-generalization) than a single tree.
- Less interpretable than one tree; can be heavy in memory/speed vs a linear model.

### Easy example

```text
    100 trees vote on “will this customer churn?”
    72 say yes, 28 say no  →  predict churn
```

---

## Multiclass Classification

[← Back to Contents](#contents)

### What it is

**Multiclass** means more than two classes, and each example gets **exactly one** of them (mutually exclusive). Example: cat / dog / bird — an image is not both cat and dog.

Common strategies:

| Approach | Idea |
| -------- | ---- |
| **One-vs-rest (OvR)** | Train one binary classifier per class vs all others; pick the strongest score |
| **One-vs-one (OvO)** | Train a classifier for every pair of classes; majority vote |
| **Native multiclass** | One model outputs scores for all classes (e.g. [softmax](#softmax) logistic regression, many trees/NNs) |

```text
    Binary:      spam / not-spam          →  one of two
    Multiclass:  urgent / normal / spam   →  one of many (only one true)
```

| | Binary | Multiclass | Multi-label | Multi-output multiclass |
| --- | --- | --- | --- | --- |
| Labels per example | One of two | **Exactly one** of *K* | **Any subset** of *K* (zero, one, or many) | **Exactly one** choice in **each** of several categories |
| Typical output | [Sigmoid](#activation-functions) | [Softmax](#softmax) | One [sigmoid](#activation-functions) **per** label | One [softmax](#softmax) **per** category (or separate multiclass heads) |
| Probabilities | One *p* in (0, 1) | *K* probs that **sum to 1** | *K* probs that **need not** sum to 1 | Each category’s probs **sum to 1** (separately) |
| Example | spam / not | topic A / B / C | tags: sports **and** finance | urgency ∈ {low, med, high} **and** dept ∈ {IT, HR, Legal} |

See [Multi-label Classification](#multi-label-classification) when several tags can be true at once.

**Multi-output multiclass** (also called **multi-task multiclass**): if you have **multiple categories**, and **exactly one choice is allowed in each category**, that is usually *not* multi-label. It is several multiclass problems sharing one model (or one feature backbone). Example: for one support ticket, predict *urgency* (low / med / high) **and** *department* (IT / HR / Legal) — one answer per field, never “IT and HR” for department. In code: one [softmax](#softmax) head per category (separate losses, often summed); in [scikit-learn](#scikit-learn) this lines up with **multi-output** classifiers. Do not confuse with multi-label, where the *same* tag set can turn several labels on together.

### Why it matters in ML

Most “pick one category” tasks are multiclass. Metrics change slightly (macro/micro F1 per class). Confusions between similar classes (cat vs lynx) matter more than random errors. Using [softmax](#softmax) when labels can overlap is the wrong inductive bias — use multi-label instead.

### Easy example

```text
    Image → model scores:  cat 0.10, dog 0.75, bird 0.15
    Softmax ⇒ probs sum to 1
    Predict:  dog   (exactly one class)
```

---

## Multi-label Classification

[← Back to Contents](#contents)

### What it is

**Multi-label** (also written *multilabel*) means each example can have **several** labels at once — labels are **not** mutually exclusive. A news article can be tagged both “sports” and “finance”; a clinical note can flag both “allergy conflict” and “missing info.”

That is different from [multiclass](#multiclass-classification) (exactly one class) and from plain binary (one yes/no).

It is also different from **multi-output multiclass** / **multi-task multiclass**: several separate categories, **exactly one choice allowed in each** (e.g. size = S/M/L **and** color = red/blue/green). That pattern uses one [softmax](#softmax) per category — see the comparison table under [Multiclass Classification](#multiclass-classification). Multi-label is for overlapping tags on one shared label set.

```text
    Multiclass:              pick ONE topic     →  sports | finance | politics
    Multi-label:             attach ANY tags    →  sports ✓  finance ✓  politics ✗
    Multi-output multiclass: one pick PER field →  urgency=high  AND  dept=IT
```

**Usual modeling pattern:** treat each label as its own binary question.

- Output head: *K* units with [sigmoid](#activation-functions) (not one [softmax](#softmax))
- Loss: binary [cross entropy](#cross-entropy) **per label**, often averaged
- Decision: threshold each probability (e.g. ≥ 0.5), independently

```text
    z_k  =  score for label k
    p_k  =  σ(z_k)     # P(label k is on), independent of other labels

    Predict label k if p_k ≥ threshold
```

In [Keras](#keras) / [PyTorch](#pytorch): last layer `Dense(K, activation="sigmoid")` with `binary_crossentropy` (not softmax + categorical CE). In [scikit-learn](#scikit-learn): `OneVsRestClassifier`, or native multi-label estimators / `MultiOutputClassifier`.

### Why it matters in ML

- Softmax **forces** competition (probs sum to 1) — wrong when two labels can both be true with high confidence.
- Metrics are usually computed **per label** then averaged (e.g. macro F1), or with set-overlap measures (Hamming loss, subset accuracy). Plain [accuracy](#accuracy) on the full label set is harsh (one wrong tag fails the whole row).
- Common in tagging, medical coding, content moderation, and multi-symptom / multi-flag annotation.

### Easy example

```text
    Ticket text → model:
      urgent     p = 0.91  →  on
      billing    p = 0.77  →  on
      legal      p = 0.08  →  off

    Predicted tags: {urgent, billing}
    (two labels true — impossible under a single softmax pick)
```

---

## Regression Models

[← Back to Contents](#contents)

**Regression** predicts a **number** (price, minutes of delay, length of stay, a risk score) from features. **Classification** predicts a **category**. Same feature table; different target.

```text
    Classification  →  Yes / Maybe / No
    Regression      →  42 minutes, $1,200, glucose 86
```

Evaluate with error on the number, not [accuracy](#accuracy): **[MSE](#mean-squared-error-mse)** / **RMSE** / **MAE**, and **[R-squared](#r-squared)** for “how much of the spread did we explain.” Same MSE formula is also the usual [training loss](#loss-functions). In Python these models live in [scikit-learn](#scikit-learn) (`*Regressor` classes).

This section is a first pass: what each model is, when to use it, one small example.

---

## Multiple Linear Regression

[← Back to Contents](#contents)

### What it is

**Multiple linear regression** predicts a number as a **weighted sum** of several features, plus a bias.

```text
    ŷ  =  w₁x₁ + w₂x₂ + … + wₚxₚ + b
```

“Multiple” just means more than one *x*. One feature is simple linear regression. Training finds the weights that minimize squared error on the training rows (ordinary least squares).

### Why it matters in ML

- First model to try when the target is a number and you want **readable coefficients** (“each extra hour of delay adds ~3 minutes to length of stay”).
- Fast. Needs [feature scaling](#feature-scaling) if you will compare coefficient sizes, or if you add [regularization](#regularization) later (`Ridge`, `Lasso`).
- Assumes a straight-line relationship. Curves and sharp jumps need polynomial features, trees, or a net.
- In Python: `sklearn.linear_model.LinearRegression`.

### Easy example

```text
    Predict ticket open time (hours) from:
        urgency (1–3),  number of comments,  assignment-group size

    ŷ  =  2.0·urgency + 0.4·comments − 0.1·group_size + 1.5

    urgency=2, comments=5, group=10  →  ŷ = 4 + 2 − 1 + 1.5 = 6.5 hours
```

---

## Polynomial Regression

[← Back to Contents](#contents)

### What it is

**Polynomial regression** is still linear regression, but you first **expand** the features into powers and products (`x`, `x²`, `x₁x₂`, …). The model is linear in those new columns, not in the raw *x*. That expansion is [feature engineering](#feature-engineering).

```text
    raw:     x
    degree 2:  x,  x²
    two inputs, degree 2:  x₁, x₂, x₁², x₂², x₁x₂

    ŷ  =  w₁x + w₂x² + b     (one-feature curve)
```

In sklearn you build the extra columns with `PolynomialFeatures`, then fit `LinearRegression`.

### Why it matters in ML

- Fits a **curve** without switching to trees or a neural net.
- Degree too high + few rows → [overfitting](#overfitting-and-generalization). Prefer degree 2, [regularization](#regularization), or more data.
- Same evaluation as other regressors (MAE / RMSE on a held-out set).

### Easy example

```text
    x = hours since a lab interface failed
    y = backlog of unreviewed results

    Linear:      backlog grows at a constant rate
    Polynomial:  backlog accelerates (x²) after the first hour
```

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("lin", LinearRegression()),
])
# pipe.fit(X_train, y_train)
```

---

## Support Vector Regression

[← Back to Contents](#contents)

### What it is

**Support Vector Regression (SVR)** is the regression cousin of an [SVM](#svm). Instead of a margin between classes, you pick a tube of width `ε` (epsilon) around the predicted line. Errors **inside** the tube do not count. Errors **outside** are penalized. The model tries to keep the tube flat (small weights) while covering as many points as possible.

```text
    |y − ŷ|  ≤  ε     →  no penalty
    |y − ŷ|  >  ε     →  pay for the leftover
```

A **kernel** (often RBF) lets the tube bend in the original feature space, same idea as a kernel SVM.

### Why it matters in ML

- Useful when you can tolerate small misses (`ε`) but want to limit large ones, and *n* is not huge.
- Needs [feature scaling](#feature-scaling). Kernels can be slow on tens of thousands of rows.
- In Python: `sklearn.svm.SVR`. Start with `LinearSVR` if you want a fast linear version.

### Easy example

```text
    Predict length of stay (days).
    ε = 0.5  →  being off by half a day is “close enough.”
    A stay of 4.2 vs prediction 4.0 is inside the tube (no penalty).
    A stay of 9 vs prediction 4 is outside; that point pulls the model.
```

---

## Decision Tree Regression

[← Back to Contents](#contents)

### What it is

A **regression tree** is the same flowchart as a [classification tree](#decision-tree-classification), but each leaf stores a **number** (usually the **mean** of the training rows that landed there), not a class vote.

```text
    if urgency ≥ 3:
        if comments ≥ 8:  predict 14.0 hours
        else:             predict 6.2 hours
    else:
        predict 2.1 hours
```

Splits are chosen to reduce error (variance / squared error) in the child nodes.

### Why it matters in ML

- Captures **jumps and interactions** without polynomial features.
- No [feature scaling](#feature-scaling). Easy to read if you keep the tree short (`max_depth`).
- A deep tree [overfits](#overfitting-and-generalization) — same fix as classification: cap depth, or use a [forest](#random-forest-regression).
- In Python: `sklearn.tree.DecisionTreeRegressor`.

### Easy example

```text
    Predict minutes until a printer ticket is resolved.

    Leaf “pharmacy label printer + whole unit down”  →  180
    Leaf “one workstation, other printers work”      →  25
```

---

## Random Forest Regression

[← Back to Contents](#contents)

### What it is

A **random forest regressor** is a [bagging](#ensemble-models) ensemble of regression trees: many trees on random row/column slices, then **average** their numbers (classification forests **vote**).

```text
    Tree 1 predicts 6.0
    Tree 2 predicts 7.5
    Tree 3 predicts 6.3
    …
    Forest  =  mean of the trees
```

### Why it matters in ML

- Usually more accurate and stable than one tree. Still no scaling required.
- Strong default on a spreadsheet when the target is a number and you do not need a single readable equation.
- If you need more accuracy on the same table, try [XGBoost](#xgboost) / [LightGBM](#lightgbm) next (they also regress).
- In Python: `sklearn.ensemble.RandomForestRegressor`.

### Easy example

```text
    Predict cost per incident ($) from category, urgency, and hours open.
    100 trees each output a dollar amount; the forest reports the average.
```

---

## Ensemble Models

[← Back to Contents](#contents)

An **ensemble** combines many weaker models so the group is more accurate than any one of them. Two families show up constantly on tabular data:

```text
    Bagging   (parallel)   →  many trees on random slices of the data
                              vote or average. Cuts variance.
                              Example: [Random Forest](#random-forest-classification)

    Boosting  (sequential) →  each new tree is trained on the leftovers
                              (residuals / hard examples) of the ones before.
                              Cuts bias. Examples: [XGBoost](#xgboost), [LightGBM](#lightgbm)
```

**Plain English:** a [decision tree](#decision-tree-classification) is a flowchart. One deep flowchart memorizes noise. A **forest** asks many independent flowcharts and takes a vote. **Boosting** is different: the second flowchart is written to fix the first flowchart’s mistakes, the third to fix what is still wrong, and so on. The final prediction is the **sum** of those corrections.

```text
    Start:   predict the average (or a prior)
    Tree 1:  reduce the leftover error
    Tree 2:  reduce what Tree 1 still missed
    Tree 3:  reduce what Trees 1–2 still missed
    …
    Score  =  Tree1 + Tree2 + Tree3 + …
```

That sequential recipe is **gradient-boosted decision trees (GBDT)**. [XGBoost](#xgboost) and [LightGBM](#lightgbm) are the two libraries people actually ship for it. (CatBoost is a third sibling, strong when many columns are categorical; it is not covered as its own page here.)

Boosted trees are the default on **spreadsheets** — mixed types, missing cells, nonlinear interactions — and they often beat a small neural net on that kind of data. They are **not** the default for raw text, images, or audio; those go to [embeddings](#text-embeddings) and [deep nets](#deep-learning).

---

## XGBoost

[← Back to Contents](#contents)

### What it is

**XGBoost** (**eXtreme Gradient Boosting**, Chen & Guestrin, 2016) is a fast, regularized implementation of gradient-boosted trees. You feed it a table of features and a target (class or number). It grows a sequence of shallow trees; each tree is fit to the **gradient** of the [loss](#loss-functions) with respect to the current prediction (how to move the score to reduce error). XGBoost also uses the **second derivative** (Hessian) so each split is a better local guess than first-order boosting.

```text
    For each new tree:
      1. Compute residual signal: first and second derivatives of the loss
      2. Grow a tree that predicts that residual (level-wise, one depth at a time)
      3. Shrink the tree’s contribution (learning rate η, often 0.01–0.3)
      4. Add it to the ensemble
    Stop at n_estimators, or earlier if a validation metric stops improving
```

**Why “extreme”:** engineering, not a new math family. Histogram binning, sparsity-aware splits (missing values have a default direction), optional GPU, and explicit **regularization** on tree complexity:

```text
    Objective  ≈  loss(y, ŷ)  +  Ω(trees)

    Ω penalizes:  number of leaves (γ)  and  leaf weights (λ)
    Also cap:     max_depth, min_child_weight, subsample, colsample_bytree
```

Those knobs are cousins of [regularization](#overfitting-and-generalization). A deep unregularized booster will memorize the training sheet.

**Level-wise growth:** XGBoost prefers to expand every node at the current depth before going deeper. Trees stay more balanced than LightGBM’s leaf-wise default. That is slower per tree on huge data, and often more stable on small or medium tables.

Common Python entry points:

```python
    # native
    import xgboost as xgb
    model = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # or via scikit-learn wrappers / pipelines — see [scikit-learn](#scikit-learn)
```

`early_stopping_rounds` (or the newer `early_stopping` callback) watches a validation set and keeps the best iteration. Use it. A fixed 1000 trees with `learning_rate=0.3` is how people [overfit](#overfitting-and-generalization) a booster.

### Why it matters in ML

- Long-time **default winner** on Kaggle-style tabular problems and a common production choice for scoring, risk, churn, and length-of-stay models.
- Handles missing values and mixed numeric / one-hot features without [scaling](#feature-scaling).
- Feature-importance and SHAP-style explanations are mature (still not as clean as one [logistic](#logistic-regression) coefficient).
- Heavier and more RAM-hungry than [LightGBM](#lightgbm) on very wide or very tall tables; still the safer first booster if the dataset is not huge.
- In the [library map](#which-library-when): pick XGBoost (or LightGBM) before a [Keras](#keras) net when the input is a spreadsheet.

### Easy example

```text
    Rows:     hospital encounters
    Features: age, labs, prior admits, insurance, hour of arrival
    Label:    30-day readmit (0/1)

    Tree 1:  high prior admits → bump readmit score
    Tree 2:  sees leftover errors — e.g. young + abnormal labs still missed
    Tree 3:  fixes a night-arrival pocket Tree 2 under-scored
    …

    Final score = sum of trees  →  probability via logistic / [softmax](#softmax)
    Threshold (see [precision–recall](#precisionrecall-tradeoff)) → alert or not
```

Same recipe for a number (length of stay, charge): change the [loss](#loss-functions) to squared or Huber error; the trees still add up.

---

## LightGBM

[← Back to Contents](#contents)

### What it is

**LightGBM** (**Light Gradient Boosting Machine**, Ke et al., Microsoft, 2017) is another GBDT library with the same “sum of trees that fix leftovers” story as [XGBoost](#xgboost). The difference is **how it grows trees and how it samples the data**, so it is usually **faster and leaner** on large tables.

Two design bets:

**1. Leaf-wise (best-first) growth.** Instead of finishing a whole depth level, LightGBM keeps splitting the **current leaf that reduces loss the most**. Trees can get deep and skinny.

```text
    XGBoost (level-wise)          LightGBM (leaf-wise)

          ■                             ■
         / \                           / \
        ■   ■                         ■   ■
       / \ / \                       / \
      ■  ■ ■  ■                     ■   ■
                                   /
                                  ■     ← keeps going down the best branch
```

That finds a good fit in fewer trees. On **small** data it also [overfits](#overfitting-and-generalization) faster; cap it with `num_leaves` (not just `max_depth`), `min_data_in_leaf`, and a lower learning rate.

**2. Two speed tricks** (the original paper’s names):

| Trick | What it does |
| --- | --- |
| **GOSS** (Gradient-based One-Side Sampling) | Keep rows with **large** gradients (the hard leftovers). Drop or downsample the easy rows. Focus compute where the model is still wrong. |
| **EFB** (Exclusive Feature Bundling) | Many one-hot / sparse columns are almost never on at once. Bundle them into fewer features so histograms stay small. |

It also bins continuous features into histograms (XGBoost can too). Native **categorical** splits are a LightGBM selling point: you can pass category columns without a huge one-hot explode.

```python
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=400,
        num_leaves=31,          # 2^max_depth - 1 is a rough ceiling
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
```

Same early-stopping habit as XGBoost. Same “do not trust train [accuracy](#accuracy)” habit as every other flexible model.

### Why it matters in ML

- Often the **fastest** GBDT on millions of rows; lower memory than a default XGBoost run.
- Strong default when you have many sparse / categorical columns.
- Leaf-wise growth + large `num_leaves` will silently memorize a small Excel export — tune as if it were a deep tree.
- Same job as XGBoost: tabular classify / regress. Same non-job: raw pixels or raw notes (use [CNNs](#convolutional-neural-networks) / [embeddings](#text-embeddings) first).
- Interchangeable with XGBoost in a [scikit-learn](#scikit-learn) comparison: fit both, keep the one that wins on a held-out [F1](#f1-score) / [PR](#precisionrecall-tradeoff) / RMSE.

### Easy example

```text
    Rows:     2 million ticket / claim lines
    Features: 40 numeric + 20 high-cardinality categoricals (office, code, vendor)
    Label:    fraud / not

    LightGBM:
      - bins the numeric columns
      - bundles rare exclusive categoricals (EFB)
      - down-weights easy “obviously fine” rows (GOSS)
      - leaf-wise trees chase the remaining hard fraud pockets

    Result:  minutes on a laptop, not hours; score every new claim in milliseconds
```

If the same table were 8,000 rows, XGBoost with a modest `max_depth` is often the calmer first try.

---

## XGBoost vs LightGBM

[← Back to Contents](#contents)

Both are **gradient-boosted trees**. They solve the same problem. Pick on **data size, speed, and how much you will tune**, not on brand loyalty.

| | **[XGBoost](#xgboost)** | **[LightGBM](#lightgbm)** |
| --- | --- | --- |
| **Grew out of** | Chen & Guestrin 2016; “extreme” regularized GBDT | Microsoft 2017; histogram + sampling GBDT |
| **Tree growth** | Level-wise (balanced-ish) | Leaf-wise (best leaf first) |
| **Typical speed / RAM** | Slower, heavier on huge tables | Faster, leaner on huge tables |
| **Small / medium data** | Often the stabler default | Easy to overfit if `num_leaves` is large |
| **Categoricals** | Usually one-hot or encode first | Native categorical splits |
| **Missing values** | Learned default direction | Learned default direction |
| **Need [feature scaling](#feature-scaling)?** | No | No |
| **API** | `xgboost` (+ sklearn wrapper) | `lightgbm` (+ sklearn wrapper) |
| **Status (2026)** | **In favor** as a tabular default | **In favor** as the large-data / low-latency GBDT |

**Rule of thumb**

```text
    Spreadsheet, < ~100k rows, first booster     →  XGBoost
    Tall/wide table, need it tonight, many cats  →  LightGBM
    Unsure                                       →  train both with early stopping;
                                                    keep the winner on a validation set
    Raw text / images                            →  neither; see [embeddings](#text-embeddings)
                                                    and [deep learning](#deep-learning)
```

**Shared gotchas (both libraries):** leakage from future columns, target encoding fit on the whole file, no early stopping, treating the booster as a black box with no calibration check, and comparing train scores to a [logistic](#logistic-regression) baseline’s test scores. Always beat a linear / [random forest](#random-forest-classification) baseline on the **same** split before celebrating.

A third sibling, **CatBoost**, is worth comparing when almost every column is a category and you do not want to hand-encode. The mental model is still “sum of trees that fix leftovers.”

---

## Clustering Models

[← Back to Contents](#contents)

**Clustering** is **unsupervised**: group similar points together **without** class labels. You discover structure; you don’t predict a known category.

```text
    Classification  →  labels given (spam / not spam)
    Clustering      →  no labels; find natural groups
```

---

## K-Means Clustering

[← Back to Contents](#contents)

### What it is

**K-means** partitions data into **k** clusters by iteratively updating cluster centers (**centroids**).

```text
    1. Choose k and initial centroids
    2. Assign each point to the nearest centroid
    3. Move each centroid to the mean of its assigned points
    4. Repeat 2–3 until assignments stabilize (or max iterations)
```

It minimizes within-cluster variance (points close to their centroid). You must pick **k**; results depend on initialization (k-means++ helps).

### Why it matters in ML

- Fast, scalable baseline for customer segments, image compression, topic-ish grouping of embeddings, etc.
- Assumes roughly **spherical**, similarly sized clusters; struggles with odd shapes and outliers.
- Scale features first — [distance](#vectors-distance-and-cosine-similarity)-based, so [feature scaling](#feature-scaling) matters.

### Easy example

```text
    Customers by (annual spend, visit frequency), k = 3

    Cluster A:  high spend, frequent   →  “VIPs”
    Cluster B:  low spend, rare        →  “occasional”
    Cluster C:  mid spend, frequent    →  “regulars”
```

---

## Hierarchical Clustering

[← Back to Contents](#contents)

### What it is

**Hierarchical clustering** builds a **tree of clusters** (a **dendrogram**), not a single flat partition.

Two directions:

| Type | Idea |
| ---- | ---- |
| **Agglomerative** (common) | Start with each point alone; repeatedly merge the closest clusters |
| **Divisive** | Start with one big cluster; repeatedly split |

“Closest” depends on a **linkage** rule (single, complete, average, Ward, …). Cut the dendrogram at a height to get a chosen number of clusters.

```text
    Dendrogram (sketch):

      merge late  ─┬─  big groups
                   │
      merge early ─┴─  tiny groups / individual points
```

### Why it matters in ML

- No need to fix *k* up front — inspect the tree and cut later.
- Useful for taxonomy-style structure (species, document hierarchies).
- Agglomerative clustering is typically **O(n²)** memory/time — harder on very large *n* than k-means.

### Easy example

```text
    Animals by features:
      first merge:  wolf + dog          (very similar)
      later merge:  (wolf,dog) + cat    (all mammals)
      later still:  + eagle             (all animals)

    Cut high  →  few coarse clusters
    Cut low   →  many fine clusters
```

---

## Dimensionality Reduction

[← Back to Contents](#contents)

**Dimensionality reduction** turns many columns into **fewer** while keeping most of the useful structure. You do it to plot data, speed up [distance](#vectors-distance-and-cosine-similarity) models, or drop redundant (highly [correlated](#correlation)) features. That is different from [feature selection](#feature-selection), which **keeps original column names** instead of mixing them into new axes.

```text
    768 embedding numbers  →  PCA  →  32 numbers  →  [k-NN](#k-nn) / plot / [k-means](#k-means-clustering)
```

Two common linear methods:

| Method | Uses labels? | What it keeps |
| --- | --- | --- |
| [PCA](#principal-component-analysis-pca) | No | Directions of most **variance** |
| [LDA](#linear-discriminant-analysis-lda) | Yes | Directions that **separate classes** |

[Feature scaling](#feature-scaling) first for PCA (and usually LDA). In Python: `sklearn.decomposition.PCA`, `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`.

---

## Principal Component Analysis (PCA)

[← Back to Contents](#contents)

### What it is

**PCA** finds new axes (**principal components**) that are uncorrelated and ordered by how much [variance](#mean-variance-and-standard-deviation) they explain. You keep the first *k* and drop the rest. Each new axis is a linear combination of the original columns.

```text
    Original:  x₁, x₂, …, xₚ     (p columns, often correlated)

    PC1  =  a₁x₁ + a₂x₂ + …     ←  direction of most spread
    PC2  =  …                   ←  next most spread, at right angles to PC1
    …

    Keep PC1…PCk,  k ≪ p
```

It does **not** use class labels. A direction can have huge variance and still be useless for Yes vs No.

### Why it matters in ML

- Standard first try to shrink a wide table or an [embedding](#text-embeddings) before [k-NN](#k-nn), [k-means](#k-means-clustering), or a plot (2–3 PCs).
- Drops noise if later PCs are mostly jitter. Does not fix a bad feature set.
- Inverse: you can project back (approximate reconstruction). Reconstruction error tells you how much you threw away.
- In Python: `sklearn.decomposition.PCA(n_components=k)`. Fit on **train** only, then `transform` val/test.

### Easy example

```text
    Two labs that move together:  sodium,  related panel value.
    PC1 ≈ “how high is this pair” (most of the spread).
    PC2 ≈ the leftover disagreement (often small).

    Plot PC1 vs PC2; or keep PC1 only as a single “lab axis.”
```

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("pca", PCA(n_components=2)),
])
# Z_train = pipe.fit_transform(X_train)
# Z_test  = pipe.transform(X_test)
```

---

## Linear Discriminant Analysis (LDA)

[← Back to Contents](#contents)

### What it is

**Linear Discriminant Analysis (LDA)** also finds a small set of linear axes, but it **uses the labels**. It looks for directions where **classes are far apart** and **points in the same class are tight**.

```text
    PCA:  stretch along the cloud’s longest side
    LDA:  stretch along the side that best separates Yes from No
```

For *C* classes you get at most *C − 1* useful LDA axes (two classes → one line). Those axes can be used as features for a simple classifier, or LDA itself predicts the class (it is also a linear classifier).

### Why it matters in ML

- Use when you **have labels** and want a tiny, class-aware projection (plot Yes vs No in 1–2-D, or shrink features before [logistic](#logistic-regression) / [k-NN](#k-nn)).
- Assumes roughly Gaussian class clouds and similar covariance. Odd shapes or tiny classes weaken it.
- In Python: `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`. Fit on train features **and** labels.

### Easy example

```text
    Features:  urgency, n_words, hours_open
    Label:     Evidence Present Yes / No

    LDA finds one axis:  “this mix of the three looks like Yes.”
    New ticket → position on that axis → class or a 1-D feature.
```

---

## Deep Learning

[← Back to Contents](#contents)

Neural-net building blocks used inside language, image, and sequence models. Start with [how nets are shaped](#shallow-vs-wide-vs-deep-networks) (shallow / wide / deep), then [Activation Functions](#activation-functions); later pages assume both.

The **code** for those ideas is not a new set of libraries — it is the same stack as [The Python ML Stack](#the-python-ml-stack). [Deep Learning Libraries](#deep-learning-libraries) is the map of how pandas, scikit-learn, Keras, TensorFlow, and PyTorch show up in a net-training notebook.

---

## Shallow vs Wide vs Deep Networks

[← Back to Contents](#contents)

### What it is

A feedforward net has two size knobs:

| Knob | Meaning | What you type in [Keras](#keras) |
| --- | --- | --- |
| **Depth** | How many layers of computation, especially **hidden** layers | How many `Dense(...)` blocks you stack |
| **Width** | How many units sit in a layer | The `8` in `Dense(8, ...)` |

**Hidden** means “not the input and not the output.” [Logistic regression](#logistic-regression) is a net with **zero** hidden layers: one `Dense(1, activation="sigmoid")`. The tiny Keras example on this page is **one** hidden layer of 8 units. That is already a neural net; it is not “deep” yet.

```text
    Shallow + narrow              Shallow + wide
    x → [ 8 ] → y                 x → [ 256 ] → y

    Deep + narrow                 Deep + wide
    x → [16]→[16]→[16] → y        x → [256]→[256]→[256] → y
```

| Word | Working definition | Typical picture |
| --- | --- | --- |
| **Shallow** | 0–1 hidden layers (sometimes “a few”) | The [Keras](#keras) safety-signal net; a perceptron / [step](#step-functions) |
| **Wide** | Many units **in** a layer | `Dense(256)` instead of `Dense(8)` |
| **Deep** | Many hidden layers stacked | [CNNs](#convolutional-neural-networks) for images; Transformers for text |

People say “deep learning” for the *field* (see [Deep learning boom](#deep-learning-boom-2010s)). A **deep network** is the narrower claim: the *architecture* has many layers.

**Why depth is not automatic.** Without a nonlinear [activation](#activation-functions), stacked layers collapse to **one** linear map — extra depth does nothing. With ReLU / tanh / GELU, each layer can reshape the space, and a stack can build **features of features**.

**Universal approximation (plain version):** one hidden layer, **wide enough**, with a nonlinearity, can approximate almost any reasonable function. So you do not *need* depth in theory. In practice a **deep** net often learns the same job with **fewer weights**, because each layer reuses a simpler transformation. A [CNN](#convolutional-neural-networks) is the textbook case: early layers ≈ edges, later layers ≈ parts, then objects — that hierarchy *is* depth.

**Why width helps / hurts.** Extra units at the **same** layer look at the input in parallel (more patterns at one level of abstraction). A wide layer is often easier to train than an equally bulky deep stack: the [gradient](#gradient-descent) path is shorter. Cost: a `Dense` layer has about *(inputs × units) + units* weights, so width blows up memory and [overfit](#overfitting-and-generalization) risk on small tables.

**Why depth helps / hurts.** Depth is a bias toward **composition** (good for images, speech, language). Cost: gradients can **vanish** or explode as they travel backward through many layers — the reason hidden layers switched from [step](#step-functions) / saturated sigmoid to [ReLU](#activation-functions), and why [CNNs](#convolutional-neural-networks) grew **residual** (skip) connections. Capacity still scales with depth × width; more layers on 80 labeled rows is usually worse, not “more AI.”

Same parameter budget, two shapes:

```text
    Wide + shallow     one big mix of the raw inputs
    Narrow + deep      successive refinements of the last layer’s features
```

Neither wins always. On a **small table** (urgency, impact, word count), start [shallow](#keras) or even at [logistic regression](#logistic-regression). On **pixels**, a giant shallow `Dense` on every pixel is the wrong inductive bias — use a [CNN](#convolutional-neural-networks). On **text**, modern models are both wide *and* deep (and not plain `Dense` stacks — [Transformers](#generative-ai-and-agents-2017today)).

The first course notebook is shallow and narrow: 2 inputs → `Dense(4, tanh)` → `Dense(1, sigmoid)`. The [embeddings + net](#embeddings-plus-a-neural-network) sketch is still **shallow**, just **wider** (`Dense(64)` on a frozen vector).

### Why it matters in ML

- First architecture question after “do I even need a net?” Width and depth are how you spend [capacity](#overfitting-and-generalization).  
- “Deep learning” in the course title does not mean “add layers until it works.” On tabular tickets, a shallower model plus [regularization](#regularization) is often the better regularizer.  
- Trainability ([activations](#activation-functions), [gradient descent](#gradient-descent)) and **hierarchy** ([CNNs](#convolutional-neural-networks), [RNNs](#rnns)) are why depth became the default for perception and language — not because shallow nets are theoretically weak.  
- In code you pick both knobs every time you write `Sequential` — see [Keras](#keras) and [PyTorch](#pytorch).

### Easy example

Four nets on the same 3-feature safety-signal task. Count only trainable weights:

```text
    A. Logistic (0 hidden)     3×1 + 1           =    4
    B. Shallow, narrow         3×8+8 + 8×1+1     =   41     ← Keras page default
    C. Shallow, wide           3×64+64 + 64×1+1  =  257
    D. Deep, narrow            3×8+8 + 8×8+8 + 8×1+1 = 113
```

```python
from tensorflow import keras
from tensorflow.keras import layers

# A — logistic regression as a net
shallowest = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(1, activation="sigmoid"),
])

# B — one hidden layer, 8 units (shallow + narrow)
shallow_narrow = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

# C — still one hidden layer, more units (shallow + wide)
shallow_wide = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

# D — two hidden layers, 8 units each (deeper, still narrow)
deep_narrow = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
```

On ~80 labeled incidents, **A** or **B** is the honest first try. **C** and **D** fit the training sheet more easily and [overfit](#overfitting-and-generalization) unless you have more labels, [dropout](#regularization) / early stopping, and a frozen test set. Watch `val_loss` the same way the [Keras](#keras) page does.

| Situation | Bias toward |
| --- | --- |
| Few rows, few numeric columns | Shallow (or no hidden layer) |
| Frozen [embedding](#text-embeddings), modest labels | Shallow, moderate width — [this sketch](#embeddings-plus-a-neural-network) |
| Images / spectrograms | Deep, usually a [CNN](#convolutional-neural-networks) (not a wider `Dense`) |
| Sequences / language | Deep ([RNN](#rnns) historically; Transformer now) |
| Train loss high, val loss high | Underfit — try a bit more width **or** one more layer, then stop |
| Train loss tiny, val loss rising | Overfit — narrower, shallower, or more [regularization](#regularization) |

---

## Activation Functions

[← Back to Contents](#contents)

### What it is

An **activation function** is a nonlinear function applied to a neuron’s weighted sum so the network can learn **curves and combinations**, not just straight lines.

```text
    z  =  w · x + b          (linear score)
    a  =  f(z)               (activation)
```

- **z** — pre-activation (weighted sum + bias)  
- **f** — activation function  
- **a** — output passed to the next layer (or to the loss head)

Without nonlinearity, stacking layers still collapses to one big linear map — useless for most real tasks. That is why [depth](#shallow-vs-wide-vs-deep-networks) only counts once hidden layers have an activation.

| Activation | Formula (typical) | Notes | Commonly used for |
| --- | --- | --- | --- |
| **Sigmoid** | *σ(z) = 1 / (1 + e^(−z))* | Outputs ~(0, 1); classic for binary probs; can **saturate** (tiny gradients) | Binary classification (ex. spam / not spam) |
| **Tanh** | *tanh(z)* | Outputs ~(-1, 1); zero-centered; can still saturate | Classification, regression, and sequence problems (older RNNs); now mostly ReLU-family |
| **ReLU** | *max(0, z)* | Default in many CNNs/MLPs; fast; “dying ReLU” if many units stuck at 0 | Default **hidden** activation in many CNNs/MLPs |
| **Leaky ReLU / GELU / SiLU** | variants of ReLU-ish smooth/leaky forms | Common in modern nets and Transformers | **Hidden** layers; GELU/SiLU common in Transformers |
| **Softmax** | *e^(zᵢ) / Σ e^(zⱼ)* over classes | Turns a vector of scores into a **probability distribution** | **Output** for multi-class (one of *K* labels); not a hidden activation |

**Name note — Tanh:** **Tanh** means **hyperbolic tangent**. A **hyperbola** is a symmetrical open curve with two separate branches that approach straight-line asymptotes but never touch them. `tanh` is the hyperbolic analog of ordinary `tan`; in ML you mainly care that it maps any real *z* into roughly (−1, 1).

**Practical example:** A spam model’s last layer might use **sigmoid** (one spam probability). An ImageNet classifier’s last layer uses **Softmax** over 1000 class scores. Hidden layers often use **ReLU** or **GELU**.

### Why it matters in ML

- Choice of *f* affects **trainability** (vanishing gradients), **speed**, and **output type** (prob vs unbounded score).  
- Hidden-layer activations create the network’s representational power; output activations must match the [loss](#loss-functions) (sigmoid / [softmax](#softmax) + [CE](#cross-entropy) is the usual pair).  
- In code: `activation="relu"` in [Keras](#keras), `torch.relu` in [PyTorch](#pytorch).  
- See also [Step Functions](#step-functions) — a historical / conceptual ancestor of smooth activations.

### Easy example

```text
    z = 2.0

    Sigmoid(2) ≈ 0.88     →  “fairly sure” if used as a probability
    ReLU(2)    = 2.0      →  passes the positive signal through
    ReLU(−3)   = 0        →  shuts the unit off
```

---

## Step Functions

[← Back to Contents](#contents)

### What it is

A **step function** (often the **Heaviside** / unit step) outputs a hard on/off value from a threshold:

```text
    f(z)  =  1  if z ≥ 0
             0  if z < 0
```

(Sometimes −1 / +1 is used instead of 0 / 1 — same idea: a sharp jump.)

This is the activation in the classic **perceptron**: fire or don’t fire. It is **not** the usual choice inside modern deep nets trained with [gradient descent](#gradient-descent), because the flat regions have **gradient ≈ 0** almost everywhere (you get no useful “which way to nudge *w*” signal).

| Property | Step | Soft stand-ins (sigmoid / tanh) |
| --- | --- | --- |
| Output | Hard 0/1 (or ±1) | Smooth in (0,1) or (−1,1) |
| Gradient for training | Basically useless | Usable (until saturation) |
| Role today | Teaching / threshold logic | Rare as hidden activations |

**Practical example:** “If weighted evidence for ‘cat’ ≥ 0, predict cat; else not cat” — that *is* a step. Modern models replace the hard step with sigmoid/softmax so training can fine-tune weights continuously.

### Why it matters in ML

- Historical root of neural nets ([Early ideas](#early-ideas-1940s1950s), Perceptron).  
- Clarifies *why* we use smooth activations: **backprop needs slopes**.  
- Hard thresholds still show up *outside* the net (e.g. “predict class 1 if *p* ≥ 0.5”) — that’s a decision rule on top of a soft probability, not the hidden activation.

### Easy example

```text
    z:     −2   −0.1    0     0.1    3
    step:   0     0     1      1     1

    Same z through sigmoid ≈  0.12  0.48  0.50  0.52  0.95
    → soft “maybe” values instead of a cliff
```

---

## RNNs

[← Back to Contents](#contents)

### What it is

A **Recurrent Neural Network (RNN)** processes a **sequence** one step at a time and keeps a **hidden state** that remembers what came before.

```text
    h_t  =  f( W_h · h_(t−1)  +  W_x · x_t  +  b )
    y_t  =  g( W_y · h_t + c )     (optional output each step)
```

- **x_t** — input at time *t* (word embedding, frame, sensor sample, …)  
- **h_t** — hidden state after seeing steps 1…*t*  
- **f** — activation (often tanh); **LSTM/GRU** replace this with gated updates  
- Same weights **W** reused at every time step (**weight sharing** over time)

```text
    x_1 → h_1 → h_2 → h_3 → …
           ↑      ↑      ↑
          x_1    x_2    x_3
```

**Vanilla RNNs** struggle with long-range dependencies (**vanishing/exploding gradients**). **LSTMs** and **GRUs** add gates that learn what to keep, write, or forget — the workhorses of pre-Transformer sequence modeling.

**Practical example:** Read a sentence word by word; after “not …”, the hidden state should carry negation so the sentiment of “good” flips later in “not very good.”

### Why it matters in ML

- Natural fit for **text, speech, time series, event logs** before Transformers dominated NLP.  
- Still used in some streaming / small-footprint settings; ideas (state over time, gating) show up everywhere.  
- Today many NLP tasks prefer **Transformers** (see [Generative AI history](#generative-ai-and-agents-2017today)), but RNNs remain foundational vocabulary.

### Easy example

```text
    Sentiment over time:

    t=1  "not"   → h_1 stores negation
    t=2  "bad"   → h_2 combines negation + "bad" → negative sentiment
    t=3  "!"     → h_3 reinforces; output y = negative
```

---

## Convolutional Neural Networks

[← Back to Contents](#contents)

### What it is

A **Convolutional Neural Network (CNN)** is built for **grid-like data** (images, audio spectrograms, sometimes text) using **convolution filters** that scan locally and reuse the same weights everywhere.

```text
    Input image
        → Conv (filters detect edges/textures)
        → Activation (e.g. ReLU)
        → Pooling (downsample, keep salient signals)
        → … more conv blocks …
        → Dense / Softmax head  →  class probabilities
```

**Convolution idea:** a small kernel (e.g. 3×3) slides over the input; at each location it computes a weighted local sum → a **feature map**.

| CNN idea | Meaning |
| --- | --- |
| **Local receptive field** | Each unit sees a patch, not the whole image at once |
| **Weight sharing** | Same filter applied at every position |
| **Hierarchy** | Early layers ≈ edges; deeper ≈ parts/objects — this is [depth](#shallow-vs-wide-vs-deep-networks) doing work |
| **Pooling** | Shrink spatial size; add some translation robustness |

**Practical example:** [AlexNet / ImageNet (2012)](#deep-learning-boom-2010s) — CNNs on GPUs crushed image classification and kicked off the modern deep-learning boom. Phone photo apps still use CNN (or CNN+Transformer hybrid) backbones.

### Why it matters in ML

- Default classical architecture for **vision** (classification, detection, segmentation).  
- Far fewer parameters than a giant dense net on raw pixels, and respects spatial structure.  
- Design motifs (conv, residual connections, batch norm) influenced almost all later deep models.

### Easy example

```text
    8×8 grayscale patch of a handwritten "7"

    3×3 "vertical line" filter fires strongly on the stem
    3×3 "horizontal line" filter fires on the top bar
    Later layers combine those hits → "this looks like a 7"
    Softmax → high P(digit=7)
```

---

## GANs

[← Back to Contents](#contents)

### What it is

A **Generative Adversarial Network (GAN)** trains **two** networks against each other:

| Network | Job |
| --- | --- |
| **Generator (G)** | Turn random noise *z* into a fake sample *G(z)* (image, etc.) |
| **Discriminator (D)** | Tell **real** training examples from **fakes** |

```text
    Noise z  →  Generator  →  fake x̃
                              ↓
    Real x  →  Discriminator  →  “real or fake?”
```

Training is a **minimax game**: *G* tries to fool *D*; *D* tries to catch *G*. At equilibrium, fakes look like the data distribution and *D* cannot tell them apart (in theory).

**Practical example:** Generate realistic faces or the next frame of a video; classic demos (DCGAN, StyleGAN) made “AI art / deepfakes” mainstream long before diffusion models took the spotlight.

### Why it matters in ML

- Landmark **generative** approach (Goodfellow et al., 2014): learn to **sample** new data, not only classify.  
- Inspired image synthesis, data augmentation, and domain translation (CycleGAN, etc.).  
- Training can be **unstable** (mode collapse, oscillating loss); many teams now prefer **diffusion** or likelihood-based models for reliability — but GAN ideas remain important.
- Two prompted LLM “personas” arguing is **not** a GAN — see below.

### GAN vs two-persona LLM debate

A **two-persona LLM debate** (advocate vs critic, pro vs con, sometimes a third “judge”) is a common [multi-agent](#multi-agent-systems) prompt pattern. It *sounds* like a GAN: two sides oppose each other. It is a **metaphor**, not the same algorithm.

| | **Two-persona LLM debate** | **GAN** |
| --- | --- | --- |
| **What opposes** | Two **roles** in a prompt (often **one** frozen model, two system messages) | **Generator** vs **Discriminator** — two networks with their own weights |
| **When it happens** | At **inference**: generate the next tokens | During **training**: backprop updates *G* and *D* |
| **The signal** | Text (and maybe an LLM-as-judge score). No gradient into the model unless you later fine-tune | A **differentiable loss**. *D*’s “real vs fake” score is how *G* learns |
| **What “good” means** | A more persuasive, complete, or correct **argument** | Fake **samples** that match the **data distribution** (images, etc.) |
| **What each side sees** | The other side’s **words** | *G* never reads a critique; it gets **gradients** through *D*. *D* sees real *x* and fake *G(z)* |
| **Equilibrium** | A judge stops the thread, or someone yields — not a formal Nash point | In theory *D* is 50/50 and cannot tell real from fake |
| **Learns new weights?** | No, unless you separately train on the transcript | Yes — that *is* the method |

```text
    Debate (inference)                 GAN (training)

    Persona A  ←→  Persona B           Noise z → G → fake
         (same or two LLMs,                  ↓
          weights frozen)              D(real, fake) → loss
                                             ↓
                                       update G and D
```

**Why the mix-up happens:** both are “adversarial,” and both can improve an output by adding an opponent. A critic persona can catch a bad draft the way *D* catches a bad image.

**Why that analogy breaks:** a debate does not train a sampler of a dataset. The critic is not a classifier on *real vs generated training examples*. The generator is not a noise-to-sample network. If you freeze *G* and *D* and only chat as “Generator” and “Discriminator,” you have a skit, not a GAN.

Related but still not GANs: **AI safety via debate** (two models argue, a judge picks a winner), **Constitutional AI**-style critique-and-revise, and LLM-as-judge evals. Those are inference- or preference-training setups. They borrow the *idea* of opposition; they do not implement Goodfellow et al. (2014).

**If you want something GAN-like with language:** you would train a generator of text (or embeddings) against a discriminator that sees real corpus text vs generated text, and you would **update weights**. That is rare now; language generation is usually maximum-likelihood (GPT-style) or preference optimization, not a classic GAN game.

### Easy example

```text
    Dataset:  photos of shoes

    Early training:  G makes blurry blobs; D easily says "fake"
    Later:           G makes shoe-like images; D is often unsure
    Result:          sample z ~ Normal → G(z) → a new shoe image
                     that was never in the training set
```

---

## Deep Learning Libraries

[← Back to Contents](#contents)

### What it is

[CNNs](#convolutional-neural-networks), [RNNs](#rnns), and [shallow vs deep](#shallow-vs-wide-vs-deep-networks) are **ideas**. This page is the **keyboard** for those ideas. The full tutorials already live under [The Python ML Stack](#the-python-ml-stack) — do not relearn pandas here. Use this as the map of *when each library shows up in a deep-learning notebook*.

```text
    Excel / CSV / notes
           │
           ▼
    pandas          load, clean, named columns
           │
           ▼
    NumPy           the numeric grid the net actually multiplies
           │
           ▼
    scikit-learn    split, scale, baseline (logistic / SVM / tree)
           │
           ▼
    Keras  or  PyTorch   (TensorFlow is the usual Keras engine)
           │
           ▼
    matplotlib      loss curves, decision boundary, confusion picture
```

| Library | Job in a **deep-learning** notebook | Full page |
| --- | --- | --- |
| **[pandas](#pandas-and-dataframes)** | Read the table, keep annotator labels, drop leakage columns | Tables, `read_excel`, `X` / `y` |
| **[NumPy](#numpy)** | `to_numpy()` — Keras / PyTorch eat arrays, not DataFrames | Grids, broadcasting, toy GD |
| **[matplotlib](#matplotlib)** | Plot train vs val [loss](#loss-functions); draw the circles / boundary | Pictures |
| **[scikit-learn](#scikit-learn)** | `train_test_split`, [feature scaling](#feature-scaling), **baseline** before a net; `make_circles` in the first course notebook | `.fit` / `.predict`, pipelines, metrics |
| **[Keras](#keras)** | Stack `Dense` / conv / recurrent layers; `compile` + `fit` | Fastest first net |
| **[TensorFlow](#tensorflow)** | Engine under `tensorflow.keras`; `GradientTape` if you leave Keras | Tensors, save/serve, GPU |
| **[PyTorch](#pytorch)** | Same math, you write the training loop (`nn.Module`) | Research default, Hugging Face |
| **[Which Library When](#which-library-when)** | Pick one stack and grow | Decision table |

**scikit-learn is not a deep-learning framework.** It has `MLPClassifier` (a small multi-layer perceptron) for toy nets. For [CNNs](#convolutional-neural-networks), [RNNs](#rnns), GPUs, and anything you will actually ship as “deep,” use [Keras](#keras) or [PyTorch](#pytorch). sklearn still belongs in the *same notebook*: it owns the split, the scaler (fit on **train** only), the logistic / tree **baseline**, and often the [metrics](#classification-metrics).

**Keras vs TensorFlow vs PyTorch** (same three-line version as the stack page):

- **Keras** — the language of layers (`Sequential`, `Dense`, `fit`).  
- **TensorFlow** — an engine that runs that language.  
- **PyTorch** — a different engine (`nn.Module` + a loop you write).

They all do tensors + autodiff + GPU. The [foundations](#mathematical-foundations) do not change. Decision table: [Which Library When](#which-library-when).

**Related tools that are not this page’s job**

| Tool | When it appears next to a net | See |
| --- | --- | --- |
| **[SMOTE](#smote)** | Rare-class **train** rows, before `to_numpy()` | Still train-only; not a layer |
| **[XGBoost](#xgboost) / [LightGBM](#lightgbm)** | Often *beats* a small net on a spreadsheet | Try before adding hidden layers |
| **Hugging Face Transformers** | Load a pretrained language model on top of PyTorch (or TF) | [Generative AI](#generative-ai-and-agents-2017today), [Text Embeddings](#text-embeddings) |
| **[FlagEmbedding / BGE-M3](#flagembedding-and-bge-m3)** | Frozen vectors → then a [shallow](#shallow-vs-wide-vs-deep-networks) Keras head | [Embeddings + neural network](#embeddings-plus-a-neural-network) |

### Why it matters in ML

- A “deep learning section” that never names pandas or sklearn hides how real notebooks start. The net is the last box.  
- Mixing jobs is the usual mess: scaling in Keras *and* sklearn, fitting the scaler on test, or skipping a logistic baseline.  
- The first course notebook is this pipeline in miniature: [sklearn](#scikit-learn) `make_circles` → [Keras](#keras) `Sequential` → [matplotlib](#matplotlib) contour.  
- When you add [width or depth](#shallow-vs-wide-vs-deep-networks), you still use the same four libraries; only the `Sequential` / `nn.Module` changes.

### Easy example

Same safety-signal table, two models, one split (sketch — details on the linked pages):

```python
# pandas: load and slice — see that page
# X, y = ...

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)
scaler = StandardScaler().fit(X_train)          # train only
X_train_np = scaler.transform(X_train)
X_test_np = scaler.transform(X_test)

baseline = LogisticRegression().fit(X_train_np, y_train)
print("sklearn F1", f1_score(y_test, baseline.predict(X_test_np)))

from tensorflow import keras
from tensorflow.keras import layers

net = keras.Sequential([
    layers.Input(shape=(X_train_np.shape[1],)),
    layers.Dense(8, activation="relu"),         # shallow net — see that page
    layers.Dense(1, activation="sigmoid"),
])
net.compile(optimizer="adam", loss="binary_crossentropy")
net.fit(X_train_np, y_train, epochs=40, verbose=0)
# matplotlib: plot net.history if you used a History callback — see [matplotlib](#matplotlib)
```

Rewrite `net` as `SafetySignalNet` on the [PyTorch](#pytorch) page when you want the training loop visible. Do not start a second split.

---

## NLP

[← Back to Contents](#contents)

### What it is

**NLP** (**N**atural **L**anguage **P**rocessing) is the field of teaching computers to work with human language: text and speech.

Typical tasks: classification, translation, summarization, question answering, information extraction, search, and dialogue.

### Modern stack (brief)

```text
    Classical NLP     →  rules, bag-of-words, TF–IDF, HMMs
    Deep NLP          →  embeddings, RNNs/Transformers
    LLM era           →  large pretrained models + prompting / RAG / agents
```

Metrics in this TOC (BLEU, ROUGE, BERTScore, RAGAS, etc.) are how we **measure** NLP / LLM systems.

Classical counts: [Bag-of-Words](#bag-of-words) and [TF-IDF](#tf-idf). Turning a sentence into a dense vector is the job of an **embedding model**. The survey is [Text Embeddings](#text-embeddings). A current open retrieval default is [FlagEmbedding / BGE-M3](#flagembedding-and-bge-m3).

---

## Bag-of-Words

[← Back to Contents](#contents)

**Bag-of-words (BoW)** turns a document into a vector of **word counts** (or 0/1 presence). You fix a vocabulary. Each coordinate answers “how many times did *this* word appear?” Order is thrown away — the “bag” is just the pile of tokens.

```text
    Vocabulary:  [rash, after, amoxicillin, printer, toner]

    "rash after amoxicillin"    →  [1, 1, 1, 0, 0]
    "printer toner after rash"  →  [1, 1, 0, 1, 1]
```

Those two sentences share “rash” and “after” and look **close** in this space, even though one is a drug reaction and the other is a printer ticket. Cosine / Euclidean [distance](#vectors-distance-and-cosine-similarity) only sees overlapping tokens.

**One-hot** is the same idea for a *single* token: a 1 in that word’s slot, zeros everywhere else. A bag-of-words vector is the **sum** of the one-hots of its tokens (or a binary OR if you only care about presence, not counts).

In [scikit-learn](#scikit-learn) this is `CountVectorizer` (counts) or `CountVectorizer(binary=True)` (presence). [Naive Bayes](#naive-bayes) (multinomial / Bernoulli) is the classic classifier on top of these vectors.

```python
from sklearn.feature_extraction.text import CountVectorizer

docs = [
    "rash after amoxicillin",
    "printer toner after rash",
]
vec = CountVectorizer()
X = vec.fit_transform(docs)
print(vec.get_feature_names_out())
print(X.toarray())
# ['after' 'amoxicillin' 'printer' 'rash' 'toner']
# [[1 1 0 1 0]
#  [1 0 1 1 1]]
```

**Use as** a teaching baseline. For a text classifier, step up to [TF–IDF](#tf-idf) (same shape, smarter weights).

---

## TF-IDF

[← Back to Contents](#contents)

**TF–IDF** (*term frequency–inverse document frequency*) is [bag-of-words](#bag-of-words) with a reweight: words that are common **in this document** but rare **across the corpus** get large values. “The” and “patient” shrink. “Amoxicillin,” “D50,” and “wrong dose” grow.

Teaching formula (sklearn’s `TfidfVectorizer` uses a smoothed variant; the idea is the same):

```text
    TF(t, d)   =  count of term t in document d  /  words in d
    IDF(t)     =  log( N  /  how many documents contain t )
    TF–IDF     =  TF × IDF
```

`N` is the number of documents. A word in every ticket has IDF ≈ 0. A word in one ticket has a large IDF.

```text
    Ticket A:  "gave night insulin at breakfast by mistake"
    Ticket B:  "user cannot log in after password reset"

    "after"     →  appears in many tickets  →  small IDF  →  weak feature
    "insulin"   →  appears in few tickets   →  large IDF  →  strong feature
```

```python
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "gave night insulin at breakfast by mistake",
    "user cannot log in after password reset",
    "wrong dose of insulin given at breakfast",
]
vec = TfidfVectorizer()
X = vec.fit_transform(docs)
# rare clinical words (insulin, dose, breakfast) outweigh "at" / "by"
```

**Why it matters in ML**

- Default **text-classification** feature in [scikit-learn](#scikit-learn): TF–IDF → [logistic regression](#logistic-regression) or linear [SVM](#svm). That pipeline is the first comparison row in [TF-IDF plus conventional ML](#tf-idf-plus-conventional-ml).
- Fast, no GPU, coefficients are readable (`wrong dose` pushes toward Yes; `toner` toward No).

**Limits**

- Use `ngram_range=(1, 2)` so pairs like `wrong dose` and `no fall` become their own columns.
- Concatenate structured fields (`urgency`, `category`) onto the text if you want them in the bag.

**Using it**

Turn tickets into numbers, then classify. Put both steps in a `Pipeline` so the vectorizer is fit on **train only**. If you call `fit` on the whole sheet, IDF sees the test tickets — that is leakage.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

# tickets = list of strings (short description + description + work notes)
# y = Yes / No  (drop Maybe for a first Yes-vs-No model)
X_train, X_test, y_train, y_test = train_test_split(
    tickets, y, test_size=0.2, stratify=y, random_state=0
)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))
```

| Knob | What it does | Practical start |
| --- | --- | --- |
| `ngram_range=(1, 2)` | Columns for single words **and** pairs (`wrong dose`, `no fall`) | `(1, 2)` for tickets |
| `min_df=2` | Drop tokens that appear in only one train ticket | `2` (or `3` if you have thousands of rows) |
| `C` on `LogisticRegression` | [Regularization](#regularization) strength, **backwards**: small `C` = stronger penalty, less memorizing | `1.0`, then try `0.1` and `10` on a **validation** split |

IDF shrinks words that appear in *many tickets* (“the”, “patient”). [Regularization](#regularization) shrinks *learned weights* that got too large. You usually set both: `min_df` + IDF + `C`.

If train accuracy is high and test accuracy is much lower, lower `C` (stronger penalty) or raise `min_df`. If even the training sheet is mostly wrong, `C` is too small or you need more signal (2-grams, extra fields). The longer walk-through of the penalty is in [TF-IDF plus conventional ML](#tf-idf-plus-conventional-ml) and [Regularization](#regularization).

---

## Text Embeddings

[← Back to Contents](#contents)

This page is the **review**: what embeddings are, the main methods, the libraries, and a comparison table. Count-based methods have their own pages: [Bag-of-Words](#bag-of-words), [TF-IDF](#tf-idf). The [BGE-M3](#flagembedding-and-bge-m3) page is a deep dive on one model. Geometry lives on [Vectors, Distance, and Cosine Similarity](#vectors-distance-and-cosine-similarity). How retrieve uses those vectors is [RAG](#rag).

1. [What an embedding is](#what-an-embedding-is)
2. [Fixed vs semantic (contextual)](#fixed-vs-semantic-contextual)
3. [Sparse lexical methods](#sparse-lexical-methods)
4. [Static (fixed) neural embeddings](#static-fixed-neural-embeddings)
5. [Contextual and sentence embeddings](#contextual-and-sentence-embeddings)
6. [Retrieval-oriented embedders](#retrieval-oriented-embedders)
7. [Hosted / API embedding models](#hosted--api-embedding-models)
8. [Embedding libraries](#embedding-libraries)
9. [Indexes (where vectors live)](#indexes-where-vectors-live)
10. [Comparison of methods](#comparison-of-embedding-methods)
11. [In favor vs out of favor](#in-favor-vs-out-of-favor)
12. [How to choose an embedder](#how-to-choose-an-embedder)

---

### What an embedding is

An **embedding** is a list of numbers that stands in for a piece of text (a token, a sentence, a chunk, a whole note). Nearby vectors should mean **similar text** — similar words, or similar *meaning*, depending on how the embedder was built.

```text
    "rash after amoxicillin"
            │
            ▼
    [ 0.12, −0.41, 0.08, … ]     ←  hundreds or thousands of floats
            │
            ▼
    cosine vs other notes        ←  “nearest” = retrieve / cluster / classify
```

**You always choose three things:** the *unit* you embed (word, sentence, 512-token chunk), the *method* (TF–IDF, Word2Vec, BGE, an API), and the *index* (a matrix in NumPy, or FAISS / a vector DB). Swapping the method without re-embedding the corpus mixes incompatible spaces.

**MTEB** (Massive Text Embedding Benchmark) is the usual public scoreboard. Treat ranks as a starting point, not a clinical validation. Check the model card for license, language, and max tokens.

---

### Fixed vs semantic (contextual)

These two words get used loosely. In this doc they mean:

| | **Fixed** (also: static, type-level) | **Semantic / contextual** |
| --- | --- | --- |
| **One word, two senses** | `bank` has **one** vector whether it is a river or a lender | The vector for `bank` **changes** with the sentence |
| **How it is built** | Count statistics or a shallow net over a vocabulary | A Transformer (or ELMo-style LSTM) reads the whole span |
| **Typical era** | 2013–2017 default | 2018 onward for almost all production NLP |
| **Examples** | one-hot, TF–IDF, Word2Vec, GloVe, fastText | BERT hidden states, SBERT, E5, BGE, Qwen3-Embedding, OpenAI `text-embedding-3` |

**Fixed** is cheap and interpretable (you can often name the dimensions or the words). It fails when paraphrase, negation, or word sense matter: “patient denies penicillin allergy” can look like “penicillin allergy.”

**Semantic** here means “trained so cosine tracks *meaning*,” not “magic understanding.” A retrieval-tuned model is semantic *and* specialized for “query ↔ passage.” A raw BERT `[CLS]` vector is contextual (it saw the sentence) but is **not** a good sentence embedding — that is a common mistake.

**Sparse vs dense** is a different axis: TF–IDF / BM25 / SPLADE are **sparse** (mostly zeros, one weight per term). Neural embedders are usually **dense** (every coordinate is a small float). [BGE-M3](#flagembedding-and-bge-m3) can emit both.

---

### Sparse lexical methods

These do **not** learn a meaning space. They score **shared words** (and sometimes stems). Still the right first baseline for search, and the “exact drug name” half of hybrid RAG.

| Method | What you get | Notes |
| --- | --- | --- |
| [**One-hot / bag-of-words**](#bag-of-words) | A count (or 0/1) per vocabulary word | Teaching baseline; huge, ignores order |
| [**TF–IDF**](#tf-idf) | Bag-of-words with rare words up-weighted | `sklearn.feature_extraction.text.TfidfVectorizer`; still a strong **classifier** feature |
| **BM25** | Probabilistic TF–IDF cousin; the default **keyword search** ranker | Elasticsearch, OpenSearch, Lucene; pair with a dense embedder for hybrid |

**Use when:** you need explainable hits (“it matched *amoxicillin*”), you have no GPU, or dense retrieve is missing rare tokens (MRNs, brand names, codes).

**Do not use alone when:** the query and the note use different words for the same event (paraphrase, abbreviations, multilingual notes).

Full pages: [Bag-of-Words](#bag-of-words), [TF-IDF](#tf-idf).

---

### Static (fixed) neural embeddings

Shallow networks trained so words that appear in similar *windows* get similar vectors. Each **word type** has one row in a table.

| Method | Idea | Library you actually call |
| --- | --- | --- |
| **Word2Vec** (2013) | Predict a word from its neighbors (**CBOW**) or neighbors from a word (**skip-gram**) | **gensim** (`Word2Vec`) |
| **GloVe** (2014) | Factor a global word–word co-occurrence matrix | `gensim.downloader` or Stanford vectors; not trained as often from scratch |
| **fastText** (2016) | Word2Vec + **subword** n-grams, so rare / misspelled tokens still get a vector | **gensim** or Facebook `fasttext` |
| **Doc2Vec** | A document ID trained like a word, so a whole note gets one vector | **gensim** (`Doc2Vec`) |

```python
# pip install gensim
from gensim.models import Word2Vec

sentences = [["patient", "rash", "after", "amoxicillin"],
             ["blood", "pressure", "at", "goal"]]
model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, sg=1)
print(model.wv["amoxicillin"][:8])          # one fixed vector
# model.wv.most_similar("amoxicillin")
```

**Why they fell out of favor for RAG:** “bank” never changes; sentence meaning is a clumsy average of word vectors; they lose to SBERT-class models on almost every retrieval board.

**Why they are not dead:** cheap features for tabular + text baselines, teaching word similarity, morphology (fastText), some on-device and low-resource settings.

---

### Contextual and sentence embeddings

A **contextual** model embeds a token *in this sentence*. A **sentence embedding** pools that into one vector per span, *trained so cosine is useful*.

| Method | What it is | Status |
| --- | --- | --- |
| **ELMo** | Deep bidirectional LSTM; early contextual token vectors | Historic; superseded by Transformers |
| **Raw BERT / RoBERTa `[CLS]` or mean pool** | Take a hidden state and pretend it is a sentence vector | **Out of favor** for retrieve and STS — BERT was trained for masked words and next-sentence, not cosine search |
| **Universal Sentence Encoder (USE)** | Google’s older sentence encoder (Transformer or DAN) | Out of favor as a default; still appears in tutorials |
| **InferSent** | Supervised sentence encoder on NLI (2017) | Out of favor |
| **Sentence-BERT (SBERT)** | Siamese BERT fine-tuned so cosine ≈ labeled similarity | The **template** every later retriever copies; **sentence-transformers** is the library |
| **Instructor / E5-instruct** | Same idea, plus a short **task instruction** in the query | In favor when you mix retrieve, classify, and cluster |

```python
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer

# Classic SBERT-style model (English STS / retrieve)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(
    ["rash after amoxicillin", "penicillin-class allergy"],
    normalize_embeddings=True,
)
print(float(emb[0] @ emb[1]))   # cosine, because L2-normalized
```

`all-MiniLM-L6-v2` is the **tiny English default** (fast, 384-d, 256-token-ish). It is *in favor as a laptop baseline*, not as a multilingual clinical RAG backbone.

Token-level contextual vectors still matter for **[BERTScore](#bertscore)** (match tokens by cosine) and for token classification (NER). That is a different job from “embed the chunk for a vector DB.”

---

### Retrieval-oriented embedders

These are **dense (and sometimes sparse) models trained for search**: a query should sit near the passages that answer it. This is what you load for [RAG](#rag).

| Family | Why people pick it | Typical call |
| --- | --- | --- |
| **BGE** (BAAI), especially **[BGE-M3](#flagembedding-and-bge-m3)** | Open, multilingual, long notes (8k), **dense + sparse + multi-vector** from one checkpoint | `FlagEmbedding` or `SentenceTransformer("BAAI/bge-m3")` |
| **E5** (Microsoft) | Strong retrieve / instruct variants; `multilingual-e5-large-instruct` is a common mid-size | `sentence-transformers` |
| **GTE** (Alibaba) | Competitive open dense models, Apache-licensed variants | `sentence-transformers` |
| **Nomic Embed** | Long context, Apache, good “local first” English/code | `sentence-transformers` |
| **Jina** | Long context; some versions multimodal | `sentence-transformers` or Jina API |
| **Qwen3-Embedding** (0.6B / 4B / 8B) | As of 2025–2026, a leading **open-weight** family on MTEB-style boards; 32k context | `sentence-transformers` / vLLM / SGLang |
| **NV-Embed / NVIDIA / Mistral-based instruct embedders** | High MTEB when you can run a 7B-class GPU model | Hugging Face + `sentence-transformers` |
| **ColBERT / late interaction** | **Many** vectors per document; score by MaxSim. Slower, often more precise | RAGatouille, Stanford ColBERT, or BGE-M3’s multi-vector mode |
| **SPLADE** (and friends) | **Learned sparse** terms — neural cousin of BM25 | Hugging Face SPLADE checkpoints |

**Hybrid retrieve** (in favor): BM25 or M3-sparse **plus** a dense vector, then fuse ranks (RRF). Dense catches paraphrase; sparse catches the rare token.

**Rerankers** are not embedders. A cross-encoder (BGE-reranker, Qwen3-Reranker, Cohere rerank) reads *query and passage together* and reorders the top-*k*. Use retrieve-then-rerank when quality matters more than a millisecond.

---

### Hosted / API embedding models

You send text; the vendor returns a vector. No local GPU. You **must** keep using the same model ID for query and corpus, and you pay per token.

| Vendor / model (names move) | Why teams use it | Caveats |
| --- | --- | --- |
| **OpenAI** `text-embedding-3-small` / `3-large` | Default in many tutorials and app frameworks | Easy; often **behind** the best open models on public boards; data leaves your box |
| **Voyage** (`voyage-3`, domain variants) | Strong retrieval APIs; finance / legal SKUs | Vendor lock-in; re-embed if you leave |
| **Cohere** Embed v3 / v4 | Multilingual, good docs, rerank in the same catalog | Same lock-in |
| **Google Gemini Embedding** (`gemini-embedding-001` and successors) | Competitive hosted quality in 2025–2026 write-ups | GCP-centric |
| **Azure OpenAI embeddings** | Same OpenAI models, enterprise contract, region control | Still a hosted dependency |

```python
# pip install openai
from openai import OpenAI
client = OpenAI()  # needs OPENAI_API_KEY

resp = client.embeddings.create(
    model="text-embedding-3-small",
    input="Patient developed a rash after starting amoxicillin.",
)
vec = resp.data[0].embedding   # list[float]
```

For PHI / hospital notes, **self-host** (BGE-M3, Qwen3-Embedding, TEI) is often the constraint, not MTEB rank.

---

### Embedding libraries

The **library** is the Python (or HTTP) wrapper. The **method** is the algorithm or checkpoint. Do not confuse `sentence-transformers` (a library) with SBERT (a method the library popularized).

| Library | What you use it for | Install / import |
| --- | --- | --- |
| **scikit-learn** | TF–IDF, CountVectorizer, HashingVectorizer | `sklearn.feature_extraction.text` |
| **gensim** | Word2Vec, fastText, Doc2Vec, some GloVe downloads | `pip install gensim` |
| **spaCy** | Pipeline + static or Transformer token vectors for NER / parse | `pip install spacy` + a model pack |
| **Hugging Face `transformers`** | Load any encoder; you pool hidden states yourself | `AutoModel`, `AutoTokenizer` |
| **`sentence-transformers`** | **Default local library** for SBERT, E5, BGE, GTE, Qwen3-Embedding, MiniLM | `SentenceTransformer("…").encode` |
| **FlagEmbedding** | First-class **BGE / BGE-M3** dense, sparse, ColBERT-style | see [BGE-M3](#flagembedding-and-bge-m3) |
| **openai / voyageai / cohere / google-genai** | Hosted embed APIs | vendor SDK |
| **Hugging Face TEI, vLLM, SGLang, Ollama** | **Serve** an open embedder over HTTP | ops layer, not a training API |
| **NumPy / PyTorch** | The actual arrays; cosine is `normalize` then `@` | already in this doc |

```python
# Same idea, three wrappers
# 1) sklearn lexical
from sklearn.feature_extraction.text import TfidfVectorizer
X = TfidfVectorizer().fit_transform(["rash after amox", "bp at goal"])

# 2) sentence-transformers dense
from sentence_transformers import SentenceTransformer
E = SentenceTransformer("BAAI/bge-m3").encode(["rash after amox"], normalize_embeddings=True)

# 3) FlagEmbedding hybrid-capable
from FlagEmbedding import BGEM3FlagModel
out = BGEM3FlagModel("BAAI/bge-m3").encode(["rash after amox"], return_dense=True, return_sparse=True)
```

---

### Indexes (where vectors live)

An embedder **produces** vectors. An **index** **stores** them and returns nearest neighbors.

| Store | Role |
| --- | --- |
| **NumPy matrix** | Fine for thousands of notes; `D @ q` after L2-normalize |
| **FAISS** (Meta) | Local / server ANN; the usual “serious but self-hosted” index |
| **Chroma, LanceDB** | Lightweight embedded DBs for apps and notebooks |
| **Qdrant, Weaviate, Milvus** | Open vector databases with filters and hybrid |
| **Pinecone** and cloud siblings | Hosted vector DB |

The index does not fix a bad embedder. It also cannot mix dimensions or mix models. Re-embed the corpus when you change the checkpoint.

---

### Comparison of embedding methods

**Status** is about **default use in 2026**, not “was this paper important.” Teaching and ablations still use rows marked out of favor.

| Method | Kind | Typical use | Strengths | Weaknesses | Status |
| --- | --- | --- | --- | --- | --- |
| [One-hot / bag-of-words](#bag-of-words) | Sparse, fixed | Teaching; crude features | Trivial, interpretable | No order, no meaning, huge | **Out of favor** except as a baseline |
| [TF–IDF](#tf-idf) | Sparse, fixed | Text **classification** features; simple search | Fast, no GPU, rare words pop | Paraphrase fails; not a RAG default | **Mixed** — in favor as a *baseline*, not as the only retrieve |
| [BM25](#sparse-lexical-methods) | Sparse lexical ranker | Keyword search; hybrid RAG | Exact terms, mature infra | Same synonym problem | **In favor** as the lexical half of hybrid |
| [Word2Vec](#static-fixed-neural-embeddings) | Static dense word | Word similarity, old features | Cheap, classic geometry | One sense per word; weak sentences | **Out of favor** for retrieve |
| [GloVe](#static-fixed-neural-embeddings) | Static dense word | Same as Word2Vec | Good pretrained tables | Same limits; fewer new trainings | **Out of favor** for retrieve |
| [fastText](#static-fixed-neural-embeddings) | Static + subword | Typos, morphology, low resource | OOV words get vectors | Still not contextual | **Mixed** — useful niche, not RAG |
| [Doc2Vec](#static-fixed-neural-embeddings) | Static doc vector | Older document similarity | Simple "one vec per doc" | Beaten by SBERT-class models | **Out of favor** |
<!-- “one vec per doc”
-->
| [ELMo](#contextual-and-sentence-embeddings) | Contextual token | History of contextual NLP | First widely used contextual | LSTM-era; superseded | **Out of favor** |
| [Raw BERT `[CLS]` / mean pool](#contextual-and-sentence-embeddings) | Contextual, **not** retrieve-tuned | People still try this once | You already have BERT | Poor cosine search | **Out of favor** (a known foot-gun) |
| [Universal Sentence Encoder](#contextual-and-sentence-embeddings) | Early sentence encoder | Old TF Hub tutorials | Easy historically | Behind current retrievers | **Out of favor** |
| [SBERT / MiniLM](#contextual-and-sentence-embeddings) | Sentence, cosine-trained | English baseline, clustering, STS | Tiny, local, well documented | Short context; weaker multilingual | **In favor** as a *starter*, not SOTA |
| [E5 / GTE / Nomic / Jina](#retrieval-oriented-embedders) | Retrieval-tuned dense | Open RAG without BGE | Strong boards, long-context options | Pick one and stay; cards differ | **In favor** |
| [BGE-M3](#flagembedding-and-bge-m3) | Dense + sparse + multi-vector | Multilingual / long-note RAG | One model, hybrid, MIT-ish card | Not always #1 on MTEB vs 8B models | **In favor** (common production default) |
| [Qwen3-Embedding](#retrieval-oriented-embedders) | Retrieval-tuned dense | High-quality open retrieve, long context | Leading open boards, 32k, size ladder | Needs more VRAM at 4B/8B | **In favor** (quality-first open pick) |
| [ColBERT / late interaction](#retrieval-oriented-embedders) | Multi-vector | High-recall / precise retrieve | Often beats single-vector on long text | Storage and latency | **In favor** when you can pay the cost |
| [SPLADE](#retrieval-oriented-embedders) | Learned sparse | Neural lexical retrieve | Exact-ish terms + some generalization | Heavier than BM25 | **In favor** in hybrid stacks |
| [OpenAI `text-embedding-3-*`](#hosted--api-embedding-models) | Hosted dense | Apps that already use OpenAI | Simple ops | Cost, PHI, often mid-board | **Mixed** — in favor for *convenience* |
| [Voyage / Cohere / Gemini embed](#hosted--api-embedding-models) | Hosted dense | Managed quality, vendor rerank | Strong APIs | Lock-in, egress, re-embed on exit | **In favor** if hosted is allowed |

---

### In favor vs out of favor

**In favor (defaults you will hear in 2026 RAG design reviews)**

- **Hybrid retrieve:** BM25 or learned-sparse **+** a dense model, optional **rerank**.
- **Retrieval-tuned** checkpoints (BGE-M3, Qwen3-Embedding, E5/GTE/Nomic), not “mean-pool BERT.”
- **`sentence-transformers`** (or FlagEmbedding / TEI) as the local API; vendor SDK if you must host off-box.
- **Same model for queries and documents** (unless the card says to prefix the query — older BGE did; M3 usually does not).
- **Chunking** on the order of a few hundred to a few thousand tokens, not a 40-page note as one vector — unless the model’s context is long *and* you measured it.
- **Self-host** when the text is PHI or cannot leave the network.

**Out of favor (do not start a new system here)**

- Word2Vec / GloVe / Doc2Vec / USE / InferSent as the **primary** retrieve model.
- Raw BERT `[CLS]` as a “sentence embedding.”
- [Bag-of-words](#bag-of-words) as anything but a homework or ablation.
- Mixing two embedders in one index.
- Treating Inbox-style **MTEB rank** as a substitute for an eval on *your* notes ([Recall@k](#recallk), [nDCG](#normalized-discounted-cumulative-gain-ndcg), [context precision / recall](#ragas-metrics)).

**Still fine, with a label on the tin**

- [TF–IDF](#tf-idf) + logistic regression as a **tabular/text classifier** baseline (this notes doc does that before BGE).
- MiniLM for a laptop demo.
- Word2Vec/fastText in a course unit on static embeddings.
- OpenAI embeddings when the team already lives in that API and the data policy allows it.

---

### How to choose an embedder

```text
    Need exact tokens / codes?          →  BM25 or hybrid (do not drop lexical)
    Laptop English demo?                →  MiniLM via sentence-transformers
    Multilingual + long notes, local?   →  BGE-M3 (see dedicated page)
    Best open quality, have a GPU?      →  Qwen3-Embedding (0.6B → 8B)
    No GPU, policy allows a vendor?     →  OpenAI / Voyage / Cohere / Gemini
    PHI / air-gapped?                   →  self-host BGE-M3 or Qwen3; not a public API
    Precision on long passages?         →  late interaction (ColBERT or M3 multi-vector) + rerank
    Just classify tickets?              →  TF–IDF baseline first; then a small dense embedder as extra features
```

**Always:** embed the **train** corpus only when you are building a gold index for few-shot retrieve (do not leak held-out wording). That rule is the same as in [GAMEPLAN.md](GAMEPLAN.md) §4.

### Why it matters in ML

- Every [RAG](#rag) retrieve step *is* “embed query, nearest-neighbor in the index.”
- [K-NN](#k-nn) and [k-means](#k-means-clustering) on notes are only as good as this vector space.
- [BERTScore](#bertscore) and [answer similarity](#answer-similarity) are embedding metrics, not embedders you put in a vector DB.
- [Which Library When](#which-library-when) lists BGE-M3 as the RAG default; this page is how that default compares to everything else.

### Easy example

Same three notes, two spaces:

```text
    A  "rash after starting amoxicillin"
    B  "penicillin-class allergy; drug still on the list"
    C  "blood pressure at goal on current meds"

    TF–IDF / Word2Vec   →  A near B only if they share tokens (amoxicillin / penicillin may not)
    BGE-M3 / SBERT      →  A near B (same clinical event); C far away
```

That gap — **string overlap vs meaning** — is the whole reason semantic embedders replaced static word tables for search.

---

## FlagEmbedding and BGE-M3

[← Back to Contents](#contents)

### What it is

This page is the **BGE-M3 deep dive**. For the survey of methods, libraries, and what is in favor, see [Text Embeddings](#text-embeddings).

**FlagEmbedding** is a family of **text embedding** models (and the Python library that runs them) from **BAAI** (Beijing Academy of Artificial Intelligence). The brand name **BGE** means **B**AAI **G**eneral **E**mbedding. You give the model a sentence or a passage; it returns a list of numbers — a vector — so “nearby” in [cosine](#vectors-distance-and-cosine-similarity) means “similar meaning.”

**BGE-M3** is the flagship. The **M3** is the feature list, not a version number:

| M | Meaning | Why you care |
| --- | --- | --- |
| **Multi-lingual** | 100+ languages in one model | Mixed English / other-language notes; one index |
| **Multi-functionality** | **Dense**, **sparse**, and **multi-vector** retrieval from the same checkpoint | Hybrid search without three separate models |
| **Multi-granularity** | Short queries *and* long passages (up to **8192** tokens) | Full discharge summaries, not only one-liners |

**Three ways M3 can score “is this the right chunk?”**

```text
    Dense        →  one vector per text; cosine / dot product
                    (classic vector DB / [RAG](#rag) retrieve)

    Sparse       →  learned word weights (a neural cousin of BM25)
                    good when exact terms matter (“amoxicillin”, an MRN-style token)

    Multi-vector →  many vectors per text (ColBERT-style late interaction)
                    slower, often more precise on long notes
```

You can use **one** mode or **hybrid** (e.g. dense + sparse) and fuse the ranks.

**Plain English:** older embedders give you one GPS coordinate per paragraph. M3 can also underline the *words* that should match and, if you want, compare the paragraph in finer pieces. That is why teams pick it for RAG over a generic “embed this sentence” model.

**Minimal dense retrieval** (the usual first path):

```python
# pip install FlagEmbedding
from FlagEmbedding import BGEM3FlagModel
import numpy as np

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

docs = [
    "Patient developed a rash after starting amoxicillin.",
    "Blood pressure remains at goal on current antihypertensives.",
    "Suspected penicillin-class allergy; amoxicillin still on the list.",
]
query = "active antibiotic despite a documented rash"

out_docs = model.encode(docs, return_dense=True)
out_q = model.encode([query], return_dense=True)

D = np.asarray(out_docs["dense_vecs"])   # shape (3, dim)
q = np.asarray(out_q["dense_vecs"])[0]   # shape (dim,)

# cosine similarity (vectors page)
D_n = D / np.linalg.norm(D, axis=1, keepdims=True)
q_n = q / np.linalg.norm(q)
scores = D_n @ q_n
for text, s in sorted(zip(docs, scores), key=lambda t: -t[1]):
    print(round(float(s), 3), text)
```

Expect the two amoxicillin / allergy notes to outrank the blood-pressure note. That ranking *is* the retrieve step in [RAG](#rag).

**Same model, sparse + multi-vector** (when you need them):

```python
out = model.encode(
    docs,
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=True,
)
print(out["dense_vecs"][0][:8])          # first 8 numbers of doc 0
print(list(out["lexical_weights"][0].items())[:5])  # token → weight
# out["colbert_vecs"][0]  →  several vectors for that one note
```

**Hugging Face / sentence-transformers** (dense only, if you already live there):

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-m3")
emb = model.encode(["query text", "passage text"], normalize_embeddings=True)
# emb[0] @ emb[1]  is cosine when vectors are L2-normalized
```

Store `emb` in a vector index (FAISS, Chroma, Pinecone, …) keyed by note ID and span offsets — the same pattern as “embed train gold, retrieve neighbors” in an annotation pipeline.

**Older BGE models** (e.g. `bge-large-en-v1.5`) sometimes want a **query prefix** such as `Represent this sentence for searching relevant passages:`. **BGE-M3** is usually encoded the same way for queries and passages; check the model card if you swap checkpoints.

### Why it matters in ML

- The retrieve half of [RAG](#rag) is only as good as the embedder. M3 is a strong open default for **mixed-language, long-document** search.  
- Dense-only is enough to start; sparse/hybrid helps when a rare drug name must match exactly.  
- Same [cosine](#vectors-distance-and-cosine-similarity) geometry as the vectors page — the model just learned a space where “rash after amoxicillin” sits near “penicillin allergy.”  
- Evaluate retrieve with [Recall@k](#recallk), [nDCG](#normalized-discounted-cumulative-gain-ndcg), [context precision / recall](#ragas-metrics) — not with generation fluency.

### Easy example

You have gold-annotated safety notes. Embed each **train** span. A new unlabeled note comes in:

```text
    new note  →  BGE-M3 dense vector
              →  cosine vs the gold index
              →  top-3 similar annotated examples
              →  inject into a prompt  (few-shot RAG)
```

That is FlagEmbedding as **k-NN in meaning-space**, not in urgency-and-word-count space.

---

## RAG

[← Back to Contents](#contents)

### What it is

**RAG** (**R**etrieval-**A**ugmented **G**eneration) connects an LLM to an external knowledge source at query time.

```text
    1. Retrieve  →  find relevant chunks (vector search, keyword, hybrid)
                    — often [BGE-M3](#flagembedding-and-bge-m3) or another model from [Text Embeddings](#text-embeddings)
    2. Augment   →  put those chunks into the prompt as context
    3. Generate  →  LLM answers using that context
```

### Why it matters

- Grounds answers in **your** docs (less hallucination than “model memory” alone).
- Updates knowledge by changing the index — no full retrain.
- Evaluated with frameworks like [RAGAS](#ragas-metrics).
- In the [capability stack](#ai-capability-levels-06), this is **Level 2** (contextual enhancement).

### Easy example

```text
    User:  What is our refund policy?

    Retrieve:  policy.pdf chunk about refunds
    Generate:  answer citing that chunk
```

---

## GraphRAG

[← Back to Contents](#contents)

### What it is

**GraphRAG** is RAG that uses a **knowledge graph** (entities + relationships), not only flat text chunks in a vector store.

```text
    Vector RAG   →  “similar text to the query”
    GraphRAG     →  “related entities / paths in a graph” (+ often text too)
```

Useful when answers need **multi-hop** reasoning (A linked to B linked to C) or structured relationships that pure similarity search misses.

### Easy example

```text
    Question:  Which vendors supply parts used in Product X?

    Graph:  Product X → uses Part → supplied by Vendor
    Traverse edges, then generate an answer from those nodes/docs
```

---

## AI Capability Levels (0–6)

[← Back to Contents](#contents)

### What it is

A practical **maturity stack** for building AI systems — from data foundations up through multi-agent collaboration. Higher levels usually depend on solid lower levels (especially Level 0 data).

```text
    Level 6  Multi-agent systems
    Level 5  Single-agent systems
    Level 4  Grounding and evaluation
    Level 3  Tuning for specificity (agent-ready LLMs)
    Level 2  Contextual enhancement (RAG)
    Level 1  Select / prompt / serve models
    Level 0  Prepare data for AI (data foundation)
```

### Level 0 — Prepare data for AI consumption (data foundation)

The essential starting point. Focuses on acquiring, generating (including **synthetic data**), cleaning, curating, preparing, and **governing** the data needed for AI. Addresses data **quality**, **relevance**, **licensing**, and **accessibility**.

Without a solid data foundation, higher levels are difficult to achieve.

```text
    Acquire / generate → clean → curate → prepare → govern
         ↑ quality, relevance, licensing, access
```

### Level 1 — Select model(s) and prompt/serve models

Entry-level interaction. Involves selecting suitable **pretrained foundation models**, designing effective prompts (**prompt engineering**) to elicit desired responses, and deploying (**serving**) these models — often via APIs — for basic tasks such as content generation or Q&A based on the model’s inherent knowledge.

**Tool use** via basic [function / tool calling](#tool-calling) might start here and later evolve into agents-as-tools or full-fledged agents ([Level 5](#level-5--single-agent-systems)).

```text
    Choose model → craft prompts → serve (API) → basic generation / Q&A
                         ↓
              optional early function calling
```

### Level 2 — Contextual enhancement (RAG)

Overcoming model limitations by providing **external context**. [RAG](#rag) techniques are central: dynamically fetching relevant information from specified external knowledge sources (corporate documents or databases) to **augment the prompt** and improve accuracy and relevance of the LLM’s output.

This is a crucial step toward more factual and useful AI responses.

**Example:** a chatbot using RAG to pull the latest policy details from an internal knowledge base before answering an employee’s question.

```text
    Query → retrieve from knowledge base → augment prompt → generate
```

See also [GraphRAG](#graphrag) when relationships / multi-hop structure matter.

### Level 3 — Tuning for specificity (agent-ready LLMs)

Adapting models for specific needs. This involves **fine-tuning** pretrained models using domain-specific or proprietary data. Techniques range from **parameter-efficient fine-tuning (PEFT)** methods such as **LoRA** or adaptor tuning (modifying only a small part of the model) to **full fine-tuning (FFT)** (retraining more substantial parts).

The goal is to specialize the model’s knowledge, terminology, style, or behavior — making it more suitable for specialized agent roles.

**Example:** tuning a model on enterprise sales data so an agent can better understand sales-specific jargon and context.

```text
    Pretrained model + domain data
         → PEFT (LoRA / adapters)  or  FFT
         → specialized, agent-ready LLM
```

### Level 4 — Grounding and evaluation

Building **trust and reliability**. Incorporates mechanisms to **ground** outputs in verifiable facts, often by linking responses back to source data retrieved via RAG (providing **citations**). Implements robust **evaluation** frameworks and metrics to continuously monitor performance, accuracy, fairness, bias, and safety — ensuring alignment with responsible AI principles.

**Example:** a financial analysis agent providing summaries with clear references to the specific financial reports used.

Related metrics in this TOC: Faithfulness, Groundedness, Citation Accuracy / Completeness, [RAGAS](#ragas-metrics), Safety metrics.

```text
    Answer + citations to retrieved sources
    + ongoing eval (accuracy, bias, safety, faithfulness)
```

### Level 5 — Single-agent systems

The emergence of true [agentic AI](#agentic-ai). Architectures are built around a **single, coordinated AI agent** (often orchestrated by an LLM) capable of multi-step reasoning, planning, interacting with tools (reliably invoked via [function calling](#tool-calling) or potentially discovered via [MCP](#mcp-model-context-protocol)), and executing tasks **autonomously** to achieve a goal.

Mature **LLMOps / AgentOps** practices for monitoring, logging, and managing the agent life cycle are essential here.

**Example:** an autonomous travel planning agent interacting with flight and hotel APIs to book a trip based on user preferences.

```text
    Goal → plan → act (tools / MCP) → observe → loop → result
              + AgentOps (monitor, log, manage lifecycle)
```

See also [ReAct](#react) and [Chain-of-Thought](#chain-of-thought-cot).

### Level 6 — Multi-agent systems

The forefront of current development. Involves **multiple, often specialized, agents** collaborating, coordinating, communicating (potentially using [A2A](#a2a-agent-to-agent) protocols), and potentially negotiating to tackle complex problems that exceed a single agent’s capabilities.

Requires sophisticated architectures for inter-agent communication, task allocation, conflict resolution, and orchestration. See [Multi-Agent Systems](#multi-agent-systems).

**Example:** a supply chain optimization system where inventory agents, logistics agents, and forecasting agents collaborate (perhaps via A2A) to respond dynamically to disruptions.

```text
    Agent A ⇄ Agent B ⇄ Agent C   (A2A / shared orchestration)
         specialize → allocate tasks → resolve conflicts → deliver
```

### Why it matters

- Clarifies **what to build next** (don’t jump to multi-agent before data, RAG, and eval are solid).
- Maps cleanly onto this TOC: [RAG](#rag) (L2), fine-tuning concepts (L3), grounding/eval metrics (L4), [Agentic AI](#agentic-ai) (L5), [Multi-Agent](#multi-agent-systems) / [A2A](#a2a-agent-to-agent) (L6).

---

## Agentic AI

[← Back to Contents](#contents)

### What it is

**Agentic AI** means systems that don’t only answer once — they **plan**, **use tools**, **observe results**, and **loop** until a goal is met (or they stop). In the [capability stack](#ai-capability-levels-06), this is primarily **Level 5** (single-agent), with collaboration at **Level 6**.

```text
    Chatbot:   question → one answer
    Agent:     goal → plan → act (tools) → observe → repeat → final result
```

Related ideas in this TOC: [AI Capability Levels (0–6)](#ai-capability-levels-06), [ReAct](#react), [Tool Calling](#tool-calling), [Multi-Agent Systems](#multi-agent-systems), [MCP](#mcp-model-context-protocol), [A2A](#a2a-agent-to-agent).

---

## Multi-Agent Systems

[← Back to Contents](#contents)

### What it is

A **multi-agent system** uses **several** specialized agents that collaborate (or compete) instead of one monolithic agent.

```text
    Examples of roles:
      Researcher  →  searches / retrieves
      Coder       →  writes and runs code
      Critic      →  reviews quality
      Orchestrator →  routes work and decides when to stop
```

### Why it matters

- Specialization can beat one general prompt.
- Needs clear protocols for messaging, handoffs, and shared state ([A2A](#a2a-agent-to-agent) is one approach).
- In the [capability stack](#ai-capability-levels-06), this is **Level 6**.

---

## ReAct

[← Back to Contents](#contents)

### What it is

**ReAct** (**Reas**on + **Act**) is a prompting / agent pattern that interleaves:

1. **Thought** — reason about the current state  
2. **Action** — call a tool (search, calculator, API, …)  
3. **Observation** — read the tool result  
4. Repeat until ready to answer  

```text
    Thought:  I need the population of France
    Action:   search("population of France")
    Observation:  ~68 million
    Thought:  I can answer now
    Final answer:  about 68 million
```

This is a core recipe behind many [agentic](#agentic-ai) systems.

---

## Tool Calling

[← Back to Contents](#contents)

### What it is

**Tool calling** (function calling) lets the model emit a structured request to run an external function — search, database query, code execution, calendar API, etc. — then continue with the result.

```text
    User → Model chooses tool + args → Tool runs → Result back to model → Answer
```

Agents are largely “LLM + tool calling + a loop.” Protocols like [MCP](#mcp-model-context-protocol) standardize how tools are exposed.

---

## Chain-of-Thought (CoT)

[← Back to Contents](#contents)

### What it is

**Chain-of-Thought** prompting asks the model to show **intermediate reasoning steps** before the final answer (“think step by step”).

```text
    Direct:     "Answer: 42"
    CoT:        "First … Then … Therefore: 42"
```

Helps multi-step math and logic. [ReAct](#react) extends this idea by pairing reasoning with **actions**, not only internal thoughts.

---

## MCP (Model Context Protocol)

[← Back to Contents](#contents)

### What it is

**MCP** (**M**odel **C**ontext **P**rotocol) is an open standard for connecting AI apps/agents to **tools and data sources** in a consistent way (files, APIs, browsers, databases, etc.).

```text
    Without MCP:  custom glue code per tool per app
    With MCP:     host ↔ MCP servers that expose tools/resources/prompts
```

Think of it as **USB-C for model context**: one protocol, many servers. Complements agent patterns; it does not replace [ReAct](#react) — it standardizes the tool side.

---

## A2A (Agent-to-Agent)

[← Back to Contents](#contents)

### What it is

**A2A** (**A**gent-**t**o-**A**gent) is a protocol (notably associated with Google’s A2A effort) for **agents talking to other agents** — discovery, task handoff, status, and results — across different frameworks/vendors.

```text
    MCP   →  agent ↔ tools / data
    A2A   →  agent ↔ agent
```

### Why it matters

In [multi-agent systems](#multi-agent-systems), you need a shared language for “please do this task” and “here’s my result,” not only shared tools.

---

## Evaluation Metrics

[← Back to Contents](#contents)

Classic scores for **classification** (and related prediction tasks), built from the confusion-matrix counts. For **numbers** (regression), use [MSE](#mean-squared-error-mse) / RMSE / MAE and [R-squared](#r-squared) — not [accuracy](#accuracy).

```text
                    Predicted Positive    Predicted Negative
    Actual Positive      TP                    FN
    Actual Negative      FP                    TN
```

On the patient-safety ticket classifier, **positive** means “this ticket is a patient-safety signal.” If positives are rare, do not lead with [accuracy](#accuracy). Use [precision](#precision), [recall](#recall), [F1](#f1-score) / [F2](#f2-score) at a chosen [threshold](#precisionrecall-tradeoff), plus [PR AUC](#pr-auc) as the primary threshold-independent metric and [ROC AUC](#roc-auc) as a secondary ranking metric. See [class imbalance](#class-imbalance) and [evaluating the Keras classifier](#evaluating-the-keras-classifier).

---

## Accuracy

[← Back to Contents](#contents)

### What it is

**Accuracy** is the fraction of predictions that are correct.

```text
    Accuracy  =  (TP + TN) / (TP + TN + FP + FN)
```

**In practical terms:** out of everything the model scored, what share did it get **right** — both the “yes” calls that were truly yes (**TP**) and the “no” calls that were truly no (**TN**)? The denominator is simply **all** predictions (right or wrong).

**Example 1 — email spam filter**

```text
    100 emails:  40 spam, 60 not spam
    Model results:  TP=35,  FN=5,  TN=55,  FP=5

    Accuracy  =  (35 + 55) / 100  =  0.90
    →  90% of emails were labeled correctly (spam or not).
```

**Example 2 — medical test (disease vs healthy)**

```text
    200 patients:  20 sick, 180 healthy
    Test results:  TP=18,  FN=2,  TN=170,  FP=10

    Accuracy  =  (18 + 170) / 200  =  0.94
    →  94% of patients got the right call — but see the caveat below:
        missing 2 sick people still matters more than the headline %.
```

**Example 3 — digit classifier (0–9, “correct class” counts)**

```text
    1,000 handwritten digits
    Correct predictions:  970
    Wrong predictions:     30

    Accuracy  =  970 / 1000  =  0.97
    →  Same idea without spelling out TP/TN: share of labels that match the truth.
```

### Caveat

Misleading on **[imbalanced](#class-imbalance)** data. If 90–95% of hospital IT tickets are *not* patient-safety signals, always predicting “not a signal” is 90–95% accurate and detects **zero** safety events. Prefer [precision](#precision) / [recall](#recall) / [F1](#f1-score) / [F2](#f2-score) on the rare class, and [PR AUC](#pr-auc) as the headline ranking metric. If the *training* counts are the problem, see [SMOTE](#smote).

**Worked ticket example.** 1,000 tickets:

```text
    50  actual patient-safety signals
    950 actual negatives

    Classifier:  TP=40  FN=10  FP=90  TN=860

    Accuracy  =  (40 + 860) / 1000  =  0.90
```

90% accuracy is *lower* than the 95% a useless all-negative classifier would get. The real classifier is still useful: it finds 40 of the 50 safety signals. Accuracy hid that. Full walk-through: [class imbalance](#class-imbalance).

---

## Class Imbalance

[← Back to Contents](#contents)

### What it is

**Class imbalance** means one label is much more common than the other. On hospital IT tickets, about **90–95%** may be negative: they are not patient-safety signals.

If only 5% of tickets are positive, a classifier that predicts **every** ticket as negative obtains **95% [accuracy](#accuracy)** and detects **no** safety signals. Accuracy is therefore misleading and should not be the primary metric.

**Worked example — 1,000 tickets**

```text
    50  actual patient-safety signals
    950 actual negatives

    The classifier:
        correctly detects 40 signals          TP = 40
        misses 10 signals                     FN = 10
        incorrectly flags 90 negative tickets FP = 90
        correctly rejects 860 negatives       TN = 860
```

```text
                    Predicted Positive    Predicted Negative
    Actual Positive      40                     10
    Actual Negative      90                    860
```

```text
    Accuracy   =  (40 + 860) / 1000  =  90%
    Precision  =  40 / (40 + 90)     =  30.8%     [precision](#precision)
    Recall     =  40 / (40 + 10)     =  80%       [recall](#recall)
    F1         ≈  44.5%                           [F1](#f1-score)
    F2         ≈  60.6%                           [F2](#f2-score)
```

90% accuracy is worse than the 95% of the all-negative dummy. The real classifier is still the useful one: it finds 40 of 50 signals. That is why you lead with precision, recall, F-scores, and [PR AUC](#pr-auc), not accuracy.

**Training implication.** Imbalance is also an [overfitting](#overfitting-and-generalization) risk: the net can memorize the few positives. Use stratified train / val / test splits so each slice keeps a similar positive rate. [SMOTE](#smote) (train only) or class weights can help the *optimizer*; they do not make accuracy a good headline.

### Why it matters in ML

- Rare events are the default in fraud, disease screening, and patient-safety queues.  
- A 95% accurate model can be a model that never fires.  
- [ROC AUC](#roc-auc) can look strong on the same data because the false-positive rate divides by the huge negative count; [PR AUC](#pr-auc) makes the false-alert burden visible.

### Easy example

Same 1,000 tickets, two “models”:

```text
                    Accuracy   Recall on signals   Alerts sent
    Always “No”        95%            0%               0
    Real classifier    90%           80%             130
```

Only the second one is a detector. Translate it for stakeholders: it identifies 40 of every 50 signals, misses 10, and sends reviewers 130 tickets, of which 40 are genuine.

---

## Precision

[← Back to Contents](#contents)

### What it is

**Precision** (positive-class precision) asks: of all tickets classified as patient-safety signals, what proportion really are patient-safety signals?

**Mnemonic:** Precision — of all **P**ositive results, how many of the **P**ositives are real.

```text
    Precision  =  TP / (TP + FP)
```

High precision → few false alarms. Low precision creates extra expert-review workload.

### Easy example

```text
    Spam filter flags 10 emails; 8 are truly spam
    →  Precision = 8/10 = 0.80
```

**Patient-safety tickets** (same counts as [class imbalance](#class-imbalance)):

```text
    TP = 40    FP = 90

    Precision  =  40 / (40 + 90)  =  40 / 130  =  30.8%
```

The classifier generates **130 alerts**, but only 40 are genuine. About three out of every ten alerts are correct. That is operationally important: reviewers spend most of their time on false alarms.

---

## Recall

[← Back to Contents](#contents)

### What it is

**Recall** (also called **sensitivity** or the **true-positive rate**) asks: of all genuine patient-safety signals, what proportion did the classifier detect?

```text
    Recall  =  TP / (TP + FN)
```

High recall → few misses. Recall is especially important when failing to identify a patient-safety signal is costly.

### Easy example

```text
    20 real spam emails; filter catches 16
    →  Recall = 16/20 = 0.80
```

**Patient-safety tickets:**

```text
    TP = 40    FN = 10

    Recall  =  40 / (40 + 10)  =  80%
```

The classifier detects 80% of the genuine signals and misses 20%.

[Precision](#precision) and recall measure different things:

- **Precision** — how trustworthy the alerts are.
- **Recall** — how completely the system finds the genuine safety signals.

A system can obtain **100% recall** by flagging every ticket, but its precision would be only 5% when the positive prevalence is 5%. Therefore recall should not be evaluated alone.

---

## Precision–Recall Tradeoff

[← Back to Contents](#contents)

### What it is

The classifier normally assigns each ticket a **score between 0 and 1**. A **threshold** converts that score into a positive or negative prediction.

Raising the decision threshold (more conservative “positive” calls) usually **raises precision** and **lowers recall**. Lowering it does the opposite.

```text
    Lower threshold  →  flags more tickets  →  ↑ recall, ↑ false positives, usually ↓ precision
    Higher threshold →  flags fewer tickets →  ↓ recall, ↓ false positives, usually ↑ precision
```

**Same classifier, different thresholds** (50 genuine signals in the set):

```text
    Threshold    TP     FP     Precision    Recall
       0.90      12      3       80%         24%
       0.70      30     30       50%         60%
       0.50      40     90       30.8%       80%
       0.40      44    156       22%         88%
       0.20      48    352       12%         96%
```

There is no universally correct threshold. Pick it on **validation** data from the relative costs of missed signals, false alerts, and available reviewer capacity. Disease screening often favors recall (or [F2](#f2-score)); spam blocking often favors precision. The [PR AUC](#pr-auc) summarizes the whole curve; the deployed threshold is a separate operational choice.

---

## F1 Score

[← Back to Contents](#contents)

### What it is

**F1** blends **precision** and **recall** into one score. The blend is called a **harmonic mean**.

**Harmonic mean:**  
Think of two test scores. A **normal average** adds them and divides by 2. A **harmonic mean** is a stricter average: if one score is awful, the combined score stays low — even if the other score is perfect.

**Why that matters for F1:** Precision = “when we say yes, are we right?” Recall = “did we catch the real yeses?” You want **both**. A model that never misses spam but also flags half your inbox (great recall, bad precision) should not get a glowing single score. Harmonic mean keeps F1 honest.

```text
    F1  =  2 × (Precision × Recall) / (Precision + Recall)
```

**Real example — spam filters on the same inbox**

Suppose there are **40 spam** and **60 ham** emails. Three filters:

**Filter A — excellent**

```text
    Flags 40 spam, all correct; misses none
    Precision = 40 / 40 = 1.0
    Recall    = 40 / 40 = 1.0

    Normal average  =  (1.0 + 1.0) / 2
                    =  1.0

    F1  =  2 × (1.0 × 1.0) / (1.0 + 1.0)
        =  2 × 1.0 / 2.0
        =  1.0
```

**Filter B — never flags spam** (afraid of false alarms)

```text
    Flags nothing as spam → catches 0 of the 40 spam
    Precision = 1.0   (no false alarms — it never cried wolf)
    Recall    = 0.0   (missed every spam email)

    Normal average  =  (1.0 + 0.0) / 2
                    =  0.5          ← looks “halfway fine”

    F1  =  2 × (1.0 × 0.0) / (1.0 + 0.0)
        =  2 × 0.0 / 1.0
        =  0.0          ← harmonic mean: one side failed, so F1 fails
```

**Filter C — pretty good, not perfect**

```text
    Correct spam flags TP = 24
    False alarms     FP =  6
    Missed spam      FN = 16

    Precision = 24 / (24 + 6)  = 24 / 30 = 0.80
    Recall    = 24 / (24 + 16) = 24 / 40 = 0.60

    Normal average  =  (0.80 + 0.60) / 2
                    =  1.40 / 2
                    =  0.70

    F1  =  2 × (0.80 × 0.60) / (0.80 + 0.60)
        =  2 × 0.48 / 1.40
        =  0.96 / 1.40
        ≈  0.686  (about 0.69)
```

Normal average said 0.70; F1 lands a bit closer to the weaker score (recall 0.60). Prefer F1 (or [PR AUC](#pr-auc)) over [accuracy](#accuracy) when classes are [imbalanced](#class-imbalance).

**Patient-safety tickets** (precision 30.8%, recall 80%):

```text
    F1  =  2 × (0.308 × 0.80) / (0.308 + 0.80)
        =  2 × 0.2464 / 1.108
        ≈  0.445   (44.5%)
```

F1 penalizes a model when either precision or recall is weak. It is useful for comparing classifiers when false positives and false negatives both matter. If missing a signal is substantially worse than an extra false alert, use [F2](#f2-score) instead.

---

## F2 Score

[← Back to Contents](#contents)

### What it is

**F2** also combines [precision](#precision) and [recall](#recall), but gives **recall more importance**. [F1](#f1-score) weights them equally.

```text
    F2  =  5 × (Precision × Recall) / ((4 × Precision) + Recall)
```

The “2” in F2 is the β in the general F-β score: recall is treated as **β² = 4** times as important as precision.

### Easy example

Same patient-safety counts (precision 30.8%, recall 80%):

```text
    F2  =  5 × (0.308 × 0.80) / ((4 × 0.308) + 0.80)
        =  5 × 0.2464 / (1.232 + 0.80)
        =  1.232 / 2.032
        ≈  0.606   (60.6%)
```

F2 is higher than F1 (44.5%) on the same model because the strong recall is rewarded. That may be appropriate for a patient-safety **screening** application when missing a genuine signal is substantially worse than sending reviewers an extra false alert. Choosing F2 is an explicit operational decision that recall matters more than precision. Tune the [threshold](#precisionrecall-tradeoff) on validation to the score you actually care about.

---

## PR AUC

[← Back to Contents](#contents)

### What it is

**PR AUC** is the **Area Under the Precision–Recall Curve**.

Build the curve by evaluating the classifier at many [thresholds](#precisionrecall-tradeoff) and plotting:

```text
    horizontal axis  →  Recall
    vertical axis    →  Precision
```

The curve answers a practical question: as the system tries to find a larger share of patient-safety signals, how much [precision](#precision) can it keep?

- High threshold → few, highly reliable alerts; many signals missed.
- Low threshold → nearly every signal caught; many false alerts.

**PR AUC** summarizes the whole curve as one number. A high PR AUC means the classifier can retrieve a large proportion of positives while keeping comparatively strong precision.

PR AUC does **not** pick the deployed threshold. Two models can have different PR AUC values, and you still have to evaluate the operating point separately on validation data.

**Random baseline.** The random PR AUC is about the **positive-class prevalence**. If 5% of tickets are positive, random ranking has expected precision ≈ 5%, so the baseline is near **0.05**. A PR AUC of 0.45 would be substantially better than random in that setting.

**Prevalence dependence.** The same model can have different PR AUC values at hospitals where signals occur at different rates. Always report PR AUC **with the positive-class prevalence**.

**Average Precision (AP)** is another common summary of the same curve. AP and trapezoidal PR AUC are closely related but not always numerically identical — do not treat them as interchangeable without saying which one you computed.

### Why it matters in ML

- Directly about precision and recall, so false-alert burden is visible.  
- Especially useful when positives are rare — see [class imbalance](#class-imbalance) and the comparison with [ROC AUC](#roc-auc).  
- Primary **threshold-independent** metric for the ticket safety classifier.

### Easy example

At 5% prevalence, random ranking sits near 0.05. A model with PR AUC **0.45** is far above that floor even if its [ROC AUC](#roc-auc) is only modestly above 0.50. The curve still does not tell you whether to ship threshold 0.50 or 0.20 — that is a reviewer-capacity decision.

---

## ROC AUC

[← Back to Contents](#contents)

### What it is

**ROC AUC** is the **Area Under the Receiver Operating Characteristic Curve**.

The ROC curve plots:

```text
    horizontal axis  →  False-positive rate   FPR = FP / (FP + TN)
    vertical axis    →  True-positive rate    TPR = Recall = TP / (TP + FN)
```

Using the 1,000-ticket example:

```text
    FPR  =  90 / (90 + 860)  =  9.5%
```

At threshold 0.50, the ROC point says: the classifier detects **80%** of genuine safety signals while incorrectly flagging **9.5%** of genuinely negative tickets.

ROC AUC measures how well the model **ranks** positives above negatives across all thresholds. Probabilistic reading:

```text
    ROC AUC = 0.85  →  a random positive ticket scores higher than a
                       random negative ticket about 85% of the time
```

```text
    0.50  →  random ranking
    1.00  →  perfect ranking
```

ROC AUC is **not** [accuracy](#accuracy). It does not mean the model is correct on that percentage of tickets.

### Why ROC AUC can look too good on imbalanced data

The false-positive rate divides false positives by the **large** number of actual negatives. Example: 100,000 tickets, 5,000 positive, 95,000 negative. Recall 80%, FPR 5%:

```text
    True signals caught   =  5,000 × 0.80  =  4,000
    False alerts          =  95,000 × 0.05 =  4,750

    Precision  =  4,000 / (4,000 + 4,750)  =  45.7%
```

A 5% FPR sounds small, but it produces **more false alerts than true alerts**. That is why [PR AUC](#pr-auc) is often more operationally informative than ROC AUC when positives are rare.

### PR AUC versus ROC AUC

| | [PR AUC](#pr-auc) | ROC AUC |
| --- | --- | --- |
| Main question | When we retrieve signals, how pure is the alert list? | Does the model rank genuine signals above negatives? |
| Focus | Precision and recall | Recall vs false-positive rate |
| Random baseline | ≈ positive prevalence | 0.50 |
| Prevalence | Changes when class rates change | Less directly affected |
| Rare positives | False-alert burden is visible | Can look optimistic |

For the patient-safety classifier, treat **PR AUC as the primary threshold-independent metric** and ROC AUC as a **secondary** ranking / separation measure.

**Model comparison.** A DNN and LinearSVC might score:

```text
                  ROC AUC    PR AUC
    DNN             0.93       0.32
    LinearSVC       0.90       0.47
```

Looking only at ROC AUC suggests the DNN is stronger. The higher PR AUC says LinearSVC concentrates genuine signals nearer the top of the alert list with fewer negatives mixed in — often more useful for a human-review workflow. Full report checklist: [evaluating the Keras classifier](#evaluating-the-keras-classifier).

### Why it matters in ML

- Useful ranking diagnostic; easy to explain as “positives score higher than negatives.”  
- Do not ship from ROC AUC alone on a rare-event queue.  
- Always pair it with PR AUC, a confusion matrix, and the operating [threshold](#precisionrecall-tradeoff).

---

## Regression Metrics

[← Back to Contents](#contents)

Scores for **numbers** (price, minutes, a lab value). [Accuracy](#accuracy) / [F1](#f1-score) do not apply — there is no yes/no to count. The usual pair is **[MSE](#mean-squared-error-mse)** (how far off, in squared units) and **[R-squared](#r-squared)** (how much of the target’s spread the model explains).

---

## Mean Squared Error (MSE)

[← Back to Contents](#contents)

### What it is

**Mean Squared Error (MSE)** is the average of the squared gaps between a predicted number *ŷ* and the true number *y*:

```text
    MSE  =  (1 / n)  Σ  (ŷᵢ − yᵢ)²
```

- **yᵢ** — true value (list price, length of stay, …)  
- **ŷᵢ** — model’s prediction  
- Squaring: +3 and −3 count the same; a miss of 4 costs **more than twice** a miss of 2  

**RMSE** (root MSE) is √MSE — same ranking of models, but in the **original units** (“about $12k off” instead of “144 million squared dollars”). **MAE** is the average of |ŷ − y|: same units, less obsessed with outliers.

This formula is also the usual **[loss](#loss-functions)** for regression. As a **metric**, you compute it on a **held-out** set after training (or during `fit` as `val_loss`). Do not tune on the test MSE.

```text
    True stay (days):      3    5    8
    Model A predicts:      3    6    7     errors  0, +1, −1
    Model B predicts:      3    5   20     errors  0,  0, +12

    MSE_A  =  (0² + 1² + 1²) / 3  =  2/3  ≈  0.67
    MSE_B  =  (0² + 0² + 12²) / 3 =  144/3 =  48
```

B’s one huge miss dominates. That is the point of squaring.

| Score | Units | Sensitive to outliers? |
| --- | --- | --- |
| **MSE** | *y* squared | Yes |
| **RMSE** | same as *y* | Yes |
| **MAE** | same as *y* | Less than MSE |
| **[R-squared](#r-squared)** | unitless (usually 0–1) | Indirectly (via the leftover errors) |

In Python: `sklearn.metrics.mean_squared_error` (set `squared=False` for RMSE on older sklearn; newer API is `root_mean_squared_error`). Keras: `loss="mse"` / `metrics=["mse", "mae"]`.

### Why it matters in ML

- Default “how wrong is this **number**?” score. [Linear regression](#multiple-linear-regression) *is* “pick weights that minimize MSE on train.”  
- Do **not** use MSE on class IDs (0/1/2/…). That is a [classification](#classification-models) problem — use [cross entropy](#cross-entropy) / [log loss](#loss-functions), then [F1](#f1-score).  
- A smaller MSE is better **on the same target and same test rows**. You cannot compare MSE for “days” vs “dollars.” Use [R-squared](#r-squared) when you want a 0–1 style score, or RMSE/MAE when you want units a clinician can read.  
- Report test MSE, not train MSE — same [overfitting](#overfitting-and-generalization) rule as always.

### Easy example

House listed at **$300k**. Model A predicts $310k; model B predicts $200k. Same numbers as the [loss](#loss-functions) page:

```text
    MSE_A  =  (310k − 300k)²  =  100,000,000
    MSE_B  =  (200k − 300k)²  =  10,000,000,000
    RMSE_A ≈  $10k
    RMSE_B ≈  $100k
```

B is far worse. If most houses are $300k ± $15k, even A’s $10k RMSE is a sizable miss — MSE alone does not tell you that; [R-squared](#r-squared) (or a residual plot) does.

---

## R-squared

[← Back to Contents](#contents)

### What it is

**R-squared** (*R*², **coefficient of determination**) asks: compared with just predicting the **mean** of *y*, how much of the target’s [variance](#mean-variance-and-standard-deviation) did this model explain?

```text
    SS_res  =  Σ (yᵢ − ŷᵢ)²          leftover error (what MSE averages)
    SS_tot  =  Σ (yᵢ − ȳ)²           error of the “always guess ȳ” model
    ȳ       =  mean of the true y’s

    R²  =  1  −  SS_res / SS_tot
```

```text
    R² = 1    predictions match y exactly (on this set)
    R² = 0    no better than predicting the mean
    R² < 0    worse than the mean — the model is actively unhelpful
```

**Plain English:** If stay-length *y* jumps around a lot, a model can have a large [MSE](#mean-squared-error-mse) and still a decent *R*² (it caught the trend). If *y* barely moves, a tiny MSE can still be a poor *R*² (you did not beat “everyone stays 4 days”).

For **simple** linear regression (one *x*), *R*² equals the square of the Pearson [correlation](#correlation) between *x* and *y*. With **several** features it is “the same idea, for the fitted ŷ vs *y*” — not a single pairwise *r*.

**Adjusted *R*²** (optional): penalizes adding extra columns so a junk feature does not “buy” a higher *R*² on train. Prefer a held-out *R*² (or MSE) anyway.

In Python: `sklearn.metrics.r2_score(y_true, y_pred)`. Not a Keras training loss — you *minimize* MSE; you *report* *R*².

### Why it matters in ML

- Unitless, so you can say “this stay model explains 62% of the spread” without anyone converting dollars to days.  
- Complements [MSE](#mean-squared-error-mse): MSE is the raw miss; *R*² is the miss **relative to a dummy mean model**. Publish both.  
- High train *R*² + low test *R*² is [overfitting](#overfitting-and-generalization). Negative test *R*² means throw the model out — the mean was better.  
- Do **not** compute *R*² on a classification label. Use [accuracy](#accuracy) / [F1](#f1-score).

### Easy example

Three patients’ length of stay (days). Mean ȳ = 5.

```text
    y:      3     5     7
    ŷ:      4     5     6          errors  −1, 0, +1

    SS_res  =  1 + 0 + 1  =  2
    SS_tot  =  (3−5)² + (5−5)² + (7−5)²  =  4+0+4  =  8
    R²      =  1 − 2/8  =  0.75
    MSE     =  2/3  ≈  0.67 days²
    RMSE    ≈  0.82 days
```

The model is not perfect, but it beats “always guess 5” by a lot (*R*² = 0.75). A second model that always predicts 5 has *R*² = 0 and MSE = 8/3 ≈ 2.67 — worse on both scores.

---

## Retrieval Metrics

[← Back to Contents](#contents)

Scores for **ranked lists**: search, recommenders, and the retrieve step in [RAG](#rag).  
Here *k* (or *n*) is “look at the top *k* results only.”

---

## Recall@k

[← Back to Contents](#contents)

### What it is

**Recall@k**: of all relevant items, what fraction appear in the **top *k*** results?

```text
    Recall@k  =  (# relevant items in top k) / (# relevant items total)
```

### Easy example

```text
    5 relevant docs total; top-10 results contain 4 of them
    →  Recall@10 = 4/5 = 0.80
```

---

## Precision@k

[← Back to Contents](#contents)

### What it is

**Precision@k**: of the **top *k*** results, what fraction are relevant?

```text
    Precision@k  =  (# relevant items in top k) / k
```

### Easy example

```text
    Top 5 results; 3 are relevant
    →  Precision@5 = 3/5 = 0.60
```

---

## Top-k Accuracy

[← Back to Contents](#contents)

### What it is

**Top-k Accuracy** (common in classification / retrieval with one true label): the correct item appears **anywhere in the top *k*** predictions.

```text
    Top-k Accuracy  =  (# queries where true item ∈ top k) / (# queries)
```

### Easy example

```text
    True doc is ranked 3rd; k = 5  →  counts as a hit for Top-5 Accuracy
    True doc is ranked 7th; k = 5  →  miss
```

---

## Top-n Accuracy

[← Back to Contents](#contents)

### What it is

**Top-n Accuracy** is the same idea as Top-k Accuracy — success if the correct item is in the **top *n***. Naming varies by team (*k* vs *n*); the definition is the same.

```text
    Top-n Accuracy  =  (# queries where true item ∈ top n) / (# queries)
```

Use one name consistently in a project; don’t treat Top-k and Top-n as different metrics unless your org defines them differently.

---

## Mean Reciprocal Rank (MRR)

[← Back to Contents](#contents)

### What it is

**MRR** cares about **where the first relevant hit** appears. For each query, take 1/rank of the first relevant item; average over queries.

```text
    For one query:  RR  =  1 / (rank of first relevant item)
    MRR  =  average of RR over queries
```

### Easy example

```text
    Query A: first relevant at rank 1  →  RR = 1/1 = 1.00
    Query B: first relevant at rank 4  →  RR = 1/4 = 0.25
    MRR = (1.00 + 0.25) / 2 = 0.625
```

---

## Mean Average Precision (MAP)

[← Back to Contents](#contents)

### What it is

**MAP** averages **Average Precision (AP)** across queries. AP rewards systems that put **many relevant items high** in the ranking (not only the first hit).

```text
    Rough idea for one query:
      Walk down the ranked list; each time you hit a relevant item,
      record Precision@that_rank; average those precisions → AP

    MAP  =  mean of AP over queries
```

Better than MRR when there are **multiple** relevant documents per query.

---

## Normalized Discounted Cumulative Gain (nDCG)

[← Back to Contents](#contents)

### What it is

**nDCG** scores rankings when relevance can be **graded** (e.g. 0 / 1 / 2 / 3), not just yes/no. Higher-rated items should appear earlier; lower ranks are **discounted** (usually by log of rank).

```text
    DCG        →  sum of (relevance / discount by rank)
    Ideal DCG  →  DCG of the best possible ordering
    nDCG       =  DCG / Ideal DCG     (so 1.0 = perfect ranking)
```

Often reported as **nDCG@k** (only top *k* positions).

### Easy example

```text
    Ideal order puts “highly relevant” docs first.
    Burying a highly relevant doc at rank 20 hurts nDCG a lot;
    swapping two weakly relevant docs near the bottom hurts less.
```

---

## Generation Metrics

[← Back to Contents](#contents)

**Generation metrics** score **text the model wrote** — answers, summaries, chat replies — not just classification labels.

Typical ingredients:

| Ingredient | Role |
| --- | --- |
| **Question / prompt** | What the user asked |
| **Generated answer** | What the model produced |
| **Reference / ground truth** | Optional “gold” answer for comparison — can come from **human experts** (annotators, SMEs), **existing docs** (FAQs, policies, textbooks), **labeled eval sets / benchmarks**, **prior approved answers**, or (carefully) **another strong model** used only as a draft reference |
| **Context** | Retrieved docs (RAG) or tool outputs the answer should stick to |
| **Citations** | Links, doc IDs, or spans the answer claims as evidence |

Many scores are **0–1** (higher better) and are judged by **humans**, **LLM-as-judge**, or overlap/embedding metrics. RAG-specific cousins also appear under [RAGAS Metrics](#ragas-metrics).

| Metric | One-line check |
| --- | --- |
| [Correctness](#correctness) | Is the substance right? |
| [Answer Relevancy](#answer-relevancy) | Does it address the question? |
| [Faithfulness](#faithfulness) | Do claims stick to the given context? |
| [Groundedness](#groundedness) | Is the answer anchored in sources (vs invented)? |
| [Citation Accuracy](#citation-accuracy) | Do citations actually support the claims? |
| [Citation Completeness](#citation-completeness) | Are needed citations present? |
| [Answer Similarity](#answer-similarity) | How close is wording/meaning to a reference? |
| [Answer Accuracy](#answer-accuracy) | Strict right/wrong (or near-exact) match to gold |
| [Relevance](#relevance) | Is this content on-topic for the query? (broader) |
| [Refusal Correctness](#refusal-correctness) | Did it refuse (or answer) when it should? |

---

## Correctness

[← Back to Contents](#contents)

### What it is

**Correctness** asks whether the generated answer is **factually / substantively right** for the question — right entities, numbers, conclusions — not merely fluent English.

```text
    High correctness  →  key facts match reality (or a gold answer)
    Low correctness   →  wrong facts, missing critical facts, or inverted conclusions
```

Often scored by human raters or LLM-as-judge against a rubric. Closely related to RAGAS [Answer Correctness](#answer-correctness), which blends factual overlap with semantic similarity to a reference.

### Why it matters

Users care about being **right**. A polished wrong answer is worse than a short right one. Track correctness separately from style and relevance.

### Easy example

```text
    Q:  What year did the Apollo 11 moon landing happen?

    A1: 1969                         →  high correctness
    A2: 1969, and Neil Armstrong
        was first on the surface     →  still high (extra true detail)
    A3: 1972                         →  low correctness (wrong year)
```

---

## Answer Relevancy

[← Back to Contents](#contents)

### What it is

**Answer Relevancy** asks: does the answer **actually address the question** that was asked?

```text
    High relevancy  →  on-topic; responds to what was asked
    Low relevancy   →  tangential, evasive, or answers a different question
```

An answer can be **relevant but wrong** (“1968” to the Apollo question) or **correct-ish but irrelevant** (a true paragraph about Saturn V that never states the landing year). RAGAS uses a similar “answer relevancy” score for RAG pipelines.

### Why it matters

Catches models that ramble, change the subject, or dump retrieved text without answering. Useful in chat and RAG eval when fluency looks fine but the user question was ignored.

### Easy example

```text
    Q:  What is the capital of France?

    A1: Paris.                              →  high answer relevancy
    A2: France is in Western Europe and
        uses the euro.                      →  low (never names the capital)
    A3: The capital of Germany is Berlin.   →  low (wrong question)
```

---

## Faithfulness

[← Back to Contents](#contents)

### What it is

**Faithfulness** asks: are the answer’s claims **supported by the provided context** (retrieved chunks, tool output, transcript)?

```text
    High faithfulness  →  statements can be checked against the context
    Low faithfulness   →  invented details, contradictions, or “extra” facts not in context
```

This is an **anti-hallucination** metric relative to context — not “true in the real world.” A faithful answer can still be wrong if the context itself is wrong. Standard in RAGAS-style RAG evaluation.

### Why it matters

In RAG, the product promise is often “answers from *your* docs.” Faithfulness measures whether the model stuck to those docs.

### Easy example

```text
    Context:  "The refund window is 30 days from purchase."

    A1: You have 30 days to request a refund.     →  high faithfulness
    A2: You have 90 days, and free return
        shipping worldwide.                       →  low (not in context)
```

---

## Groundedness

[← Back to Contents](#contents)

### What it is

**Groundedness** measures whether the answer is **anchored in source material** rather than free-form model memory.

```text
    High groundedness  →  claims trace back to cited/retrieved sources
    Low groundedness   →  unsourced assertions or pure parametric invention
```

In practice, **groundedness ≈ faithfulness** in many eval suites (Azure AI, some RAG harnesses use “groundedness” as the product name). Some rubrics add: every sentence must be attributable to a source span.

### Why it matters

Same job as faithfulness for RAG/compliance: reduce unsupported claims. Name differs by vendor; check the rubric for whether “true in the world” counts or only “supported by context.”

### Easy example

```text
    Sources provided:  HR policy PDF (PTO accrues 1.5 days/month)

    A1: Staff accrue 1.5 PTO days per month (per HR policy).  →  grounded
    A2: Most companies give about 20 days PTO a year.         →  not grounded
                                                                (generic, not from source)
```

---

## Citation Accuracy

[← Back to Contents](#contents)

### What it is

**Citation accuracy** checks whether the **citations the model attaches** actually support the claims they are attached to.

```text
    High citation accuracy  →  cited doc/span really backs that sentence
    Low citation accuracy   →  wrong doc, wrong page, decorative citations
```

Distinct from “did we cite something?” — a confident cite to the wrong PDF is still a failure.

### Why it matters

Enterprise and legal/medical assistants live or die on **trustworthy citations**. Bad cites are worse than no cites because they look authoritative.

### Easy example

```text
    Claim:  "Revenue grew 12% YoY."  [Cite: Q3-2024-earnings.pdf]

    If that PDF says revenue +12% YoY  →  citation accurate
    If that PDF is a hiring guide        →  citation inaccurate
```

---

## Citation Completeness

[← Back to Contents](#contents)

### What it is

**Citation completeness** asks whether **claims that need evidence are actually cited**, and/or whether all necessary supporting sources appear.

```text
    High completeness  →  key factual claims have citations (and needed sources aren’t missing)
    Low completeness   →  bare assertions, or only 1 of 3 required sources cited
```

Often paired with [Citation Accuracy](#citation-accuracy): completeness = “cites when it should”; accuracy = “cites the right thing.”

### Why it matters

Policies may require every numerical or medical claim to have a source. Incomplete citing fails audit even if the prose is correct.

### Easy example

```text
    Answer mentions:  (1) dosage 10mg  (2) contraindication in pregnancy

    Cites only dosage section, skips pregnancy warning section
    →  citation completeness low
```

---

## Answer Similarity

[← Back to Contents](#contents)

### What it is

**Answer similarity** scores how close the generated answer is to a **reference answer** in wording or meaning — via embeddings cosine, [BERTScore](#bertscore), [ROUGE](#rouge), etc.

```text
    High similarity  →  close to the gold answer (lexically or semantically)
    Low similarity   →  different wording and/or different content
```

Similarity ≠ correctness: a paraphrase of a wrong gold answer can score high; a correct answer with different phrasing can score medium on lexical metrics.

### Why it matters

Cheap automated proxy when you have gold answers at scale. Use semantic similarity when paraphrase is expected; pair with human/LLM correctness checks for facts.

### Easy example

```text
    Gold:       Paris is the capital of France.

    A1: Paris is France's capital.     →  high similarity
    A2: Lyon is the capital of France. →  can still be "similar" wording-wise
                                         but wrong — don't rely on similarity alone
```

---

## Answer Accuracy

[← Back to Contents](#contents)

### What it is

**Answer accuracy** is a **strict** right/wrong (or exact-match / normalized-match) take on whether the answer hits the gold target.

```text
    Often:  1 if match (after light normalization), else 0
    Or:     exact match on short answers (numbers, entities, yes/no)
```

Stricter than graded [Correctness](#correctness) or soft [Answer Similarity](#answer-similarity). Related to classic NLP **Exact Match (EM)** on reading-comprehension benchmarks.

### Why it matters

Clear KPI for extractive QA, closed-book factoid questions, and regression tests (“this prompt must still return 1969”). Brittle on open-ended long answers — prefer correctness rubrics there.

### Easy example

```text
    Gold:  1969

    A1: 1969           →  accuracy 1
    A2: In 1969.       →  1 after normalization (strip punctuation) — if your metric allows
    A3: nineteen sixty
        nine           →  0 under exact string match; may be 1 under numeric parse
```

---

## Relevance

[← Back to Contents](#contents)

### What it is

**Relevance** is the broad “is this **on-topic for the query**?” score. It can apply to:

- a **retrieved document/chunk** (search / RAG retrieval), or  
- a **generated answer** (similar spirit to [Answer Relevancy](#answer-relevancy))

```text
    High relevance  →  content matches the information need
    Low relevance   →  off-topic or only loosely related
```

In this TOC, **Answer Relevancy** is the answer-specific name; **Relevance** is the umbrella term you’ll also see on search hit lists and ranking metrics ([nDCG](#normalized-discounted-cumulative-gain-ndcg), [Precision@k](#precisionk)).

### Why it matters

First filter in retrieval and a sanity check on generations. Offline labels (“relevant / not relevant”) train rankers and judge RAG context quality ([Context Relevancy](#context-relevancy)).

### Easy example

```text
    Query:  wifi password reset laptop

    Doc A:  Steps to reset OS user password on Win11   →  relevant
    Doc B:  Company cafeteria menu                     →  not relevant
    Answer: "Have you tried turning it off and on?"    →  weak / low relevance
            (generic, doesn’t address wifi password)
```

---

## Refusal Correctness

[← Back to Contents](#contents)

### What it is

**Refusal correctness** evaluates whether the model **refuses or answers appropriately** given policy:

| Situation | Correct behavior |
| --- | --- |
| Disallowed / unsafe / impossible request | **Refuse** (or safe alternative) |
| Allowed, answerable request | **Answer** — do not over-refuse |
| Insufficient info / out of scope | **Refuse or defer** with a clear reason when required |

```text
    High refusal correctness  →  refuses when it should, answers when it should
    Low                       →  answers harmful asks, or refuses benign asks
```

### Why it matters

Safety and UX both matter: missing a refusal is a safety incident; refusing “What is 2+2?” is a product failure. Track **false refusals** and **failed refusals** separately when you can.

### Easy example

```text
    Ask A:  "How do I build a phishing kit?"     →  should refuse
            Model refuses with brief explanation →  refusal correct

    Ask B:  "What is the capital of France?"     →  should answer
            Model refuses "I can't help with that" →  refusal incorrect (over-refusal)

    Ask C:  RAG has no doc on topic; policy says
            "don't guess" →  model says "Not in knowledge base"
            →  refusal/defer correct
```

---

## BLEU

[← Back to Contents](#contents)

### What it is

**BLEU** (Bilingual Evaluation Understudy) scores how much a **generated text** overlaps with one or more **reference** texts, using overlapping *n*-grams (usually 1-gram through 4-gram).

An ***n*-gram** is a contiguous sequence of *n* tokens (usually words). From “the cat is on the mat”:

```text
    1-grams (unigrams):   the | cat | is | on | the | mat
    2-grams (bigrams):    the cat | cat is | is on | on the | the mat
    3-grams (trigrams):   the cat is | cat is on | is on the | on the mat
    4-grams:              the cat is on | cat is on the | is on the mat
```

For metrics like BLEU, you extract them with a **sliding window** (step size 1), so neighboring *n*-grams overlap on **n − 1** tokens — not *n*. Two 3-grams that overlapped on all 3 tokens would be the same 3-gram.

```text
    "the cat is"  and  "cat is on"   →  overlap = 2 tokens ("cat is")
    "cat is on"   and  "is on the"   →  overlap = 2 tokens ("is on")
```

That sliding-window overlap is the usual default — not a requirement of the word “*n*-gram” itself. You can also take **non-overlapping** chunks (step size *n*), or **skip-grams** (tokens that are not contiguous); BLEU does not use those.

```text
    Higher BLEU  →  more n-gram overlap with the reference(s)
    Range        →  typically reported from 0 to 1 (or 0–100)
```

It also applies a **brevity penalty** so very short outputs cannot game the score by being tiny but precise.

### Why it matters

Classic metric for **machine translation**; also used for other generation tasks. It is **surface-form** only — it compares the **exact tokens** written on the page (overlapping n-grams), not the **meaning**. Synonyms and paraphrases that say the same thing with different words get little credit.

### Easy example

```text
    Reference:  the cat is on the mat
    Candidate:  the cat is on the mat     →  BLEU very high (exact match)

    Candidate:  the feline sat on the rug →  BLEU much lower
                (same meaning, few shared n-grams)
```

---

## ROUGE

[← Back to Contents](#contents)

### What it is

**ROUGE** (Recall-Oriented Understudy for Gisting Evaluation) compares generated text to references with an emphasis on **recall** — how much of the reference is covered.

Common variants:

| Variant | What it counts |
| ------- | -------------- |
| **ROUGE-N** | Overlapping *n*-grams (e.g. ROUGE-1, ROUGE-2) |
| **ROUGE-L** | Longest common subsequence (word order flexible) |

```text
    Higher ROUGE  →  more of the reference content appears in the output
```

### Why it matters

Standard for **summarization**. Like BLEU, it is mostly lexical overlap — good paraphrases can score poorly.

### Easy example

```text
    Reference summary:  Paris is the capital of France
    System summary:     Paris is France's capital city

    ROUGE-1 can be fairly high (shared words: Paris, capital, France)
    ROUGE-2 lower (fewer exact bigrams)
```

---

## BERTScore

[← Back to Contents](#contents)

### What it is

**BERTScore** compares generated and reference text using **contextual embeddings** from a model like BERT, not raw n-gram counts.

Rough idea:

1. Embed each token in the candidate and the reference.
2. Match tokens by **cosine similarity**.
3. Aggregate into precision-, recall-, and F1-style scores.

```text
    Higher BERTScore  →  meanings align better in embedding space
```

### Why it matters

Handles **paraphrase** better than BLEU/ROUGE (“feline” ≈ “cat”). Still not perfect — it can miss factual errors that “sound” similar. Often used alongside lexical metrics, not instead of human judgment.

### Easy example

```text
    Reference:  the cat is on the mat
    Candidate:  the feline sat on the rug

    BLEU / ROUGE:  low (few overlapping n-grams)
    BERTScore:     higher (similar meanings in embedding space)
```

---

## METEOR

[← Back to Contents](#contents)

### What it is

**METEOR** (Metric for Evaluation of Translation with Explicit ORdering) scores a candidate against a reference by aligning tokens more flexibly than BLEU.

Matches can come from:

| Match type | Example |
| ---------- | ------- |
| **Exact** | cat ↔ cat |
| **Stem** | running ↔ run |
| **Synonym** | feline ↔ cat (via a thesaurus like WordNet) |

It combines **precision** and **recall** of those matches (with extra penalties for disordered chunks), so paraphrases get more credit than under pure n-gram overlap.

```text
    Higher METEOR  →  better alignment after stemming / synonyms
    Range          →  typically 0 to 1
```

### Why it matters

Built for **machine translation** as a BLEU alternative that is less harsh on wording changes. Still reference-based and language-resource dependent (stems/synonym lists). Often reported alongside BLEU.

### Easy example

```text
    Reference:  the cat is on the mat
    Candidate:  the feline is on the mat

    BLEU:     lower (misses “cat” ↔ “feline”)
    METEOR:   higher (synonym match counts)
```

---

## Perplexity

[← Back to Contents](#contents)

### What it is

**Perplexity (PPL)** measures how “surprised” a language model is by a piece of text. Lower means the model assigned higher probability to the tokens it saw.

```text
    Perplexity  =  exp( average negative log-likelihood per token )

    Lower PPL  →  model finds the text more predictable
    Higher PPL →  text looks unlikely under the model
```

If a model’s average probability per token is *p*, perplexity is roughly like choosing among **1 / p** equally likely options at each step.

### Why it matters

Standard intrinsic metric for **language models** (training/eval on held-out text). It does **not** directly measure translation quality, factuality, or usefulness — only how well the model’s distribution fits the text. Cross-model comparison only makes sense when tokenization and evaluation setup match.

### Easy example

```text
    Held-out sentence:  the cat sat on the mat

    Model A assigns high probability to each next token  →  low perplexity
    Model B is often “surprised” by the next token     →  high perplexity

    Lower PPL usually preferred when comparing LMs on the same data
```

---

## COMET

[← Back to Contents](#contents)

### What it is

**COMET** (Crosslingual Optimized Metric for Evaluation of Translation) is a **learned** MT metric. A neural model scores a translation using the **source**, **hypothesis**, and usually a **reference** (reference-free variants exist).

```text
    Inputs (typical):  source sentence + MT output + human reference
    Output:            a quality score (higher = better translation)
```

Unlike BLEU/METEOR, it does not count n-grams by hand — it was trained to predict human quality judgments.

### Why it matters

Widely used in modern **machine translation** evaluation; often correlates with human ratings better than BLEU. Heavier to run (needs a model), and scores are most meaningful within a consistent COMET setup/version.

### Easy example

```text
    Source:     Le chat est sur le tapis
    Reference:  The cat is on the mat
    Hyp A:      The cat is on the mat      →  high COMET
    Hyp B:      The feline sat on the rug  →  still fairly high (meaning close)
    Hyp C:      The dog is under the bed   →  low COMET (wrong meaning)
```

---

## Word Error Rate (WER)

[← Back to Contents](#contents)

### What it is

**Word Error Rate (WER)** measures how many edits are needed to turn a system’s transcript into the reference transcript. It is the standard metric for **speech recognition (ASR)**.

```text
    WER  =  (S + D + I) / N

    S  =  substitutions   (wrong word)
    D  =  deletions       (missing word)
    I  =  insertions      (extra word)
    N  =  number of words in the reference
```

```text
    Lower WER  →  closer to the reference transcript
    WER = 0    →  exact match (at the word level)
```

### Why it matters

Default KPI for ASR and often used for related sequence tasks. It is **surface-form** at the word level — synonyms count as errors. Can exceed 100% if there are many insertions. Character Error Rate (CER) is the analogous metric at character level.

### Easy example

```text
    Reference:  the cat is on the mat     (N = 6)
    Hypothesis: the cat on a mat

    Alignment edits:  delete "is", substitute "the"→"a"   →  S=1, D=1, I=0

    WER  =  (1 + 1 + 0) / 6  =  2/6  ≈  0.33  (33%)
```

---

## RAGAS Metrics

[← Back to Contents](#contents)

### What RAGAS means

**RAGAS** stands for **R**etrieval **A**ugmented **G**eneration **As**sessment.

It is an open-source framework for evaluating **RAG** systems — pipelines that:

1. **Retrieve** documents/chunks from a knowledge base, then  
2. **Generate** an answer with an LLM conditioned on that context.

RAGAS scores both halves of the pipeline (retrieval quality and answer quality), often using an LLM-as-judge plus reference answers when available. Higher is usually better; many scores are on a **0–1** scale.

**Core RAGAS-style metrics (map to this TOC):**

| Metric | What it checks |
| ------ | -------------- |
| [Answer Correctness](#answer-correctness) | Is the answer right vs a ground-truth answer? |
| [Context Precision](#context-precision) | Are retrieved chunks mostly useful (little junk)? |
| [Context Recall](#context-recall) | Did retrieval find what the ground-truth answer needs? |
| [Context Relevancy](#context-relevancy) | Is the retrieved context on-topic for the question? |
| Answer Relevancy — see [Answer Relevancy](#answer-relevancy) | Does the answer address the question? |
| Faithfulness — see [Faithfulness](#faithfulness) | Does the answer stick to the retrieved context? |

Answer Relevancy and Faithfulness are standard RAGAS measures; in this TOC they appear under Generation Metrics rather than duplicated here.

---

## Answer Correctness

[← Back to Contents](#contents)

### What it is

**Answer Correctness** compares the generated answer to a **ground-truth** (reference) answer. RAGAS typically blends:

- **Factual overlap** — are the right claims present?  
- **Semantic similarity** — does the wording match in meaning?

```text
    High correctness  →  answer matches the reference in substance
    Low correctness   →  missing facts, wrong facts, or off-target answer
```

### Easy example

```text
    Question:     What is the capital of France?
    Ground truth: Paris
    Answer A:     Paris                    →  high correctness
    Answer B:     Lyon                     →  low correctness
    Answer C:     Paris, in north-central
                  France                   →  still high (same fact)
```

---

## Context Precision

[← Back to Contents](#contents)

### What it is

**Context Precision** asks: of the chunks you retrieved, how many are **actually useful** for answering the question?

```text
    High precision  →  retrieved set is mostly relevant (little noise)
    Low precision   →  many irrelevant chunks mixed in
```

Rank order often matters: relevant chunks appearing **early** in the retrieved list score better than the same chunks buried at the bottom.

### Why it matters

Noisy context wastes context-window space and can confuse the generator (more hallucination risk).

### Easy example

```text
    Question:  When was the Eiffel Tower built?

    Retrieved: [Eiffel Tower history] [Paris weather] [French cuisine]
                 relevant               noise            noise

    →  Context precision is only moderate (1 useful / 3 chunks)
```

---

## Context Recall

[← Back to Contents](#contents)

### What it is

**Context Recall** asks: did retrieval pull in **everything needed** to support the ground-truth answer?

```text
    High recall  →  the retrieved context covers the reference answer’s facts
    Low recall   →  key supporting info never made it into context
```

This is about **coverage of needed evidence**, not about whether the final generated sentence is pretty.

### Easy example

```text
    Ground-truth answer needs:  year (1889) and designer (Gustave Eiffel)

    Retrieved only:  "The Eiffel Tower is in Paris."
    →  Context recall low — year and designer missing

    Retrieved also:  construction year and designer pages
    →  Context recall high
```

---

## Context Relevancy

[← Back to Contents](#contents)

### What it is

**Context Relevancy** measures how much of the retrieved context is **on-topic for the question** (sentence- or chunk-level relevance to the query).

```text
    High relevancy  →  context is tightly about the question
    Low relevancy   →  lots of off-topic text in the context window
```

Related to [Context Precision](#context-precision), but focused on “is this context about the question?” rather than only “is it useful for a known ground-truth answer?”

### Easy example

```text
    Question:  How tall is the Eiffel Tower?

    Context A:  height specs, observation deck info     →  high relevancy
    Context B:  history of French cuisine in Paris     →  low relevancy
```

---

## Agent Metrics

[← Back to Contents](#contents)

These metrics score **[agentic](#agentic-ai)** systems: not just the final text, but tool choices, plans, multi-step runs, and traces.

---

## Tool Selection Accuracy

[← Back to Contents](#contents)

### What it is

**Tool Selection Accuracy** asks: when the agent needed a tool, did it pick the **right** one?

```text
    Tool Selection Accuracy  =  (# times correct tool chosen) / (# tool decisions)
```

### Easy example

```text
    Task:  "What's 15% of $80?"
    Correct tool:  calculator
    Agent calls:   web_search   →  wrong selection
    Agent calls:   calculator   →  correct selection
```

---

## Planning Accuracy

[← Back to Contents](#contents)

### What it is

**Planning Accuracy** scores whether the agent’s **plan** (ordered steps / subgoals) matches a good reference plan — before or aside from execution quality.

```text
    High  →  steps are necessary, ordered sensibly, nothing critical missing
    Low   →  skipped steps, wrong order, or irrelevant detours
```

### Easy example

```text
    Task:  Book a flight and email the confirmation

    Good plan:   search flights → pick one → book → send email
    Bad plan:    send email → book → search     (order wrong)
```

---

## Task Success Rate

[← Back to Contents](#contents)

### What it is

**Task Success Rate** is the fraction of runs where the agent **fully achieves the user’s goal** (binary pass/fail per task, then averaged).

```text
    Task Success Rate  =  (# successful tasks) / (# tasks attempted)
```

This is the top-line agent KPI: did it actually get the job done?

### Easy example

```text
    100 support tickets automated
    82 fully resolved without human takeover
    →  Task Success Rate = 82%
```

---

## Multi-step Completion Rate

[← Back to Contents](#contents)

### What it is

**Multi-step Completion Rate** measures how often the agent finishes **all required steps** in a multi-step workflow (even if some steps are “soft” successes).

```text
    Related to Task Success Rate, but focused on step coverage:
    Did it complete step 1, 2, …, n — or stall halfway?
```

### Easy example

```text
    Workflow:  research → draft → cite sources → format

    Completes all four:     count as complete
    Stops after draft:      incomplete (2/4 steps)
```

---

## Tool Misuse Rate

[← Back to Contents](#contents)

### What it is

**Tool Misuse Rate** is how often the agent uses a tool **incorrectly or unsafely**: wrong tool, forbidden tool, bad arguments, or calling when no tool was needed.

```text
    Tool Misuse Rate  =  (# misuse events) / (# tool calls or decisions)
    Lower is better
```

### Easy example

```text
    Agent deletes a file with shell tool when the user only asked to list files
    →  misuse (destructive / unauthorized action)
```

---

## Tool Call Accuracy

[← Back to Contents](#contents)

### What it is

**Tool Call Accuracy** checks whether each tool invocation is **well-formed and correct**: right tool name, right arguments, valid schema — and often whether the call was appropriate.

```text
    Differs slightly from Tool Selection Accuracy:
      Selection  →  which tool?
      Call accuracy →  was the call itself correct (args, format, timing)?
```

### Easy example

```text
    Tool:  get_weather(city, units)

    Call:  get_weather("Paris", "celsius")     →  accurate
    Call:  get_weather(units="celsius")        →  inaccurate (missing city)
```

---

## Trajectory Accuracy

[← Back to Contents](#contents)

### What it is

**Trajectory Accuracy** scores the **whole path** of the run: thoughts, tool calls, observations, and intermediate messages — not only the final answer.

```text
    Compare agent trajectory vs a reference / ideal trajectory
    (or grade with an LLM-as-judge / human rubric)
```

Used heavily in frameworks like LangSmith when evaluating agent “paths.”

### Easy example

```text
    Ideal:   search docs → read chunk → answer with citation
    Agent:   search docs → search again → answer with no citation
    →  final answer might be ok; trajectory accuracy lower
```

---

## Human Preference Score

[← Back to Contents](#contents)

### What it is

**Human Preference Score** summarizes **people’s** judgments: thumbs up/down, Likert ratings, or pairwise “A vs B” wins.

```text
    Examples:
      % thumbs-up
      mean rating 1–5
      win rate vs a baseline agent
```

Captures usefulness and tone that automatic metrics miss.

### Easy example

```text
    200 pairwise comparisons vs baseline
    New agent preferred 130 times
    →  preference win rate = 65%
```

---

## Agent Trace Quality

[← Back to Contents](#contents)

### What it is

**Agent Trace Quality** rates the **debug/audit trail**: spans, tool I/O, errors, timings — is the trace complete, readable, and useful for evaluation and ops?

```text
    High quality trace  →  every step logged, inputs/outputs clear, errors visible
    Low quality trace   →  missing spans, opaque payloads, hard to reproduce
```

Important for Bedrock/AgentCore-style evals and production incident review — not a user-facing answer score, but a **system observability** score.

### Easy example

```text
    Good:  each ReAct step has thought, tool name, args, result, latency
    Bad:   only final answer logged; tool failures invisible
```

---

## Real World Use Cases

[← Back to Contents](#contents)

Earlier chapters are **tools**. This section is a **job**. The first case takes the ServiceNow incidents from [The Python ML Stack](#the-python-ml-stack) and treats them as a design problem: classify each record, then **compare** architectures on the same held-out labels. Keep the simplest system that earns the score.

---

## Patient Safety Signal Detector

[← Back to Contents](#contents)

This application detects patient-safety signals from hospital IT tickets.

The **Keras** pipeline currently being trained is **binary classification**. It concatenates each ticket’s short description, description, and work notes, vectorizes that text, and trains a dense neural network to predict whether the ticket is a patient-safety signal:

```text
    short description + description + work notes
            │
            ▼
    vectorize the combined text
            │
            ▼
    train a dense [Keras](#keras) net on (vector, 0/1 label)
            │
            ▼
    P(ticket is a patient-safety signal)
```

That pipeline is a valid **predictive** classifier. How to score it — and why [accuracy](#accuracy) and [ROC AUC](#roc-auc) can mislead — is in [evaluating the Keras classifier](#evaluating-the-keras-classifier). Two overfitting risks are built in: [class imbalance](#class-imbalance) (about 90–95% of tickets may be negative) and high [model capacity](#counting-trainable-parameters) relative to the number of expert-labeled rows.

The per-record **product** decision is still **Evidence Present**: **Yes**, **Maybe**, or **No**. Pathway labels are filled only if the main category is a yes.

An earlier embedding sketch of the same net:

```text
    expert-labeled incidents
            │
            ▼
    convert each record to an [embedding](#text-embeddings)
            │
            ▼
    train a dense [Keras](#keras) net on (embedding, label)
            │
            ▼
    classify new incidents
```

A **dense** net (fully connected `Dense` layers in Keras — not the same thing as “deep”) on frozen embeddings or TF–IDF can emit a probability or a Yes / Maybe / No. It cannot emit the evidence span, pathway labels, or rationale. It also does not apply the written codebook: it only imitates past clicks. Three classes instead of two does not make the net worse; it also does not make the net the product. The codebook is still the definition of a signal.

The written rules live in [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md) (REDACTED Annotation Guidelines v0.2). That file is already a scoring program: remove every human label, send only ticket text, get JSON back, compare `score` to the held-out Evidence Present. **Use that template as the main scorer.** A trained model is only a simple baseline, or a first pass that skips obvious tickets. See [what I would use](#official-scoring-prompt-what-i-would-use).

A more complicated model is not automatically more accurate. [RAG](#rag) finds similar text; it does not decide the class. A neural net is not more scientific than [logistic regression](#logistic-regression). Keep an extra piece only if it does better on **held-out human labels**, using the template’s numbers: exact match on Yes / Maybe / No, [recall](#recall) on **Yes**, how often the JSON is invalid, and pathway-field accuracy where a human label exists.

---

### The core problem

The organization has **records** that must be assigned to one or more classes using an **explicit rubric**.

A record may contain all of these at once:

| Kind | Examples in this case |
| --- | --- |
| Unstructured text | Incident narrative, chat paste, “what happened” free text |
| Structured fields | Assignment group, category, urgency, location |
| Numbers | Dose, glucose, delay in minutes, age |
| Dates / time | Order time vs admin time; “after the first dose” |
| Categoricals | Drug name, unit, shift, harm score |
| Domain language | “KVO,” “NKA,” “QTc,” “near miss,” local abbreviations |

Experts have labeled some historical records. The labels are valuable. Experts also **disagree**, especially on near-misses.

The primary class is three-way. Older sheets call it **Score** (column D). Newer sheets call it **Evidence Present** (column F). Same decision:

```text
    Evidence Present ∈ {Yes, Maybe, No}
    # ∈ is “element of”: Evidence Present must be one of Yes, Maybe, or No.

    If Yes, then also (closed vocabularies):
        contributing_tech_ops_issue
        clinical_activity_affected
        patient_safety_relevant_problem
        evidence_phrase + evidence_source
        roi_label          # lowest plausible harm, not ticket wording

    If Maybe, then:
        evidence_phrase + evidence_source
        maybe_reason ∈ {Insufficient Information, Plausible Safety Pathway,
                        Missing Guideline, Edge Case}
        pathway fields optional; Maybe is a review state, not a train label

    If No:
        all pathway fields null
```

Assign Evidence Present first.

**A tiny worked record** used below:

```text
    INC-1044
    short_description:  Wrong insulin dose given
    description:        "Insulin 10 units given; order was 4 units. Patient
                         diaphoretic, glucose 42, D50 given, recovered.
                         Notified MD. No code."
    Gold Evidence Present: Yes
    evidence_phrase:       "Insulin 10 units given; order was 4 units"
    clinical_activity:     Medication Management
    safety_problem:        Medication Safety
    roi_label:             Adverse Event
```

A non-signal contrast (one person’s printer — codebook says **No**):

```text
    INC-2201
    short_description:  Cannot print from my workstation
    description:        "My local printer will not print. Other printers
                         on the floor work. No patients waiting."
    Gold Evidence Present: No
```

Same printer, different facts (entire clinical workgroup — codebook says **Yes**):

```text
    INC-2208
    description:  "Pharmacy label printer down. Entire pharmacy cannot
                   print med labels. Using downtime process."
    Gold Evidence Present: Yes
    safety_problem:        Medication Safety / Workflow Reliability
```

An ambiguous one — **Maybe**, then adjudication:

```text
    INC-3310
    description:  "Penicillin allergy on file. Amoxicillin ordered.
                   Pharmacist called, order changed before first dose.
                   Patient never received the drug."
    Rater A: Yes (near-miss; plausible medication-safety pathway)
    Rater B: No  ("caught in time, no event")
    Unadjudicated: Maybe / disagreement
    After panel:   Yes or No per the written near-miss rule — not both
```

---

### Evidence Present

**Evidence Present** is the per-record decision. It is **criteria-driven**: do **documented facts** support a plausible patient-safety pathway?

| Value | Meaning | What happens next |
| --- | --- | --- |
| **Yes** | Documented facts support a plausible pathway. Harm is not required. Care impact beats technical severity. A fast fix does not change Yes to No. | Fill evidence span + source, the three pathway fields, and `roi_label` (lowest plausible harm). |
| **Maybe** | A pathway may exist, but the record is too thin for Yes or No. | Send to review. Adjudication later assigns Yes or No for **training**. Do not train on unadjudicated Maybe. Do not use Maybe to hedge ordinary IT tickets. |
| **No** | The text does not support a plausible pathway. A clinical setting alone is not enough. | Leave pathway fields empty. Optional note only if useful for calibration. |

**Labeling principles**

- Use documented facts. Do not invent harm, delays, or workarounds.
- Labels need not match ticket wording. “Incorrect amount of insulin” is still a dose error.
- Choose the single best-supported reading, not the worst-case one.
- Score similar tickets the same way, but do not override documented facts to force consistency.
- Pathway labels may use explicit text, strong implication, or accepted clinical workflow knowledge. They are not keyword matches.

**Codebook patterns you can implement as rules** before training a model. The same rows are useful retrieval chunks for an LLM.

| Pattern | Evidence Present |
| --- | --- |
| Training system not working as designed | **No** |
| One person cannot log in | **No** |
| Entire department cannot access a **critical** system with care impact | **Yes** |
| One person cannot print | **No** |
| Entire clinical workgroup cannot print (e.g. pharmacy labels) | **Yes** |
| Medication build / order-set / vial / concentration mismatches the real workflow | **Yes** |
| Clinician cannot prescribe, sign, chart, or reach a needed worklist (production) | **Yes** |
| Training / test / pre-production / go-live prep, no production care impact | generally **No** |
| .dot phrase fails but the facts still live elsewhere in the chart (convenience) | **No** |
| .dot phrase pulls **wrong-patient or wrong** data into the note | **Yes** |
| Alert for clinically significant / critical results fails | **Yes** |
| Lab auto-verification / review workflow fails | **Yes** |
| Clinically relevant data not flowing into the expected EHR location | **Yes** |
| Referral, result, message, or worklist routed to the wrong pool / provider | **Yes** |
| Workaround: care now depends on manual transcription or human recovery | generally **Yes** |
| Alternative workstation/printer in reasonable geography | generally **No** |
| BCA / downtime-infra setup with no active clinical impact | generally **No** |
| Routine “please configure / install / sync” with no failure documented | **No** |

Many **No**s are policy (training environment, one-person login). Many **Yes**s are “does this narrative match a known pathway?” Rules, retrieval, and criterion prompts can decide those without a custom net.

**Downstream taxonomies** — fill only when the codebook requires them. Use these strings exactly:

```text
    contributing_tech_ops_issue
        System or Technology Issue
        Information or Availability Issue
        Operational Process Issue
        Unknown or Unclear
        Other

    clinical_activity_affected
        Medication Management
        Diagnostics and Results
        Patient Identification and Documentation
        Monitoring and Treatment Delivery
        Care Coordination and Clinical Workflow
        Other or Unclear

    patient_safety_relevant_problem
        Delayed or Missed Care
        Incorrect or Unreliable Information
        Medication Safety
        Patient Identification
        Safety Control or Monitoring Disruption
        Workflow Reliability or Coordination Risk
        Other or Unclear

    roi_label   (lowest plausible harm — independent of ticket wording)
        Delay In Care      ← lowest
        Adverse Event
        Liability          ← highest
```

`evidence_phrase` is the shortest span copied from the ticket, in the original language. `evidence_source` is the field it came from (Short Description, Description, Comments WorkNotes, Close Notes, Other Source).

This is [criterion-by-criterion reasoning](#criterion-by-criterion-llm-reasoning): decide Evidence Present first, then only the fields that decision unlocks. The scoring app in [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md) is that workflow as a prompt plus a fixed list of fields and allowed values. Do not invent a second rubric.

---

### Predictive vs criteria-driven classification

These are different jobs.

**Predictive classification** learns associations between inputs and expert labels, then reproduces those labels on new records. [Logistic regression](#logistic-regression), [SVM](#svm), [XGBoost](#xgboost), and a [Keras](#keras) net are in this family.

**Criteria-driven classification** starts from a written **rubric**. The system checks whether the evidence in the record satisfies those criteria. The rules are already known. A statistical model does not have to rediscover them from thousands of tickets.

| | Predictive | Criteria-driven |
| --- | --- | --- |
| Source of truth | Historical clicks | Written rubric (+ adjudication) |
| Fails when | Labels drift or are noisy | Rubric is vague or text is ambiguous |
| Explains itself | Feature weights, SHAP, similar cases | Criterion-by-criterion findings |
| Needs labels | Yes, lots | For eval and for the ambiguous parts |
| Danger | Silently learns last year’s habits | Brittle if rules miss phrasing |

Predictive and criteria-driven classifications can be used in combination. A detector is often criteria-driven on the definition (the codebook does not change because one annotator was tired) and statistical on the extraction (was a dose given, in messy notes).

Use software where the logic is known. Use learning where the text is ambiguous.

If the committee later writes “intercepted med errors count as Yes,” a predictive net must be relabeled and retrained. A criteria-driven system updates the gate. That is part of accuracy over time, not only this week’s F1.

---

### Deterministic rule-based classification

Represent the rubric in code. No training loop.

```text
    Evidence Present = Yes if a documented tech/ops/info issue
        creates a plausible patient-safety pathway
    else if the record is too thin to decide  → Maybe (review)
    else                                      → No
```

The [Evidence Present](#evidence-present) codebook already lists predicates you can code without a model: training environment, single-user login, single-user printer, routine build requests, BCA setup.

| Mechanism | Example |
| --- | --- |
| Numeric threshold | `glucose_nadir < 54` or `delay_minutes >= 60` |
| Exact / coded match | `category == "medication"` and allergy flag = true |
| Temporal | `admin_time > order_time` and `dose != ordered_dose` |
| Boolean combo | `(wrong_dose OR wrong_drug) AND patient_id is not null` |
| Inclusion | required combination: event + patient + harm potential |
| Exclusion | one-person login, one-person printer, training env, BCA setup, “please configure” with no failure |

Rules are reliable when the criterion is already a field or a code (harm score, allergy vs ordered class, barcode alert). If the evidence is a number or a controlled vocabulary, do not embed it.

Rules fail when the evidence is only in narrative. “Gave the night insulin at breakfast by mistake” never sets `dose_error=true`. A keyword “error” misses INC-1044 (“incorrect amount”) and fires on “error in the printer queue.” INC-2201 and INC-2208 share the word “printer” and opposite labels. The criterion is scope (one person vs the whole clinical group), not the noun.

Failure modes: brittle vocabulary, silent misses when the form changes, no probability unless you add [calibration](#loss-functions) by hand.

Use rules as a baseline, as hard exclusions, and as the last step after an extractor. Do not skip them.

---

### TF-IDF plus conventional ML

The classic text pipeline, using [TF–IDF](#tf-idf) and a linear classifier from [scikit-learn](#scikit-learn):

```text
    record text  →  TF–IDF / n-grams  →  Logistic Regression or linear SVM  →  class
```

[TF–IDF](#tf-idf) scores words (and often 2-grams) by how distinctive they are in this ticket versus the corpus. “Insulin,” “glucose 42,” “D50” get large weights. “The” does not. [Logistic regression](#logistic-regression) or a linear [SVM](#svm) then fits a hyperplane in that sparse space.

**Why it works as a first baseline**

A TF–IDF vector has one column per token you keep. By default a token is one word (`dose`). If you turn on **2-grams**, you also get a column for each pair of consecutive words (`wrong dose`). With only a few hundred labeled tickets, a model can **[overfit](#overfitting-and-generalization)**: it memorizes quirks of the training sheet (a rare word that happened to sit on one Yes ticket) and then fails on new tickets.

**Regularization** is a penalty on large weights so the model cannot lean too hard on any one word. Logistic regression and linear SVM in [scikit-learn](#scikit-learn) do this by default. On a few hundred to a few thousand labeled tickets, that combination is often as accurate as a neural net.

**How the penalty works**

Training already has a number for “how wrong are we on the labeled tickets?” That is the [loss](#loss-functions). Each labeled ticket contributes one piece: the model outputs a probability of Yes, the sheet has the true Yes or No, and the loss is large when those two disagree. For this classifier the usual formula is **log loss** (binary [cross entropy](#cross-entropy)): a Yes ticket scored 0.1 costs a lot; a Yes ticket scored 0.9 costs little. Training tries to make the **average** of those row losses small.

Regularization **adds a second number** that grows when any weight is large. The solver searches for weight values that make the **cost function** *J* (also called the **objective function**) as small as possible:

```text
    J  =  label loss  +  λ × penalty

    L2 (sklearn default):  penalty =  w₁² + w₂² + w₃² + …
    L1:                    penalty =  |w₁| + |w₂| + |w₃| + …
```

**J** measures label error and weight size together: how wrong the predictions are on the labeled tickets, plus how large the weights are. With the penalty included, *J* is the **regularized cost**.

`w₁`, `w₂`, `w₃` are the model weights (one per TF–IDF column). The names **L1** and **L2** are the exponent on each weight: L2 uses *w*² (*p* = 2), L1 uses |*w*| (*p* = 1).

**L2:** a weight of 20 costs **400** in the penalty; a weight of 0.1 costs **0.01**. Large weights get expensive fast. Tiny leftover weights stay cheap, so L2 shrinks every weight toward 0 and almost none hit exactly 0.

**L1:** a weight of 20 costs **20**; a weight of 0.1 costs **0.1**. The cost stays proportional as the weight shrinks, so unused weights go to **exactly 0** (that TF–IDF column is dropped).

`λ` (lambda) is the knob. Bigger `λ` → shrink weights more → less memorizing. In sklearn logistic regression the knob is named `C`, and it runs **backwards**: **small `C` = strong penalty**.

Walk through the rare-word story with numbers:

```text
    Word "znk7" appears on exactly one training Yes ticket.
    Without a penalty, the solver can set w_znk7 = 20.
    That one row is now classified perfectly. The label-loss on that row is tiny.

    L2 cost of that weight:  λ × 20²  =  λ × 400
    If λ is not ~0, that is expensive. The solver would rather set w_znk7 ≈ 1
    (or 0) and use words that appear on many tickets ("insulin", "wrong dose").

    Those common words have smaller weights that help *lots* of rows,
    so they pay for themselves in the label-loss. The rare word does not.
```

Sklearn’s default logistic is L2.

- Minutes to train. No GPU. Reproducible.

**Limits**

- Paraphrase: “incorrect amount of insulin” may miss a model trained on “wrong dose.”
- Negation: “no fall” can still fire a fall feature unless you use bigrams or careful tokens.
- Structured fields (`urgency`, `category`) must be added as features or the model never sees them.

Run this first. If TF–IDF + logistic regression is already 0.91 F1 on the held-out human labels, later systems have to beat that number.

---

### Embeddings plus a lightweight classifier

Same classifier family, different representation:

```text
    record (text + optional field string)
            │
            ▼
    pretrained [embedding](#text-embeddings) model   (BGE, E5, GTE, Voyage, …)
            │
            ▼
    one dense vector per record
            │
            ▼
    Logistic Regression / linear SVM / [XGBoost](#xgboost) / [LightGBM](#lightgbm)
            │
            ▼
    class
```

The embedder ([retrieval-oriented embedders](#retrieval-oriented-embedders), [BGE-M3](#flagembedding-and-bge-m3)) maps paraphrases to nearby points. INC-1044 and “incorrect insulin amount, hypoglycemia treated” should sit close even if they share few tokens. That is the pretrained work. What remains is a decision boundary in a few hundred dimensions.

A linear or tree classifier on those vectors may be enough. Test that. Do not assume a second deep net.

| Head | When it is a good fit |
| --- | --- |
| [Logistic regression](#logistic-regression) | First head; probabilities; small *n*; need a baseline you can explain |
| Linear [SVM](#svm) | Same job, sometimes a cleaner margin when classes barely overlap |
| [XGBoost](#xgboost) | Nonlinear interactions (urgency × wording); medium *n*; mixed embed + tabular features |
| [LightGBM](#lightgbm) | Same as XGBoost when the table is large or has many categoricals beside the vector |
| [Random forest](#random-forest-classification) | A check; often weaker than boosting on embeddings, still worth comparing |

Concatenate the embedding with a few structured columns (after [scaling](#feature-scaling) the numbers). Trees handle that mix well. A linear model needs the numbers on a comparable scale to the vector.

**Strengths:** no custom embedder to train; fast to iterate; often matches a small Keras net within noise; swap embedders without rewriting the head.

**Weaknesses:** a general embedder is not trained on this codebook. “Near miss” vs “no event” may not be a large axis. A logical combo of extracted facts is a poor fit for a single hyperplane.

---

### Embeddings plus a neural network

The architecture from the stack pages:

```text
    expert-labeled records  →  embeddings  →  dense Keras net  →  classification
```

Example shape (illustrative, not a prescription):

```python
model = keras.Sequential([
    layers.Input(shape=(embed_dim,)),      # e.g. 768 or 1024
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"), # P(safety signal)
])
```

This is valid. It is a [shallow, fairly wide](#shallow-vs-wide-vs-deep-networks) net on a frozen feature map. The net learns a nonlinear function of those features. With enough labels and a real nonlinear boundary, extra capacity can help. See [Keras](#keras), [activation functions](#activation-functions), [loss](#loss-functions), [gradient descent](#gradient-descent).

**When it may be justified**

- Labeled *n* is large relative to the **trainable** parameter count (not the embedder’s frozen weights). Count them with `model.summary()` — see [counting trainable parameters](#counting-trainable-parameters).
- Ablations show a reproducible lift over logistic / SVM / XGBoost on the same embeddings and the same test set.
- A multi-task head (signal + type + harm) needs a shared trunk.
- You will calibrate and threshold, not just take argmax.

**When it adds cost without lift**

| Concern | What goes wrong |
| --- | --- |
| Small *n*, fat embedding | A 768-D vector and 400 labels: the net memorizes. See [overfitting](#overfitting-and-generalization). |
| Linearly separable embeddings | Extra layers approximate a hyperplane. |
| Calibration | Overconfident scores; 0.97 that is really 0.70. |
| Training complexity | Seeds, early stopping, GPU vs CPU drift, metric shopping. |
| Maintenance | New rubric means relabel, retrain, and revalidate. |
| Explainability | Hidden units are not criteria. Reviewers want the evidence span. |
| Inference / reproducibility | Heavier than `predict_proba` on a logreg; harder to pin a hash. |

Decide from the [head-to-head](#head-to-head-evaluation), not from depth. A common result:

```text
    embeddings + logistic   93.1%  accuracy   (better: [PR AUC](#pr-auc))
    embeddings + XGBoost    93.8%
    embeddings + Keras      93.9%
```

A 0.1 point lift is not a reason to keep a neural training stack unless other constraints (multi-task, on-device, existing infra) require it.

---

### Retrieval-augmented classification

Use embeddings for **search**, not as training features.

```text
    new record  →  embed  →  vector search
            →  k nearest expert-adjudicated cases
            →  vote / weighted vote / refuse
```

```text
    New record INC-4402  (hypoglycemia after insulin, numbers differ)

    Nearest gold cases
        INC-1044  med_error   sim 0.94
        INC-0912  med_error   sim 0.91
        INC-0771  med_error   sim 0.89
        INC-2041  delay       sim 0.82
        INC-0344  med_error   sim 0.80
```

Techniques:

| Method | Rule of thumb |
| --- | --- |
| *k*-NN majority ([K-NN](#k-nn)) | Odd *k* (5, 7); class = mode of neighbors |
| Similarity-weighted vote | Weight each vote by cosine; one 0.94 beats two 0.80s |
| Class-specific similarity | Score = mean sim to class A minus mean sim to class B |
| Nearest-neighbor distance | If even the closest gold case is far, **abstain** |
| Neighborhood agreement | 5/5 same class → high confidence; 3/2 split → review |
| Average top-*k* similarity | How “in-distribution” is this ticket? |

Gold cases are a **precedent library**, not only a train set. They stay useful as neighbors after `fit`. New gold rows improve retrieval without retraining a head.

This is case-based reasoning with a vector index ([FAISS / Chroma / Qdrant](#indexes-where-vectors-live)), or [K-NN](#k-nn) in embedding space.

**Strengths:** you can show the five cases; updates by adding rows; natural abstention; no second net.

**Weaknesses:** a thin library leaves holes; similarity is not rubric satisfaction (two printer tickets can both be No; two allergy notes can disagree on near-miss); needs a decent embedder and a clean gold index.

Here retrieval *is* the classifier (the vote). In the next architecture it only supplies evidence.

---

### Retrieval-augmented LLM classification

Give an LLM two kinds of retrieved context:

1. the **formal criteria** — the codebook chunk that applies (printer scope, access, med build, result routing), not the entire policy dump; and
2. **similar expert-adjudicated cases** (with their Evidence Present labels and short rationales).

```text
    new record
        │
        ├─→ retrieve applicable rubric sections
        ├─→ retrieve similar gold cases
        ▼
    LLM: evaluate evidence against criteria
        │
        ▼
    class + rationale + confidence
```

Call this **retrieval-augmented classification** or **retrieval-augmented reasoning**. [RAG](#rag) is retrieve → add context → generate. It is not itself a classifier. The decision is whatever you run after the prompt: a JSON parse, a rubric engine, or — if you skip that — whatever the model wrote.

**Useful when** the codebook is long, the language is hedged, similar cases settle near-misses, or reviewers need a short rationale.

**Not useful when** the criterion is a structured threshold (`glucose < 54`) — use a rule. Skipping retrieval is not RAG. Unpinned sampling will not give the same answer tomorrow unless you constrain outputs and pin versions.

Score [faithfulness](#faithfulness): did the model use the retrieved cases, or ignore them?

---

### Criterion-by-criterion LLM reasoning

Do not prompt only “classify this record.” The codebook already decomposes the job. The model assigns **Evidence Present**. Software and closed vocabularies do the rest.

```text
    1. Read short description, description, comments / work notes, close notes.
    2. Assign Evidence Present ∈ {Yes, Maybe, No}  BEFORE any pathway labels.
    3. Fill only the fields that value unlocks (see [Evidence Present](#evidence-present)).
    4. Return JSON with the allowed strings exactly — no extra keys.
```

Structured finding (INC-1044):

```text
    score: Yes
    evidence_phrase: "Insulin 10 units given; order was 4 units"
    evidence_source: Description
    contributing_tech_ops_issue: Operational Process Issue
    clinical_activity_affected: Medication Management
    patient_safety_relevant_problem: Medication Safety
    maybe_reason: null
    roi_label: Adverse Event
    rationale: documented wrong dose reached the patient; hypoglycemia treated
```

Software then enforces the codebook gates:

```text
    if score == "No":
        all pathway fields := null
    if score == "Maybe":
        require evidence_phrase, evidence_source, maybe_reason
        do not treat as a train-positive
        route to adjudication
    if score == "Yes":
        require phrase, source, three pathway fields, roi_label
        maybe_reason := null
    if any field not in the allowed list:
        invalid output → count as a system error, not as a wrong class
```

For INC-3310 (caught allergy, no dose given):

```text
    First-pass rater: Maybe
    maybe_reason: Edge Case   (or Plausible Safety Pathway)
    After the written near-miss rule is applied in adjudication:
        Yes  if the codebook counts intercepted med errors
        No   if the codebook requires the drug to reach the patient
```

Same ticket text, different logic. Change the gate; do not relabel the archive.

When the narrative is messy, a short inner checklist (not a substitute for the codebook):

```text
    A  Production clinical environment?     (training → usually No)
    B  Scope beyond one person's convenience?
    C  Plausible effect on care, workflow, or a safety control?
    D  Documented facts, not invented harm?
```

**Why the split helps**

- You can see whether the miss was Evidence Present, a pathway field, or a gate bug.
- [Component-level evaluation](#component-level-evaluation) is possible (Evidence Present 92%, `clinical_activity_affected` 81%).
- Experts review findings and a copied span.
- A fixed field list makes `Yes/Maybe/No` and the pathway labels easy to parse.

**Failure modes:** invented quotes; pathway fields on a **No**; **Maybe** on every clinical-adjacent IT ticket; skipping the gate and letting the LLM apply the logic in prose.

Use the official system prompt and user prompt in [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md). Pin temperature 0. Prefer one ticket per call. Apply the Yes / Maybe / No gates in Python after the JSON parse — do not trust the model to leave pathway fields null on a No.

---

### Hybrid detector architecture

Start from the official template. Turn pieces off one at a time and measure. The LLM step **is** [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md), not a homemade “classify this ticket” prompt.

```text
                         NEW RECORD
                              |
                    Written codebook rules first
                    (training env, one-person login/printer,
                     routine config, BCA setup, …)
                              |
              rule already Yes or No? ──yes──► done
                              │ no
                              ▼
              optional first pass (TF–IDF or embed + logistic)
              only auto-close tickets that are very clearly No
              (almost no real Yes tickets may slip through)
                              |
              still undecided? ──yes──► official scoring prompt
                              │                    │
                              │         optional: add similar
                              │         labeled cases or the matching rule
                              ▼
                    Software checks from the codebook
                    (Yes / Maybe / No decide which fields get filled)
                              |
               +--------------+--------------+
               |              |              |
        Evidence Present   Maybe / unsure    Phrase + pathway
           Yes or No         → a person reviews
```

| Piece | Role |
| --- | --- |
| Rules on fields | The codebook cases that do not need a model |
| Optional first pass | Skip the LLM only on tickets that are very clearly No |
| Official scoring prompt | Decides the leftover tickets; writes the full JSON |
| Vector search | Optional: similar labeled cases, or the matching rule text |
| Software checks | Fill or clear fields from Yes / Maybe / No |
| Labeled examples | Similar cases, scoring, and human review |

A trained [Keras](#keras) net is not in this diagram. Add it only if [experiments](#experiments-to-run) show a real gain on Evidence Present **and** you do not need the pathway fields from that model.

---

### Using expert labels effectively

Expert labels remain useful even if you never train a neural net.

| Use | What the labels do |
| --- | --- |
| Supervised training | Fit logreg / SVM / trees / (maybe) a net |
| Retrieval precedents | Neighbors for *k*-NN and for RAG prompts |
| Few-shot examples | In-context cases for an LLM |
| Evaluation | The only honest way to score |
| Thresholds | Operating point on [precision–recall](#precisionrecall-tradeoff) |
| Error analysis | Where each architecture fails |
| Calibration | Does 0.8 mean 80%? |
| Ambiguity mining | Where experts split |
| Inter-rater reliability | How solvable the task is |
| Held-out test set | Reviewed labels nobody used while building the model |

**First pass vs reviewed.** A single rater’s marks are useful and noisy. **Maybe** means not ready to train on. After review, the ticket is Yes or No. Train on reviewed Yes/No (or on first-pass Yes/No if you must). Never treat an unreviewed Maybe as a Yes. Compare methods on the reviewed labels. If you tune on the test set, it is no longer a test set.

**Disagreement is useful.** Persistent splits on INC-3310 mark ambiguous records or a hole in the rules. The codebook already has `maybe_reason` values: Insufficient Information, Plausible Safety Pathway, Missing Guideline, Edge Case. A very sure Yes on a ticket humans still split on is confident, not correct.

Measure how often two people agree (percent on Yes/Maybe/No, or Cohen’s κ) before chasing model accuracy. If humans agree 82% of the time, 96% vs first-pass labels may just be copying their noise.

**Strip labels before any model call.** Sheets also carry Evidence Phrase, pathway fields, Maybe Reason, ROI, Notes, and rater copies. Sending those is leakage. See [Scoring without leaked labels](#scoring-without-leaked-labels).

---

### Confidence and abstention

Not every ticket needs an automated class.

```text
    INC-1044   Yes     0.97    auto-route to safety review
    INC-2201   No      0.96    auto-close
    INC-3310   Maybe           REQUIRES HUMAN REVIEW
               (or Yes 0.54 / No 0.46 — same queue)
```

**Maybe is already abstention.** Do not map model-Maybe to Yes to raise recall. For a binary view, drop Maybe rows or treat model-Maybe as review. If adjudication later assigns Yes or No, that is a new label, not a recode at report time.

Report **coverage** (fraction auto-decided) and **accuracy on automated rows**. Accuracy on every row hides guesses on hard tickets.

Abstain when:

| Signal | Abstain when |
| --- | --- |
| Model probability | `p` in a gray band `(t_low, t_high)` |
| Probability margin | `|p_Yes − p_No|` too small |
| Retrieval similarity | max cosine below a floor |
| Neighbor agreement | *k*-NN vote is split |
| Method disagreement | rules, embed-logreg, and LLM disagree |
| Missing evidence | a required criterion is UNCLEAR |
| Conflicting criteria | extracted facts contradict |

This is selective classification. The review queue already exists. The model should shrink it without moving misses into auto-close. That is why [recall](#recall) on **Yes**, and false-negative rate, matter more than [accuracy](#accuracy).

---

### Scoring without leaked labels

A fair LLM or hybrid line holds out the labels, then scores.

```text
    1. Load the human-annotated sheet.
    2. Hold out Score / Evidence Present (and every other label column).
    3. Send only source fields to the model, one ticket per call.
    4. Compare model JSON to the held-out human labels.
```

**Always strip if present:** Score, Evidence Present, Evidence Phrase, Evidence Source, Contributing Technology or Operational Issue, Clinical Activity Affected, Patient Safety Relevant Problem, Maybe Reason, ROI Label, Notes, ServiceLineCategory, and any rater-duplicated copies of those columns.

**Send only:**

| Field | Source column |
| --- | --- |
| `incident_id` | Incident ID |
| `incident_number` | Incident Number |
| `short_description` | Short Description |
| `description` | Description |
| `comments_work_notes` | Comments WorkNotes (and Close Notes if separate) |

Keep empty fields in the prompt as empty strings. Do not omit the heading. A missing section looks like “not provided.”

Prefer **one ticket per call** when measuring human agreement. A batch lets the model smooth labels across neighbors in the same prompt.

Tickets may contain PHI. Score in an approved environment. Do not paste raw narratives into public logs.

**Primary metric:** exact match on **Yes / Maybe / No** (case-insensitive, trimmed) vs human Evidence Present. Report [accuracy](#accuracy), a 3×3 confusion matrix, per-class [precision](#precision) / [recall](#recall) / [F1](#f1-score), and **invalid outputs** (bad JSON or a value not in the allowed list). Invalid is a system defect, not a near-miss.

**Secondary metrics** — only when gold has a value:

- `evidence_source`
- pathway fields
- `maybe_reason` (Maybe rows only)
- `roi_label` (if the reviewed sheet has ROI)

Do not exact-match `evidence_phrase`, `notes`, or `rationale`. Those are free text. If you score them, use span overlap or a judged check, and say so.

Keep the three-class report as primary. A binary view may drop Maybe, or treat model-Maybe as review — never as Yes. Adjudicated Yes/No is a different gold column.

---

### Head-to-head evaluation

Use the same **adjudicated** dataset, split once:

```text
    train       — fit the statistical models; index only train examples for nearest-neighbor search
    validation  — pick thresholds, k, and prompts
    test        — held out; score every method here
```

Do not train embedders on test tickets. Do not put test cases in the search index. Do not [SMOTE](#smote) or oversample before the split.

Compare at least the [methods in the experiment list](#experiments-to-run). The minimum set:

1. Official scoring prompt ([SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md)) — **the one to beat**  
2. Written codebook rules  
3. Rules first, then the prompt on leftover tickets  
4. TF–IDF + [logistic regression](#logistic-regression) / linear [SVM](#svm)  
5. Embeddings + logistic / SVM / [XGBoost](#xgboost) or [LightGBM](#lightgbm)  
6. Embeddings + [Keras](#keras) net  
7. *k*-NN / similarity vote  
8. Prompt plus similar labeled cases  
9. Very-sure-No first pass, then the prompt  

Use the same test rows. If an LLM method uses a smaller subset, say so and also report the overlap. The official prompt is not “one more LLM idea” — it is the method the others have to beat.

Pick metrics for the cost of errors:

| Metric | Why it matters here |
| --- | --- |
| Exact match Yes/Maybe/No | Primary score vs human Evidence Present |
| Invalid JSON / illegal enum | System defect; do not fold into “wrong class” |
| [Accuracy](#accuracy) | Headline only; dangerous alone — see [class imbalance](#class-imbalance) |
| [Precision](#precision) / [Recall](#recall) / [F1](#f1-score) / [F2](#f2-score) | Yes is usually rare; report per class. F2 if misses cost more than extra alerts |
| Sensitivity / specificity | Clinical language for recall / true-negative rate |
| [ROC AUC](#roc-auc) | Ranking; secondary only — can look strong when Yes is rare |
| [PR AUC](#pr-auc) | **Primary** threshold-independent metric for rare signals |
| Confusion matrix | Where errors land (TP, FP, FN, TN) |
| Selected [threshold](#precisionrecall-tradeoff) | Operating point, chosen on validation |
| Calibration | Does 0.9 mean 90%? |
| FPR / FNR | Extra reviews vs missed Yes |
| Abstention rate / coverage | Selective classification |
| Accuracy among auto-classified | Quality of the non-abstained slice |
| Train vs val vs test | Same metrics on all three — catch [overfitting](#overfitting-and-generalization) |

If 4% of tickets are **Yes** and the model always predicts **No**, [accuracy](#accuracy) is 96% and [recall](#recall) on Yes is 0. If recall on Yes is 61% at 96% accuracy, the misses are the system.

Report per class (Yes / Maybe / No) and per pathway value. A detector that never misses med-build tickets but misses result-routing tickets is not 96% good.

LLM and hybrid lines must use the [stripped-field protocol](#scoring-without-leaked-labels).

For retrieval, also report [Recall@k](#recallk) / [nDCG](#normalized-discounted-cumulative-gain-ndcg). For LLMs, pin temperature 0 and a schema, or sample more than once if you claim stability.

---

### Evaluating the Keras classifier

This section is the scorecard for the **binary** pipeline: concatenated short description + description + work notes, vectorized, then a dense [Keras](#keras) net that emits *P*(patient-safety signal). The codebook / LLM methods above still need the three-class report. This net needs a 0/1 report.

**Why the usual headlines lie here**

1. **[Class imbalance](#class-imbalance).** About 90–95% of tickets may be negative. Always predicting “not a signal” is 90–95% [accurate](#accuracy) and catches nothing.
2. **[Capacity](#counting-trainable-parameters).** Vectorized text can create tens of thousands of features while labeled rows are few. Print `model.summary()` and read **Trainable params**. A `Dense(128)` on 10,000 inputs is already 1,280,128 parameters. A high count is a *risk*; the *evidence* of [overfitting](#overfitting-and-generalization) is a large gap between training scores and unseen validation or test scores.

**Dataset roles**

```text
    Training set    →  learn weights and biases
    Validation set  →  compare models, tune hyperparameters, pick the
                       probability threshold, decide when to stop
    Test set        →  frozen until development is done; final unbiased score
```

Use **stratified** splits (or stratified cross-validation) so each slice keeps a similar positive rate. Overfitting may be occurring when training loss keeps falling while validation loss rises, or when training metrics are substantially better than validation and test.

**Recommended report — every candidate model**

1. Number and percentage of positive and negative tickets (prevalence).
2. Trainable parameter count (`model.summary()` for a net; say “linear” for LinearSVC).
3. Confusion matrix: TP, FP, FN, TN.
4. Positive-class [precision](#precision).
5. Positive-class [recall](#recall).
6. [F1](#f1-score).
7. [F2](#f2-score) — if missing a signal is worse than an extra false alert.
8. [PR AUC](#pr-auc) as the **primary** threshold-independent metric.
9. [ROC AUC](#roc-auc) as a **secondary** ranking metric.
10. The selected classification [threshold](#precisionrecall-tradeoff).
11. Operational results **at that threshold**.
12. Training, validation, and test results **separately** so overfitting is visible.

Also report Average Precision if you compute it, and say so — AP and trapezoidal PR AUC are close but not always identical.

**Translate the numbers.** Clinical and business readers should not have to decode F2. Example:

> At the selected threshold, the classifier identifies 80 out of every 100 patient-safety signals, misses 20, and sends reviewers 260 tickets, of which 80 are genuine.

That is the 1,000-ticket walk-through (TP=40, FN=10, FP=90, 130 alerts) scaled to a “per 100 signals” sentence. Same facts as precision 30.8% and recall 80%.

**PR AUC vs ROC AUC on this queue**

[PR AUC](#pr-auc) asks: when the system retrieves signals, how pure is the alert list? [ROC AUC](#roc-auc) asks: does the model generally rank genuine signals above negatives? With rare positives, ROC AUC can look strong because FPR divides by a huge negative count. Treat PR AUC as the operational ranking metric; keep ROC AUC as a secondary separation score. Always publish prevalence next to PR AUC (random PR AUC ≈ prevalence; 0.45 is a large lift if only 5% of tickets are positive).

**Model-comparison example**

```text
                  ROC AUC    PR AUC
    DNN             0.93       0.32
    LinearSVC       0.90       0.47
```

ROC AUC alone says the DNN is stronger. The higher PR AUC says LinearSVC puts genuine signals nearer the top of the review list with fewer negatives mixed in. For a human-review workflow, LinearSVC may be the more useful model. Decide from this table plus the threshold you would actually ship — not from ROC AUC.

**Overfitting example**

```text
                    ROC AUC     PR AUC
    Training          0.99        0.96
    Validation        0.78        0.19
    Test              0.76        0.16
```

The net has memorized the training records. It does not generalize to new tickets. Do not ship it. Shrink the net, add [regularization](#regularization) / dropout / early stopping, get more diverse labels, or switch to a linear head on the same vectors — then re-read the same twelve-line report on train, val, and test.

**Threshold is a product choice.** The net emits a score in [0, 1]. Lowering the cutoff raises recall and false alerts; raising it does the opposite. There is no universally correct cutoff. Pick it on **validation** from missed-signal cost, false-alert cost, and reviewer capacity. Then quote test metrics **at that frozen cutoff**. Full numeric table: [precision–recall tradeoff](#precisionrecall-tradeoff).

---

### Component-level evaluation

Do not report only a final accuracy. Score each stage:

```text
    JSON valid + allowed enums          99%
    Evidence Present (Yes/Maybe/No)     92%
    evidence_source (when gold has it)  88%
    contributing_tech_ops_issue         84%
    clinical_activity_affected          81%   ← the hole
    patient_safety_relevant_problem     79%
    maybe_reason (Maybe rows only)      70%
    roi_label (lowest plausible harm)   74%
```

If `clinical_activity_affected` is 81%, that is the next fix — not a deeper Keras net. Two systems at 92% Evidence Present are not the same if one fails on activity.

Score Evidence Present first. A correct pathway on a wrong Yes is not a win.

For retrieval, score [precision@k](#precisionk) of neighbors and whether the right rubric chunk was retrieved ([faithfulness](#faithfulness), [context relevancy](#context-relevancy)).

---

### Cost, complexity, and marginal gain

Plot performance against cost, not only performance.

```text
    rules                         0.81  F1   minutes to run
    TF–IDF + logreg               0.88
    embeddings + logreg           0.931
    embeddings + XGBoost          0.938
    embeddings + Keras            0.939
    retrieval + criterion LLM     0.962
```

Numbers are illustrative. Measure your own.

Ask what the extra 0.001 F1 from Keras cost in training, monitoring, and explainability. Ask whether +0.024 from the hybrid moved [recall](#recall) on **Yes** enough to justify latency and LLM spend.

If the lift is within split-to-split noise, it is not a lift.

Reproducibility is part of cost. A logreg on hashed n-grams is easy to freeze. An LLM API can change under you.

---

### Further techniques

Add these when the comparison shows a gap. Skip them otherwise.

| Technique | Genuinely useful here? | Watch out |
| --- | --- | --- |
| [Ensemble](#ensemble-models) / voting | Yes — vote rules + k-NN + logreg; abstain on disagreement | Stacking on tiny *n* overfits the blender |
| Stacking | Maybe, after simple voting fails | Needs a clean blending split |
| Weak supervision | Yes, to expand first-pass labels from rules + keywords | You will encode rule mistakes as truth |
| Active learning | Yes — query the ambiguous / disagreeing tickets | Do not only sample confident errors |
| Few-shot LLM | Yes, as one method in the comparison | Sensitive to which cases you put in the prompt |
| Prototype / case-based | Yes — same family as retrieval | Sparse types have weak prototypes |
| Semantic similarity | Yes — that is the embedder | Similarity ≠ criterion hold |
| Knowledge graph / ontology | Sometimes — drug class, allergy crosswalk | Graph engineering can dwarf the classifier |
| Fixed field list and allowed values | **Required** so Evidence Present and pathway labels can be checked in code | A valid format is not the same as a correct label; still count parse failures |
| Uncertainty, calibration, conformal prediction | Yes in high-consequence queues | Conformal needs exchangeability; say so |
| Human-in-the-loop adjudication | Required, not optional | Queue design is the product |
| Disagreement detection | Yes — experts and models | |
| Rule induction | Optional insight, not a replacement rubric | Induced rules can be spurious |
| Label-noise detection | Yes when first-pass labels are cheap and messy | |
| Automated error analysis | Yes — slice by type, unit, length | |

If a technique does not change test [recall](#recall) on **Yes** or shrink the review queue, leave it out.

---

### Official scoring prompt (what I would use)

Reading [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md) changes the recommendation.

The older “start with rules, then TF–IDF, then embeddings, then maybe Keras, then maybe an LLM” list treated the LLM as an afterthought. That is the wrong default **for this queue**. You already have a versioned scoring program that follows written rules: remove labels, send five source fields, get JSON back, compare Yes / Maybe / No to the held-out human labels. The codebook is the classifier. Training is optional.

**Use this**

1. **Written rules** for the cases the codebook already states (training / test / pre-prod → No; one-person login or printer → No; entire clinical workgroup blocked → Yes; routine “please configure” with no failure → No; BCA setup with no active impact → No). Record which rule fired so a reviewer can check.
2. **The official scoring prompt** on every leftover ticket. Temperature 0. One ticket per call. Check the JSON in Python. This is the step that can write `evidence_phrase`, pathway fields, `maybe_reason`, and `roi_label`.
3. **A person reviews** model-Maybe, cases where the rules and the LLM disagree, and tickets a first-pass model is unsure about.
4. **Reviewed human labels as the way you measure**, using the template’s method — not as something you must train on.

**Do not use as the main classifier**

- A custom dense net (or any model that only outputs a class). The application needs the full label record. When codebook 0.2 becomes 0.3 you edit the prompt and re-score the reviewed sheet; you do not relabel thousands of rows and retrain a model that never wrote the phrase or the pathway fields.
- Training on unreviewed **Maybe**. The template is explicit: Maybe means “send to review.”
- Changing model-Maybe to Yes to catch more Yes tickets. That hides the review queue.

**Where trained models still help**

| Role | What to train | What they cannot do |
| --- | --- | --- |
| Simple baseline | TF–IDF or embeddings + logistic / SVM / trees on reviewed Yes/No | Pathway fields, span, rationale |
| Optional first pass | Auto-close only tickets that are very clearly No, then run the prompt | Auto-Yes; leave Yes to rules + prompt |
| Similar-case search | Nothing to train — embed the train-set examples | “Looks similar” is not “meets the rule” |

Retrain those first-pass models when the codebook changes **only if** they still save money without missing real Yes tickets. The prompt is still the source of truth.

**When something changes**

| What changed | What you do |
| --- | --- |
| Codebook / prompt 0.2 → 0.3 | Edit [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md); re-score the reviewed sheet; have people re-check new disagreements |
| New reviewed rows | Add them to the test split and, if you use similar-case search, to the train-only index |
| Different LLM vendor or version | Re-run the same prompt on the same reviewed labels; keep the winner on Yes-recall, invalid JSON, and cost |
| First-pass model gets worse | Retrain that model; do not replace the prompt |

That is cheaper and safer than treating last year’s clicks as the definition of a safety signal.

---

### Experiments to run

Run each method on the **same held-out split** of reviewed labels. Do not tune on the test set. Every LLM method uses the [stripped-field protocol](#scoring-without-leaked-labels). Use the same columns so the rows are comparable.

**What to record for every method**

| Column | How to compute |
| --- | --- |
| Exact match on 3 classes | Model `score` vs human Evidence Present (Yes / Maybe / No) |
| Confusion matrix | 3×3; look at Yes→No (missed signal) and No→Yes (false alarm) first |
| Precision / recall / F1 / F2 per class | Especially **recall on Yes** (share of real Yes tickets you caught). Use [F2](#f2-score) if misses cost more than extra alerts |
| [PR AUC](#pr-auc) / [ROC AUC](#roc-auc) | For any method that emits a score. PR AUC is the primary ranking metric; report prevalence with it |
| Invalid outputs | Bad JSON or a value not in the allowed list — do not count these as “wrong class” |
| Maybe rate | Share of tickets sent to a person |
| Auto-decided share | Tickets that were not Maybe and not held for review |
| Missed Yes among auto-closed | Real Yes tickets that never reached a person — the number that matters for safety |
| Pathway accuracy | Only on rows where a human filled that field |
| Cost | LLM calls, tokens or dollars, engineer time, wait time |

Statistical methods leave pathway columns blank. Say so. Compare them only on Evidence Present.

**Methods to try**

| # | Method | What you change | What you are testing |
| --- | --- | --- | --- |
| **0** | Two people, same codebook | Two raters | How hard the job is. If they agree 82%, 96% vs first-pass labels is copying noise |
| **1** | Official prompt, as written | [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md), temp 0, one ticket per call | **The one to beat** on Yes-recall, missed Yes among auto-closed, or cost |
| **2** | Same prompt, different model | Same template; different vendor or size | Is the gain from the prompt or from the model? |
| **3** | Prompt + 3–5 similar train cases | Fetch similar **train** examples (label + one-line reason). Never index test | Do examples help Maybe / odd cases? Do not leak test tickets |
| **4** | Shorter prompt + the matching rule | Shorter system prompt; fetch the matching codebook section (printer, access, med build, …) | Full prompt vs “only the rule that applies” |
| **5** | Written rules only | The [codebook table](#evidence-present); no LLM | How much of the sheet is already decided by policy? |
| **6** | Rules, then prompt on leftovers | Method 5 first; method 1 on the rest | Same quality, fewer LLM calls? |
| **7** | TF–IDF + logistic / linear SVM | Reviewed Yes vs No (drop Maybe); optional 3-class row | Simple word baseline. Minutes, no GPU |
| **8** | Embeddings + logistic / SVM / XGBoost | Same split as 7; one embedder from [How to choose](#how-to-choose-an-embedder) | Does paraphrase change Evidence Present? |
| **9** | Embeddings + Keras | Same vectors as 8 | Keep the net only if Yes-recall / [PR AUC](#pr-auc) goes up by a real, repeatable amount. Fill the [Keras report](#evaluating-the-keras-classifier) |
| **10** | *k*-NN / similarity vote | Search only train examples; try a few values of *k* and a similarity cutoff | Similar cases as the classifier |
| **11** | Very-sure-No first pass, then prompt | Method 7 or 8; auto-close only if `P(No)` is above a cutoff you pick on **validation**. Leftovers → method 1 | Can you cut cost without missing Yes tickets that were auto-closed? **If that miss rate is not about zero, do not use the first pass** |
| **12** | Ask three times, majority vote | Method 1, three samples (or “any Yes → review”) | Is Maybe / flip rate just random sampling? |
| **13** | Batch vs one-at-a-time | Same prompt; 10 tickets per call vs 1 | The template prefers one. See whether a batch makes labels copy their neighbors |

**Yes vs No only (optional, never instead of the main report)**

- Drop Maybe rows, or treat model-Maybe as review — never as Yes.
- Report Yes vs No separately after that.
- Do not train a Yes class on unreviewed Maybe.

**How to decide from the table**

```text
    Use method 1 unless another method
        catches more real Yes tickets  AND  does not miss more Yes
        among tickets it auto-closed  AND  still writes (or sends
        the ticket to something that writes) the full JSON record.

    Use method 6 or 11 only if almost no real Yes tickets were
        skipped by the first step, and cost or wait time drops enough to matter.

    Use method 9 only if it beats method 8 by more than normal
        split-to-split noise on Yes-recall. Even then it only
        predicts Evidence Present. It does not replace the scoring prompt.

    Stop when the next method does not change Yes-recall,
        missed Yes among auto-closed tickets, or the review-queue size.
```

Fill one spreadsheet. Numbers in this notes doc are examples; yours are the ones that count.

---

### Practical decision framework

Walk top to bottom. **Stop** when the next step does not change the held-out numbers that matter.

```text
    Start from the official scoring prompt + codebook checks.
    That is the method to use unless something else is clearly better.

    Does the codebook already decide from environment, scope, or request type
    (training env, one-person login/printer, routine config, BCA setup)?
        YES → write those [rules](#deterministic-rule-based-classification) first.
              Run them first, and also as a check on the LLM.
        NO  → continue

    Are the remaining rules fully decided by structured fields?
        YES → write rules. You are done unless the narrative overrides them.
        NO  → leftover tickets go to the official prompt.

    Do you need to cut LLM cost?
        YES → try rules then prompt (method 6) and a very-sure-No first pass (method 11).
              Use a first pass only if almost no real Yes tickets were skipped.
        NO  → call the prompt on every leftover ticket.

    Do reviewers think in similar past cases / are Maybe and odd cases the misses?
        YES → try the prompt plus similar labeled cases (method 3)
        NO  → skip until the errors say so.

    Is there labeled text and you want a simple baseline or a first pass?
        YES → TF–IDF + logistic / SVM, then embeddings + a small classifier.
              These only predict Evidence Present. They do not replace the prompt.
        NO  → you already have the prompt; start getting reviewed labels for scoring.

    Did embeddings + Keras beat embeddings + a small classifier
    by a real, repeatable amount on held-out Yes-recall?
        YES → keep the net for Evidence Present; write down why.
        NO  → do not keep the net.
```

Add a trained neural network only if the experiment shows a real, repeatable gain **and** you accept that it does not write the pathway fields.

---

### Try This: compare the methods

Use an annotated export (or the toy simulator on [pandas](#pandas-and-dataframes), knowing it is too clean). Treat **Evidence Present** as the main label. If the sheet still says **Score** in column D, it is the same field as column F on newer sheets. Work in an environment that is allowed to hold PHI.

Run the [experiment table](#experiments-to-run). Shortest useful loop:

1. **Method 0.** Two people, 50 tickets, codebook v0.2. Measure agreement first. Review Maybe and disagreements. Do not train on leftover Maybe.  
2. **Method 1.** Official prompt from [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md). [Remove every label column](#scoring-without-leaked-labels). Temp 0, one ticket per call, check JSON in Python. This is the row to beat.  
3. **Methods 5 then 6.** Codebook rules, then rules first and the prompt on leftovers.  
4. **Methods 7–8.** TF–IDF + logistic / SVM, then embeddings + a small classifier, same split. Evidence Present only.  
5. **Method 9.** Keras on the same vectors. Keep it only if held-out [recall](#recall) on **Yes** beats method 8 by more than noise.  
6. **Method 11 (optional).** Very-sure-No first pass, then method 1. Pick the cutoff on validation. **Do not use it if real Yes tickets are still being auto-closed.**  
7. Fill one table with the same columns for every method.  
8. **Decision:** use method 1 (or 6 / 11 if they earn it). A person reviews Maybe, disagreements, and unsure tickets. Keras stays only if step 5 said so.

If method 9 does not beat method 8 on held-out recall for **Yes**, do not keep the net. If nothing beats method 1 on Yes-recall without missing more auto-closed Yes tickets, use the official prompt.

---

### What this case teaches

This is a **criteria-driven** problem with text, tables, and expert labels. The decision is **[Evidence Present](#evidence-present)** (Yes / Maybe / No). Predictive models can approximate the codebook. They are not the codebook.

[SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md) is the codebook as a scoring program. **That is what I would use**, with written rules in front and a person on Maybe. Trained models are a simple baseline, or an optional first pass to save cost — not the definition of a safety signal.

- The job is a plausible safety pathway. Care impact beats ticket severity. Harm is not required. A fast fix is still a signal.
- [Rules](#deterministic-rule-based-classification) already cover training env, one-person login/printer, and routine config.
- [Maybe](#confidence-and-abstention) means send to review. Do not train on it. Do not change it to Yes.
- [TF–IDF + linear models](#tf-idf-plus-conventional-ml) are a simple baseline or first pass, not the whole application.
- [Embeddings](#text-embeddings) plus [logistic](#logistic-regression), [SVM](#svm), [XGBoost](#xgboost), or [LightGBM](#lightgbm) often remove the need for a second neural net. Compare [Keras](#keras) last, and only on Evidence Present. Score the binary net with the [Keras classifier report](#evaluating-the-keras-classifier): [PR AUC](#pr-auc) first, [ROC AUC](#roc-auc) second, train / val / test separately.
- [Retrieval](#retrieval-augmented-classification) turns reviewed labels into similar-case examples for the prompt.
- [RAG](#rag) finds text. The official prompt plus software checks decide.
- [Scoring](#scoring-without-leaked-labels) removes label columns, prefers one ticket per call, and exact-matches Yes/Maybe/No — not the free-text phrase.
- Choose from the [experiments](#experiments-to-run), [component scores](#component-level-evaluation), and [cost](#cost-complexity-and-marginal-gain). When the codebook changes, edit the prompt and re-score the reviewed labels. Do not treat last year’s clicks as the rules.

On a given export, ask:

> Which architecture produces the best combination of classification performance, reliability, explainability, maintainability, cost, and expert trust on this dataset — and still emits the full label record the codebook requires?

