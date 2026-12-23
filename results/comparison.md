# Model comparison

| Model | Accuracy | Macro-F1 | Mean ms | p95 ms | API USD/1k | Error+API USD/1k | Explainability | Maintenance |
|---|---|---|---|---|---|---|---|---|
| rules | 0.9167 | 0.9177 | 0.053 | 0.148 | 0.0000 | 41.65 | Exact rule that fired | High: edit regexes as wording changes |
| tfidf_svm | 0.9611 | 0.9613 | 0.627 | 1.030 | 0.0000 | 19.45 | Top weighted n-grams per class | Low: relabel and retrain |
| embeddingbag | 0.9556 | 0.9555 | 0.184 | 0.281 | 0.0000 | 22.20 | Weak: opaque embeddings | Medium: retrain, tune, PyTorch dependency |
| llm_agent | 0.4667 | 0.5100 | 2428.193 | 4131.668 | 0.0706 | 266.72 | Stated reason and tool trace (not proof of internals) | Medium: prompts, model retirements, price changes |
| hybrid | 0.9833 | 0.9833 | 50.094 | 12.279 | 0.0028 | 8.35 | Stage recorded per message | High: three systems to maintain |

Error+API cost assumes $0.50 per misclassified message (an assumption; set ERROR_COST_USD). Local models have zero API fee, not zero hosting cost.

**Volume threshold:** LLM API spend passes $60/month of local-model upkeep at about 849,437 messages/month (measured price per call; upkeep is an assumption).

## Confusion matrices

### rules (macro-F1 0.9177)

| actual \ predicted | billing | bug | how-to |
|---|---|---|---|
| billing | 55 | 0 | 5 |
| bug | 1 | 51 | 8 |
| how-to | 1 | 0 | 59 |

### tfidf_svm (macro-F1 0.9613)

| actual \ predicted | billing | bug | how-to |
|---|---|---|---|
| billing | 57 | 2 | 1 |
| bug | 0 | 58 | 2 |
| how-to | 0 | 2 | 58 |

### embeddingbag (macro-F1 0.9555)

| actual \ predicted | billing | bug | how-to |
|---|---|---|---|
| billing | 56 | 3 | 1 |
| bug | 1 | 59 | 0 |
| how-to | 2 | 1 | 57 |

### llm_agent (macro-F1 0.5100)

| actual \ predicted | billing | bug | how-to | error |
|---|---|---|---|---|
| billing | 40 | 0 | 0 | 20 |
| bug | 32 | 8 | 3 | 17 |
| how-to | 9 | 0 | 36 | 15 |
| error | 0 | 0 | 0 | 0 |

### hybrid (macro-F1 0.9833)

| actual \ predicted | billing | bug | how-to |
|---|---|---|---|
| billing | 58 | 1 | 1 |
| bug | 0 | 59 | 1 |
| how-to | 0 | 0 | 60 |

## Class distribution

| label | train | test |
|---|---|---|
| billing | 240 | 60 |
| bug | 240 | 60 |
| how-to | 240 | 60 |
| total | 720 | 180 |

## Training cost

Rules: 10 hand-written rules, 2 passes (AI-assisted, no human timing). TF-IDF+SVM: 0.027s. EmbeddingBag: 0.817s final fit, 6.702s epoch search.

## Top 8 features per class (TF-IDF+SVM)

| billing | bug | how-to |
|---|---|---|
| refund | declined | identity |
| fee | contactless | activate |
| charged | working | cards |
| fees | transfer | virtual |
| purchase | work | card |
| transaction | through | physical |
| amount | broken | details |
| charge | up | activating |

## Epoch curve (EmbeddingBag, train validation slice)

| epochs | val_accuracy | train_seconds | gain_points_per_extra_minute |
|---|---|---|---|
| 5 | 0.9306 | 3.615 | - |
| 10 | 0.9375 | 0.303 | - |
| 20 | 0.9444 | 0.552 | 166.3 |
| 30 | 0.9375 | 0.812 | -159.2 |
| 40 | 0.9444 | 1.287 | 87.2 |

## Learning curve (EmbeddingBag, mean of 5 seeds)

| labels | accuracy_mean | accuracy_std | train_seconds | gain_points_per_100_labels | gain_points_per_extra_minute |
|---|---|---|---|---|---|
| 100 | 0.84 | 0.0215 | 0.131 | - | - |
| 200 | 0.8933 | 0.0166 | 0.249 | 5.33 | 2710.2 |
| 400 | 0.9233 | 0.0174 | 0.481 | 1.5 | 775.9 |
| 720 | 0.9567 | 0.0022 | 0.845 | 1.04 | 550.5 |

## Hybrid routing

ML threshold 0.61; trusted rules (train precision >= 0.97): ['account-admin', 'cannot-do', 'card-setup', 'duplicate', 'negation-failure', 'refund', 'something-broken']. Share of test messages per stage (%): {'rules': 60.0, 'ml': 37.2, 'agent': 2.8, 'ml_fallback': 0.0}. 
