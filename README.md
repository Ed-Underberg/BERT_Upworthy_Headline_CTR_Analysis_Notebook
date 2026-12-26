# Predicting Headline Clickability with BERT

**A deep learning approach to improving creative decisions before advertising impressions are purchased.**

This project investigates whether a model can predict which of two headlines will earn the higher click-through rate (CTR), even when the underlying story was excluded from training. It combines historical randomized A/B tests, rigorous data preparation, Bayesian soft labels, hierarchical weighting and a fine-tuned BERT ranker.

The business objective is straightforward: identify promising copy before launch, spend testing budgets more efficiently, and help creative teams make better-informed decisions.

[**Open the complete analysis notebook**](BERT_Upworthy_Headline_CTR_Analysis_Notebook_GitHub.ipynb) — includes the executed analysis, results, visualizations, integrity audits and commercial demonstration.

## Results at a glance

|Metric|Result|
|-|-:|
|Original headline observations|150,817|
|Eligible headline comparisons|115,795|
|Contributing experiments|13,168|
|Contributing story groups|5,728|
|Weighted test accuracy|**64.58%**|
|95% story-cluster bootstrap CI|63.31%–65.81%|
|Majority baseline accuracy|50.56%|
|Accuracy on high-evidence comparisons|**73.94%**|
|Reduction in CTR regret vs. majority baseline|**46.0%**|
|Retrospective relative editorial CTR lift vs. blind selection|**8.40%**|

The selected model was BERT Base Uncased with its final four encoder layers fine-tuned using Bayesian targets. Accuracy measures the ability to select the higher-CTR headline; it is **not** a forecast of absolute CTR or an equivalent percentage increase in clicks.

## Research design and data

The study combines the Exploratory, Confirmatory and Holdout files of the Upworthy Research Archive. The original archive contained 32,487 experiments. After removing experiments associated with the documented non-random testing period (June 25, 2013–January 10, 2014), 122,377 observations remained, representing approximately 426.3 million impressions and 5.6 million clicks.

### Architecture E: prevent story-level leakage

Stories can appear across multiple experiments and original archive files. To reduce leakage, experiments are linked into inferred story groups through qualifying shared ledes, normalized headlines or image identifiers. Short ledes require corroboration, and boilerplate excerpts are filtered to avoid incorrect links.

Architecture E is constructed before removing non-random experiments so that valid links between retained experiments are not lost.

Headline pairs are then generated only when they share the same story group, experiment and image but have different normalized headlines. Repeated instances of the same normalized headline within an experiment–image subgroup are quarantined because their experimental-arm identities are ambiguous.

### Train / validation / test isolation

Whole story groups are assigned to a 70/15/15 split with a fixed seed of 42. The assignment is stratified by story size and does not use outcomes.

|Partition|Story groups|Eligible pairs|Hard-label pairs|
|-|-:|-:|-:|
|Training|4,010|80,961|80,931|
|Validation|859|17,475|17,463|
|Testing|859|17,359|17,349|
|**Total**|**5,728**|**115,795**|**115,743**|

### Bayesian labels and hierarchical weighting

Two learning targets are evaluated:

* **Hard labels:** 1 if headline A has the higher observed CTR, 0 if headline B does. Fifty-two tied comparisons are excluded from hard-label classification.
* **Bayesian soft labels:** the posterior probability that headline A's underlying CTR exceeds headline B's. Each headline's CTR is modeled with a Beta(1,1) prior updated by observed clicks and impressions. Uncertain winners receive targets closer to 0.5 rather than being treated as definitive wins.

Each story contributes equally to training and evaluation, regardless of how many eligible pairs it contains. Story weight is distributed equally across eligible experiments, then across pairs within each experiment. Weights are normalized independently within each split and label framework to a mean of 1.

## Model architecture

The ranker uses a shared pretrained **BERT Base Uncased** encoder and a linear scoring head. Each headline is encoded independently, its contextual \[CLS] representation is mapped to a scalar score, and the score difference is passed through a sigmoid.

```mermaid
flowchart LR
    A\["Headline A"] --> B\["Shared BERT encoder"]
    C\["Headline B"] --> B
    B --> D\["Score A / Score B"]
    D --> E\["Score A − Score B"]
    E --> F\["Sigmoid: preference for A"]
```

The shared scorer makes the inference symmetric: reversing the order of the two headlines reverses the predicted preference. The only predictive input is headline text.

Six BERT configurations compare three fine-tuning depths (frozen, last two layers, last four layers) against two target frameworks (hard and Bayesian). The three non-neural baselines are majority class, word-count difference and unigram/bigram TF-IDF logistic regression.

Training uses PyTorch, AdamW, weighted binary cross-entropy, batch size 16, three epochs, an encoder learning rate of 2e-5 and a scoring-head learning rate of 1e-3. The best checkpoint and neural model are selected using weighted validation accuracy, with hard-label log loss breaking ties.

## Test results

|Model|Weighted accuracy|Hard log loss|CTR regret (pp)|
|-|-:|-:|-:|
|Majority baseline|50.56%|0.6931|0.2187|
|Word-count baseline|52.75%|0.6915|0.2080|
|TF-IDF + logistic regression|59.92%|0.6841|0.1462|
|Frozen BERT — hard|60.98%|0.6544|0.1406|
|Frozen BERT — Bayesian|60.52%|0.6544|0.1433|
|Last two layers — hard|63.03%|0.6352|0.1270|
|Last two layers — Bayesian|63.90%|0.6268|0.1227|
|Last four layers — hard|63.22%|0.6354|0.1237|
|**Last four layers — Bayesian**|**64.58%**|**0.6232**|**0.1182**|

Key findings:

* Contextual representations and task-specific fine-tuning outperform conventional lexical baselines.
* The four-layer Bayesian configuration improves accuracy over its hard-label counterpart by 1.36 percentage points (nominal paired 95% CI: +0.33 to +2.36 pp).
* The four-layer Bayesian configuration outperforms the two-layer Bayesian model by 0.68 pp, but its confidence interval includes zero.
* The strongest-evidence subset reaches 73.94% accuracy. This subset is defined using observed outcomes, not information available before a campaign launches.
* Validation performance peaks after one epoch, indicating that further regularization and more frequent checkpoint evaluation are worthwhile.

Confidence intervals resample entire story groups rather than individual pairs to account for within-story dependence. The four-layer extension reused the previously evaluated test split; its results are exploratory rather than a fresh confirmatory evaluation.

## Commercial application

The selected model's retrospectively chosen Upworthy headlines achieved a weighted CTR of 1.3947%, compared with 1.2867% under blind 50/50 selection: an **8.40% relative lift** (95% story-cluster CI: 7.60%–9.22%).

Illustratively, if an equivalent relative lift transferred to display advertising at a 0.050% baseline CTR and $10 CPM:

|Impressions|Media spend|Baseline clicks|Projected clicks|Incremental clicks|
|-|-:|-:|-:|-:|
|1 million|$10,000|500|542|+42|
|10 million|$100,000|5,000|5,420|+420|
|100 million|$1 million|50,000|54,200|+4,200|

Projected CTR is 0.0542%, with illustrative CPC declining from **$20.00 to $18.45**. These are hypothetical scenarios, not validated advertising outcomes or guaranteed savings.

The notebook also demonstrates the ranker using 15 independently sourced Chevrolet advertising messages, generating 105 pairwise comparisons. “Don't mistake standard for equal.” ranked highest, with a mean predicted preference of 71.96% against the other messages. No real Chevrolet campaign outcomes were used to validate this ranking.

A practical workflow is to generate candidate copy, rank it with the model, review for brand fit and factual accuracy, A/B test the finalists, then incorporate live campaign results into future training.

## Run the notebook

1. Download the notebook or clone this repository and open it in Google Colab or Jupyter.
2. Select a GPU runtime for full BERT training.
3. Run cells in order. The notebook downloads the three Upworthy archive datasets from OSF and the pretrained BERT model from Hugging Face.
4. Modeling and test artifacts are saved to the local `headline\_rebuild\_results/` directory. The commercial demonstration loads the locally trained checkpoint and tokenizer.

The notebook contains saved results for review directly on GitHub; no retraining is necessary simply to read the analysis. Regenerating the model checkpoints requires retraining; a GPU is strongly recommended. The notebook assumes these Python libraries are installed:

```bash
pip install pandas numpy scipy scikit-learn matplotlib networkx tqdm joblib transformers torch ipython
```

In Colab, retain the runtime's GPU-compatible PyTorch installation when it is already available. The notebook uses seeds 42 (partitioning) and 45 (model training); exact floating-point results may differ by hardware and library version.

## Limitations and next steps

* Story groups are inferred, not verified identifiers; story-level isolation mitigates but cannot eliminate all semantic leakage.
* Pair counts are not statistically independent; hierarchical weighting and story-cluster bootstrapping address unequal representation and some dependence.
* Bayesian labels assume independent impressions and a specified prior.
* The model is trained on one historical editorial publisher, not contemporary advertising campaigns.
* Relative preference is not absolute CTR. Real advertising A/B tests are needed to establish commercial validity.

Future work includes more frequent validation checkpoints, early stopping, lower learning rates, regularization, alternative pretrained encoders, probability calibration, and independent validation on real advertising data.

## References

* Upworthy Research Archive — datasets: [Exploratory](https://osf.io/download/3vqmp/), [Confirmatory](https://osf.io/download/vy8mj/), [Holdout](https://osf.io/download/ynf3k/).
* Devlin et al. (2018). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
* Gligorić et al. (2023). [Linguistic effects on news headline success](https://doi.org/10.1371/journal.pone.0281682).
* Ye, Yoganarasimhan, and Zheng (2024). [LOLA: LLM-Assisted Online Learning Algorithm for Content Experiments](https://arxiv.org/abs/2406.02611).

## Project team

Edmond Underberg · Maxwell Youngerman · Todd Fredrickson

University of Iowa — Tippie College of Business, Master of Science in Business Analytics, Applied Deep Learning, Fall 2026.

