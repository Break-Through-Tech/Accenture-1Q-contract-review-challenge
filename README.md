# Contract Clause Detection & Risk Triage with Accenture

**Break Through Tech AI Studio · Fall 2026 · Host company: Accenture**

A pipeline that reads a commercial contract, finds 34 types of legal clauses with a fine-tuned DistilRoBERTa model, rates each clause Low / Medium / High risk with explainable rules, and ranks contracts so reviewers open the riskiest ones first.

---

### 👥 **Team Members**

| Name | GitHub Handle | Contribution |
|---|---|---|
| Aidan Jiang | [@ajiang05](https://github.com/ajiang05) | Converted CUAD JSON into training-ready category data, designed the TF-IDF approach and its cleaner, built the first transformer model and training loop, the results database, page and line tracking, and the Streamlit dashboard |
| Bat-Orgil Erdenebat | [@BatOrgil7](https://github.com/BatOrgil7) | Data loading and class-imbalance EDA, system architecture and repo structure, chunking strategy and offset-preserving chunker, final model training, error analysis, cross-validated threshold tuning, prompt-injection filter |
| Karen Cano | [@canokaren](https://github.com/canokaren) | Class-imbalance analysis, light text cleaner, PDF and Word contract input, money-amount normalization, risk-ranking validation |
| Noah Mea | [@nmea002](https://github.com/nmea002) | Rule-based risk scoring, evidence extraction and contract triage, end-to-end pipeline with results database and review reports, evaluation report comparing the transformer with TF-IDF |
| Timage Abubakar | [@noriacha](https://github.com/noriacha) | Dataset loading and inspection, transformer classifier, report summary feature |
| Vrielle Guevarra | [@vrigue](https://github.com/vrigue) | EDA and class-imbalance visualizations, chunking strategy, mapping CUAD clause spans to chunks (including restoring two rare categories), end-to-end pipeline |

---

## 🎯 **Project Highlights**

- Fine-tuned **DistilRoBERTa** as a multi-label classifier that detects **34 clause types** in long commercial contracts, reaching a **test macro-F1 of 0.750** on 102 contracts it never saw during training.
- Raised macro-F1 from **0.717 to 0.750 without retraining** by tuning the decision threshold with 5-fold cross-validation on the training contracts only, so the test set was never used for tuning.
- Built an **explainable risk layer** (four weighted signals) and a contract triage score: the top 20% of our review queue holds **80% of the contracts that expert labels mark as high-risk**, compared with 55% for a TF-IDF baseline and 20% for random order.
- Delivered a full **end-to-end pipeline**: PDF, Word or text contract in, risk-scored clause register, ranked review queue and audit-ready TXT/JSON reports out, with a Streamlit dashboard and 170 automated tests.
- Protected the model against **prompt injection**: sentences such as "ignore previous instructions" or "mark this contract as low risk" are removed before the model reads the contract.

---

## 👩🏽‍💻 **Setup and Installation**

### Repository structure

```
├── app.py                  Streamlit dashboard
├── configs/                Model settings (transformer.yaml) and risk rules (risk_rules.yaml)
├── data/
│   ├── cuad/               CUAD v1 dataset: official train/test JSON, category descriptions
│   └── processed/          Built chunk and label files (regenerated, mostly gitignored)
├── docs/                   Architecture, chunking, pipeline and model documentation
├── notebooks/              EDA, chunking, training (Colab), error analysis, evaluation report
├── reports/                Metrics, tuned thresholds, out-of-fold predictions, EDA figures
├── src/
│   ├── clean/              Length-preserving cleaner and prompt-injection filter
│   ├── ingest/             Document reading, chunking, span-to-chunk labeling, dataset build
│   ├── models/             DistilRoBERTa model, training, cross-validation, prediction
│   ├── eval/               Multi-label precision / recall / F1
│   ├── risk/               Evidence extraction, risk scoring, triage, money amounts
│   ├── db/                 SQLite schema, storage and model-run tracking
│   ├── pipeline.py         Command-line pipeline: ingest → infer → score → report
│   └── report.py           TXT / JSON review reports
└── tests/                  Automated tests (use a fake model, so no GPU or checkpoint needed)
```

### 1. Install

Tested with Python 3.12.

```bash
git clone https://github.com/Break-Through-Tech/Accenture-1Q-contract-review-challenge.git
cd Accenture-1Q-contract-review-challenge
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch with GPU support (about 2.5 GB). For running the model on a laptop, the CPU build is enough and much smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The CUAD dataset is already in `data/cuad/`. The first model load downloads the `distilroberta-base` weights (about 330 MB) from Hugging Face.

### 2. Get a trained model

Model checkpoints are not stored in git. Either:

- **Team members:** download the trained run folder from the team's shared Drive and place it at `models/distilroberta-cuad/` (the file `models/distilroberta-cuad/run_metadata.json` must exist), or
- **Train your own:**

  ```bash
  python -m src.ingest.build_dataset       # clean, chunk and label the contracts
  ```

  Then open `notebooks/Train_transformer_colab.ipynb` in Google Colab with a GPU runtime and run it. It calls `train_and_evaluate("configs/transformer.yaml", device="cuda")`, which takes about 40 minutes on a T4 GPU and writes the run to `models/distilroberta-cuad/`.

- **Optional, re-tune the threshold** (about 3 hours on a T4; saves results to a backup folder so a Colab reset cannot lose them):

  ```bash
  python -m src.models.cross_validate --device cuda --backup-to "/content/drive/MyDrive/cuad-runs"
  python -m src.models.cross_validate --tune-only     # re-tune from saved predictions, no GPU
  ```

### 3. Review contracts

```bash
python -m src.pipeline run --cuad test:0 --report            # one CUAD test contract
python -m src.pipeline run --file path/to/contract.pdf --report
python -m src.pipeline run --cuad test:all --report          # all 102 test contracts (~13 min on CPU)
python -m src.pipeline status                                # row counts and High/Medium totals
```

Results are written to `results/cuad_results.db` (SQLite) and the review reports to `results/reports/`. Both are gitignored because they quote contract text.

### 4. Use the dashboard

```bash
streamlit run app.py
```

The **Review contracts** tab accepts a CUAD sample or an uploaded `.txt`, searchable `.pdf`, `.docx` or `.doc` file and runs the full review in one click. Legacy `.doc` files need the `antiword` utility, and scanned PDFs need OCR first. The **Prepare, train & evaluate** tab rebuilds the dataset and trains the model (use a Colab GPU for training).

### 5. Run the tests

```bash
python -m pytest
```

See [docs/PIPELINE.md](docs/PIPELINE.md) for every pipeline stage, the database tables and the report format.

---

## 🏗️ **Project Overview**

This project was completed through **Break Through Tech AI Studio**, where fellows work in teams on a real machine learning challenge set by an industry host company. Our host was **Accenture**, with guidance from our Challenge Advisor and AI Studio Coach.

**Objective.** Legal and procurement teams review tens of thousands of contracts a year. Most of the text is routine, but a small number of clauses, such as uncapped liability, non-competes or one-sided termination rights, carry real business and financial risk. Our goal was to build an auditable triage tool that:

1. **Reads** a commercial contract (text, PDF or Word),
2. **Finds** which of 34 clause types it contains,
3. **Rates** each detected clause Low, Medium or High risk using explainable rules, and
4. **Ranks** contracts so reviewers know which ones to open first.

**Scope.** Clause detection was trained and evaluated on the 510 expert-labeled contracts of the CUAD dataset. Risk scoring is rule-based, because CUAD has no human risk labels. The tool supports reviewers and does not replace legal judgment.

**Business relevance.** Manual review is slow, expensive and creates bottlenecks. A system that points reviewers to the riskiest contracts, and to the exact clause text and location that triggered each flag, lets a legal team spend its time where it matters. Explainability was a firm requirement: every flag in a report says which signals raised it, which model run produced it and where the evidence sits in the contract, so a lawyer can check it rather than trust a black box.

```mermaid
flowchart LR
    A["Contract<br/>(TXT / PDF / Word)"] --> B["Clean & remove<br/>injected instructions"]
    B --> C["Chunk<br/>510 tokens, 128 overlap"]
    C --> D["DistilRoBERTa<br/>34 clause scores per chunk"]
    D --> E["Evidence<br/>best chunk per clause"]
    E --> F["Risk score<br/>4 explainable signals"]
    F --> G["Triage<br/>ranked review queue + report"]
```

---

## 📊 **Data Exploration**

### Dataset

| | |
|---|---|
| **Source** | [CUAD v1](https://www.atticusprojectai.org/cuad) (Contract Understanding Atticus Dataset), The Atticus Project |
| **Size** | 510 commercial contracts, 13,823 expert-annotated clause spans, 41 clause categories |
| **Format** | SQuAD-style JSON: full contract text plus, for each category, the character positions of every labeled span |
| **Split** | Official contract-level split: **408 train / 102 test**, so no contract appears in both |
| **Files** | `data/cuad/train_separate_questions.json`, `data/cuad/test.json`, `data/cuad/category_descriptions.csv` |

### EDA insights

![Positive rate per category in the 408 training contracts](reports/figures/eda/positive_rate_per_category.png)

*Share of training contracts containing each clause type. The classes are heavily imbalanced: Document Name appears in 100% of contracts and Source Code Escrow in only 2.9%. Nine categories (orange) appear in fewer than 10% of contracts.*

![Distributions of contract length, span length and spans per contract](reports/figures/eda/contract_and_span_distributions.png)

*Left: contracts are long and varied (median 5,358 words, from 170 to 45,650), about 13 times longer than the 512 tokens the model can read at once. Middle: labeled spans are either very short (names and dates, a few words) or full clauses (tens to hundreds of words), with a median of 31 words. Right: a typical contract has 23 labeled spans.*

Key takeaways:

- **Accuracy is misleading.** After chunking, only **1.79%** of chunk-category labels are positive, so a model that always predicts "no clause" looks accurate but is useless. We report **macro-F1**, which weights every clause type equally.
- **Contracts must be chunked.** No contract fits in one model input, and 72% of clauses appear after the first window.
- **Rare categories will be hard.** Some clause types have only a few dozen training examples, which later proved to be the main driver of model errors.

### Preprocessing and assumptions

- **Category scope (41 → 34).** We applied a 10% cutoff on training contracts. Of the 9 rare categories, the team kept 2 (Joint IP Ownership at 9.6% and No-Solicit of Customers at 6.6%) and dropped 7: Non-Disparagement, Third Party Beneficiary, Most Favored Nation, Affiliate License-Licensor, Price Restrictions, Unlimited/All-You-Can-Eat License and Source Code Escrow.
- **Light cleaning that keeps offsets.** CUAD labels are character positions, so deleting text would misalign every label. Our cleaner replaces docket headers, page counters and source stamps with the same number of spaces.
- **Clean first, then chunk.** Each blank space costs one token. Chunking raw text and cleaning afterwards pushed 26% of chunks over the 512-token limit, so the chunker measures the cleaned text the model actually reads.
- **Chunking.** 510-token windows with a 128-token overlap give **17,324 chunks** (14,386 train / 2,938 test). 97.8% of labeled clauses fit whole inside at least one chunk.
- **Labeling.** A chunk is positive for a category when it overlaps an expert-labeled span of that category. Excluded or untrusted labels are stored as missing and masked out of the loss instead of being treated as negatives.
- **Prompt-injection filter.** Sentences that try to instruct the model are deleted before chunking. The filter changes none of the 510 CUAD contracts.
- **Assumptions.** CUAD annotations are treated as ground truth, and a category with no annotation in a contract is treated as absent.

---

## 🧠 **Model Development**

### Why these methods

- **DistilRoBERTa** reads words in context, so it can recognize a clause even when the wording differs from the training examples, which keyword methods struggle with. It has 82M parameters versus 125M for RoBERTa-base and runs about twice as fast, so it trains on a free Colab GPU in under an hour.
- **Multi-label output** (34 independent sigmoid scores) because one chunk can hold several clauses, or none.
- **Rule-based risk scoring** instead of a second model, because CUAD has no risk labels and lawyers need to see *why* a clause was flagged.
- **TF-IDF + logistic regression** as a fast, interpretable baseline to check whether the transformer is worth its extra cost.

### Training setup

| Setting | Value |
|---|---|
| Base model | `distilroberta-base` (82M parameters) + dropout 0.1 + linear head with 34 outputs |
| Input | One 510-token chunk (512 with the two special tokens) |
| Loss | Masked binary cross-entropy (missing labels do not count) |
| Optimization | Learning rate 2e-5, batch size 8, 3 epochs, weight decay 0.01, seed 42 |
| Hardware | Google Colab T4 GPU, about 40 minutes |
| Training loss | 0.089 → 0.047 → 0.035 over the 3 epochs |
| Evaluation | Once on the 102 held-out test contracts. Chunk scores are max-pooled per contract, so a clause inside an overlap counts once |
| Headline metric | Macro-F1 over the 34 categories |

### Threshold tuning

The model says "clause present" when its score is above a threshold, 0.5 by default. The first run was precise but cautious (81% precision, 70% recall), so we tuned the threshold. To keep the test set untouched, `src/models/cross_validate.py` trains 5 models, each on four fifths of the training contracts (split by contract), and scores the fifth it never saw. We chose the threshold on these out-of-fold predictions and then checked it once on test.

| Threshold strategy | Out-of-fold macro-F1 (train) | Test macro-F1 |
|---|---|---|
| Default 0.5 | 0.652 | 0.717 |
| **One global threshold, 0.24** | 0.717 | **0.750** |
| 34 per-category thresholds | 0.752 | 0.748 |

Per-category thresholds scored best during tuning but did not carry over to test, because some are fitted on as few as 27 positive contracts. We kept the simpler global threshold of 0.24. We did not add class weighting: after threshold tuning the expected gain was at most about 0.02 macro-F1, which did not justify another 3-hour training cycle.

### Risk scoring and triage

Each detected clause gets a risk score from 0 to 1:

| Signal | Weight | What it measures |
|---|---|---|
| Clause-type tier | 40% | How risky the clause type is in general (for example, Uncapped Liability vs. Governing Law) |
| Model confidence | 20% | The classifier's probability, so uncertain detections score lower |
| Restrictive keywords | 20% | One-sided wording such as "sole discretion", "without cause" or "perpetual" |
| Missing protection | 20% | A protective counterpart is absent (for example, Uncapped Liability with no Cap on Liability) |

Scores of 0.70 or more are **High** and 0.35 or more are **Medium**. A risky clause type alone cannot reach High; it also needs a red flag. Each contract's triage score is **3 × High + 1 × Medium**, and any contract with two or more High clauses is marked must-review. Tiers, weights and keywords are in the versioned file [`configs/risk_rules.yaml`](configs/risk_rules.yaml).

---

## 💻 **Code Highlights**

| File | What it does |
|---|---|
| [`src/clean/light.py`](src/clean/light.py) | `clean_transformer_text` blanks docket headers, page counters and stamps with spaces, so text length and every offset stay the same |
| [`src/clean/injection.py`](src/clean/injection.py) | `remove_injections` deletes instruction-manipulation sentences. `shift_offset` keeps page locations correct after the deletion |
| [`src/ingest/chunker.py`](src/ingest/chunker.py) | `chunk_contract` splits a contract into 510-token windows with 128-token overlap and records each chunk's character offsets |
| [`src/ingest/label_chunks.py`](src/ingest/label_chunks.py) | `label_chunks` turns CUAD's labeled spans into per-chunk True / False / missing labels |
| [`src/ingest/build_dataset.py`](src/ingest/build_dataset.py) | Runs clean → chunk → label and writes the training files to `data/processed/` |
| [`src/ingest/documents.py`](src/ingest/documents.py) | `extract_document` reads TXT, PDF and DOCX files and keeps a page map for page numbers in reports |
| [`src/models/transformer.py`](src/models/transformer.py) | `MultiLabelTransformer`: DistilRoBERTa encoder plus a 34-output classification head |
| [`src/models/trainer.py`](src/models/trainer.py) | `train_and_evaluate` trains on the 408 training contracts and evaluates once on the 102 test contracts |
| [`src/models/cross_validate.py`](src/models/cross_validate.py) | 5-fold, contract-level cross-validation and threshold tuning on out-of-fold predictions |
| [`src/models/predict.py`](src/models/predict.py) | `load_model` and `predict_contract` score a new contract exactly the way training did |
| [`src/eval/multilabel.py`](src/eval/multilabel.py) | `multilabel_metrics`: per-category precision, recall and F1, plus macro and micro averages |
| [`src/risk/evidence.py`](src/risk/evidence.py) | Picks the most confident chunk per clause and the snippet most likely to be the clause wording |
| [`src/risk/scorer.py`](src/risk/scorer.py) | `score_clauses` applies the four risk signals from `configs/risk_rules.yaml` |
| [`src/risk/triage.py`](src/risk/triage.py) | `triage_contracts` rolls clause risks up into a contract score and review rank |
| [`src/risk/amounts.py`](src/risk/amounts.py) | Normalizes money amounts such as `$1M`, `$1,000,000` and `1.000.000,00 USD` to one value |
| [`src/pipeline.py`](src/pipeline.py) | Command-line pipeline. Each stage saves to SQLite with the model run id and rules version, so every result is traceable |
| [`src/report.py`](src/report.py) | Writes the TXT / JSON review report with flags, reasons, evidence and locations |
| [`app.py`](app.py) | Streamlit dashboard for running reviews and training |

Notebooks worth opening: [`EDA_class_imbalance.ipynb`](notebooks/EDA_class_imbalance.ipynb), [`Chunking_strategy.ipynb`](notebooks/Chunking_strategy.ipynb), [`Train_transformer_colab.ipynb`](notebooks/Train_transformer_colab.ipynb), [`Error_analysis.ipynb`](notebooks/Error_analysis.ipynb) and [`Evaluation_report.ipynb`](notebooks/Evaluation_report.ipynb).

---

## 📈 **Results & Key Findings**

### Model comparison (102 held-out test contracts, 34 categories)

| Model | Threshold | Test macro-F1 |
|---|---|---|
| DistilRoBERTa, first chunk only (no chunking) | 0.5 | 0.138 |
| TF-IDF + logistic regression | 0.5 | 0.495 |
| DistilRoBERTa, all chunks | 0.5 | 0.717 |
| TF-IDF + logistic regression | tuned on validation | 0.729 |
| **DistilRoBERTa, all chunks** | **0.24 (cross-validated)** | **0.750** |

At the default threshold the model reached micro-F1 0.851, with 81% precision and 70% recall (macro averages).

### Contract triage

| Ranking method | High-risk contracts found in the top 20% of the queue |
|---|---|
| Random order | 20% |
| TF-IDF predictions + risk rules | 55% |
| **DistilRoBERTa predictions + risk rules** | **80%** |

CUAD has no human risk labels, so this is a proxy check: the risk rules are applied to the expert clause labels to mark high-risk contracts, and we measure how high our queue ranks them.

### Per-category performance (test F1)

| Strongest | F1 | Weakest | F1 (0.5 → 0.24) |
|---|---|---|---|
| Parties | 0.995 | No-Solicit of Customers | 0.20 → 0.32 |
| Document Name | 0.990 | Joint IP Ownership | 0.25 → 0.37 |
| Governing Law | 0.976 | Affiliate License-Licensee | 0.29 → 0.43 |
| Insurance | 0.970 | Liquidated Damages | 0.33 → 0.48 |
| Anti-Assignment | 0.958 | Volume Restriction | 0.09 → 0.54 |

### Key findings

- **The threshold mattered most.** Moving from 0.5 to 0.24 lifted macro-F1 from 0.717 to 0.750 with no retraining. Volume Restriction gained the most (0.09 → 0.54).
- **Errors come from too little data, not from chunk boundaries.** At the default threshold, misses outnumbered false alarms 202 to 153. A category's F1 is strongly linked to how many training examples it has (correlation +0.715) and has no link to how often its clauses are split across chunks (+0.004).
- **Chunking is essential.** Reading only the first window drops macro-F1 from 0.717 to 0.138.
- **Coverage matters.** Macro-F1 is 0.750 over the 34 modeled categories but 0.637 over the 40 categories that appear in the test set, because 6 of the 7 excluded categories still occur in test contracts. Reviewers must check those by hand.

---

## 💬 **Discussion and Reflection**

**What worked**

- **Measuring before changing.** We expected clause splits at chunk boundaries to cause misses. Error analysis showed no link (+0.004), which saved us a rewrite of the chunker and pointed us to the threshold instead.
- **Honest tuning.** Cross-validation on training contracts let us tune the threshold without touching the test set, so 0.750 is a real held-out result, not a best case.
- **Keeping it simple.** One global threshold beat 34 per-category thresholds on test, and rule-based risk scoring kept every flag explainable.
- **Keeping offsets exact.** Length-preserving cleaning and offset tracking mean every flag points back to the exact text and page in the original contract.

**What did not work, and why**

- **Rare clause types stay weak.** With only 7 to 17 test examples and a few dozen training examples, categories like No-Solicit of Customers and Joint IP Ownership remain below 0.5 F1. More data is the clearest fix.
- **The transformer's lead on clause detection is modest.** A TF-IDF model with a tuned threshold reaches 0.729 against our 0.750. The transformer's real advantage shows in ranking risky contracts (80% vs. 55% in the top 20%).
- **Small details broke the pipeline.** Blank spaces from cleaning became extra tokens and pushed a quarter of chunks over the length limit until we cleaned before chunking. Later, replacing injected text with spaces instead of deleting it shifted chunk windows and changed predictions in 3 of 6 test contracts, so we switched to deletion and shift the page map instead.
- **Fragile cloud runs.** Colab reset and wiped two 3-hour cross-validation runs. Every long run now prints its results and backs them up to Drive.

---

## 🚀 **Next Steps**

- **More data for rare clauses.** Add examples for the 7 uncovered categories and the weakest ones, such as Volume Restriction and No-Solicit of Customers.
- **Try a stronger model.** Compare a larger or legal-domain encoder against today's 0.750, and test class weighting once rare categories have more data.
- **Validate risk with lawyers.** Compare our triage ranking with contracts the Challenge Advisor ranks by hand (Spearman correlation), and check that the High / Medium boundary is stable.
- **Reviewer-ready reports.** Add OCR for scanned PDFs and a plain-language summary at the top of each report.

---

## 📝 **License**

This project was built for Accenture as part of Break Through Tech AI Studio and is not currently released under an open-source license. Please contact the team before reusing the code.

The CUAD dataset is © The Atticus Project and is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

## 📄 **References**

- Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). [CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review](https://arxiv.org/abs/2103.06268). NeurIPS Datasets and Benchmarks.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108).
- Liu, Y., et al. (2019). [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692).
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) and the [`distilroberta-base`](https://huggingface.co/distilbert/distilroberta-base) model card.
- [The Atticus Project: CUAD](https://www.atticusprojectai.org/cuad) and the [CUAD GitHub repository](https://github.com/TheAtticusProject/cuad).

---

## 🙏 **Acknowledgements**

Thank you to our Challenge Advisor, **Gopinath Kolluru** (Accenture), for the challenge and guidance; to our AI Studio Coach, **Parth Dali**, for support throughout the project; and to the **Break Through Tech AI** team for making AI Studio possible.
