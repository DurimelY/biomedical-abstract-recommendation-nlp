# Biomedical Abstract Recommendation — NLP & Semantic Search

Academic project — Medical Data Science Challenge 2, Project 3 (Abstract Recommendation), University of Strasbourg, 2026.

## Overview

This project develops a ranked information retrieval system for biomedical preprints. Given a short English-language research question, the system retrieves the ten most relevant abstracts from a medRxiv corpus. It compares traditional lexical retrieval methods with dense semantic embeddings from a pretrained Sentence Transformer.

**My contribution:** Yohaldère DURIMEL — responsible for Project 3 (Abstract Recommendation) within the academic team challenge. Projects 1 (discipline prediction) and 2 (AI-written abstract detection) are outside the scope of this repository.

## Dataset

The course dataset contains medRxiv preprint abstracts collected between March and September 2026. The supplied files contain:

| Dataset | Size | Columns |
|---|---:|---|
| Corpus | 5,058 abstracts | ID, title, abstract, date |
| Training queries | 465 | query_id, query |
| Relevance judgments (qrels) | 2,667 | query_id, ID, relevance |
| Test queries | 200 | query_id, query |

Relevance judgments have grades 1 and 2. A fixed random split (seed 42) separates 372 queries for tuning from 93 for validation. The document corpus is shared across the query splits, as specified by the challenge. Raw data and individual relevance judgments are not redistributed here; see [data documentation](data/README.md).

## Methods

### Script 1 — Classical information retrieval

- HTML entity decoding, removal of selected HTML tags, lowercasing and whitespace normalization.
- Concatenation of document titles and abstracts. Multiple preprint versions are retained to preserve the challenge's relevance judgments.
- TF-IDF with English stop words, unigrams and sublinear term frequency; cosine similarity via L2-normalized sparse vectors.
- BM25 implemented with sparse term-count matrices and grid search over k1 and b; selected k1 = 1.2, b = 0.9.
- Rocchio pseudo-relevance feedback: expansion of each query using the TF-IDF centroid of top BM25 results; selected k = 3 and beta = 1.0.

### Script 2 — Neural semantic retrieval

- Pretrained `sentence-transformers/all-MiniLM-L6-v2`, used for inference (no fine-tuning).
- Dense embeddings of 384 dimensions for each title/abstract and query.
- Cosine similarity and top-10 ranking, with CPU or CUDA execution.
- The notebook defines a function to generate a test submission with columns `query_id, ID, rank`.

## Evaluation and results

The challenge's primary metric is nDCG@10, using graded relevance and an ideal ranking built from all known relevant documents. The notebooks also compute mean reciprocal rank truncated at 10 (reported as MRR).

| Method | Tuning nDCG@10 | Tuning MRR@10 | Validation nDCG@10 | Validation MRR@10 |
|---|---:|---:|---:|---:|
| TF-IDF + cosine | 0.4656 | 0.6481 | 0.4244 | 0.6433 |
| BM25 | 0.4999 | 0.7006 | 0.4637 | 0.7013 |
| BM25 + Rocchio | 0.4988 | 0.6728 | 0.4692 | 0.6874 |
| Sentence Transformer | 0.7259 | 0.9172 | **0.7262** | **0.9283** |

The dense retrieval approach achieved a 54.8% relative improvement in validation nDCG@10 over the strongest lexical method by that metric (BM25 + Rocchio). Compared with the strongest lexical MRR@10 (BM25), the relative improvement was 32.4%.

Results are transcribed from the saved notebook outputs, not from a new end-to-end execution. Official test labels, test scores, ranking and submission CSVs were not supplied. See [aggregate results](results/validation_metrics.csv).

## Presentation

The Group 5 oral presentation (Master 2 IDS, 2026) confirms the results and methodology of Project 3. See the [presentation summary](presentations/README.md), covering slides 1–15. The last three slides of the original deck describe the group's secondary Project 1, outside my personal contribution and the scope of this repository. The presentation reports that Script 2 produced a 2,000-row test submission for 200 queries, with six format checks passed; the actual submission CSV and official test scores were not supplied.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/README.md
├── notebooks/
│   ├── 01_lexical_retrieval_tfidf_bm25_rocchio.ipynb
│   └── 02_semantic_retrieval_sentence_transformer.ipynb
├── scripts/
│   ├── lexical_retrieval.py
│   └── semantic_retrieval.py
├── results/
│   ├── README.md
│   └── validation_metrics.csv
├── presentations/README.md
└── references/README.md
```

## Reproducibility

1. Install dependencies: `pip install -r requirements.txt` (Python 3 in a compatible environment; exact versions were not pinned in the original notebooks).
2. Obtain the authorized course data, extract the gzip files, and place the four CSV files in the repository root with the filenames listed in [data/README.md](data/README.md).
3. Run the notebooks with the repository root as the working directory, or from the root run:

```bash
python scripts/lexical_retrieval.py
python scripts/semantic_retrieval.py
```

For generating top-10 submissions, the script exports include small additional entry points:

```bash
python scripts/lexical_retrieval.py medrxiv2026_reco_queries_test.csv results/lexical_predictions.csv
python scripts/semantic_retrieval.py medrxiv2026_reco_queries_test.csv results/semantic_predictions.csv
```

The lexical export uses the selected BM25 + Rocchio parameters. The neural export calls the original notebook's prediction function. These added entry points are portfolio adaptations, not original challenge submissions. They have been syntax-checked, not validated end to end. The pretrained model may need to be downloaded on first use.

## Limitations

- Relevance judgments are limited to the challenge dataset and may omit useful documents; unjudged results are treated as non-relevant by the evaluation code.
- The same corpus contains multiple versions of some preprints, which can affect ranking diversity.
- The semantic model is general-purpose, not fine-tuned for biomedical retrieval. The original notebook cleans documents but encodes raw queries; truncation and its effect are not evaluated separately.
- The reported results are internal validation results, not an external benchmark or clinical validation. No assessment of study quality or clinical evidence is performed.
- The corpus contains preprints that may not have been peer-reviewed. This is a research prototype for literature discovery, not a medical decision-support tool.

## References and credits

See [learning resources](references/README.md). Course-provided tutorials are referenced, not redistributed. The notebooks are based on the provided Project 3 work; notebook metadata and installation logs were removed for the portfolio. Public sharing should respect any applicable course, team and source-data terms.

**Yohaldère DURIMEL** — Master Intelligence en données de santé, University of Strasbourg.

GitHub: https://github.com/DurimelY
