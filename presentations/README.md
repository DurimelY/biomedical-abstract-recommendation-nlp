# Group 5 presentation — medRxiv NLP Challenge 2026

Master 2 IDS, University of Strasbourg. This summary focuses exclusively on Project 3 (Abstract Recommendation), the contribution documented by Yohaldère DURIMEL. The original 18-slide team presentation also includes three slides (16–18) about Project 1 (discipline prediction); that work is not attributed to this portfolio contributor.

## Presentation overview (slides 1–15)

| Slides | Topic |
|---|---|
| 1–3 | Biomedical literature retrieval problem and corpus: 5,058 abstracts, 465 training queries, 2,667 relevance judgments and 200 test queries. |
| 4–6 | Title and abstract concatenation, careful HTML cleaning, retention of multiple preprint versions, fixed 372/93 query split, nDCG@10 and MRR. |
| 7–9 | TF-IDF (43,326 terms), BM25 (k1=1.2, b=0.9), Rocchio feedback (k=3, beta=1.0). |
| 10–11 | Transition from lexical to semantic retrieval using pretrained all-MiniLM-L6-v2, 384-dimensional embeddings and cosine similarity. |
| 12–14 | Validation results, model comparison and test submission format checks. |
| 15 | Limitations and future work: hybrid retrieval, biomedical encoders such as MedCPT and cross-encoder reranking. |

## Validation results (93 queries)

| Method | nDCG@10 | MRR@10 |
|---|---:|---:|
| TF-IDF | 0.4244 | 0.6433 |
| BM25 | 0.4637 | 0.7013 |
| BM25 + Rocchio | 0.4692 | 0.6874 |
| all-MiniLM-L6-v2 | **0.7262** | **0.9283** |

The best neural model improves nDCG@10 by 0.2570 (25.7 points on a 0–100 scale; 54.8% relative). MRR measures mean reciprocal rank, not the percentage of queries with a relevant result at rank 1.

The presentation reports 2,000 test prediction rows, ten distinct documents per query and six successful format checks. These are submission checks, not independent retrieval performance scores. The original test submission and official test labels were not supplied.

## Original slides

The original team PowerPoint can be added here as `medrxiv_nlp_group5_presentation.pptx` if team sharing permissions allow. The original deck is not currently included in this repository. This summary is based on the supplied presentation; it is not a replacement for the original slides.
