# Data documentation

Use authorized course data only. The original corpus, queries and qrels are not included. Public access to medRxiv abstracts does not establish a uniform right to redistribute the assembled dataset.

Extract the supplied gzip files and place the CSV files in the repository root:

| Expected filename | Rows | Columns |
|---|---:|---|
| medrxiv2026_corpus.csv | 5058 | ID, title, abstract, date |
| medrxiv2026_reco_queries_train.csv | 465 | query_id, query |
| medrxiv2026_reco_qrels_train.csv | 2667 | query_id, ID, relevance |
| medrxiv2026_reco_queries_test.csv | 200 | query_id, query |

The corpus is shared across query splits. Official test relevance judgments were not supplied.

Expected submission: query_id,ID,rank — ten rows per query, rank 1–10, totaling 2,000 rows for 200 test queries.
