# Other search models tried on the practice questions

Printed results of runs on 26 December 2026, needed evidence in the top 4 / 8 / 20. "Old" are the 79 answerable practice
questions of the first set, "new" the 51 of the second. The rewritten question was not part of these runs: with it, every model
ran out of graphics memory on an 8 GB laptop, as Qwen3 did with the vote.

| Embedding model | Alone, old | Alone, new | With saved questions and the vote, old | With saved questions and the vote, new |
|---|---|---|---|---|
| bge-base-en-v1.5 (used) | 82.3 / 89.2 / 95.6 | 44.1 / 54.9 / 70.9 | 91.8 / 95.6 / 97.5 | 60.8 / 73.5 / 83.3 |
| gte-modernbert-base | 82.3 / 91.1 / 96.8 | 55.2 / 65.4 / 75.5 | 91.1 / 96.8 / 98.7 | 64.4 / 74.2 / 86.6 |
| granite-embedding-english-r2 | 88.0 / 95.6 / 97.5 | 44.4 / 61.1 / 76.1 | 92.4 / 96.8 / 98.7 | 66.0 / 74.8 / 86.6 |
| Qwen3-Embedding-0.6B | 86.7 / 94.3 / 97.5 | 51.0 / 57.5 / 72.2 | not finished | not finished |
| bge-large-en-v1.5 | 88.0 / 93.0 / 96.8 | 59.8 / 71.2 / 82.0 | 92.4 / 96.8 / 97.5 | 61.4 / 73.9 / 89.5 |

| Re-ranker, all 130 questions | Needed evidence in the top 4 | In the top 8 | Time for all questions |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2, decides alone (until December 2026) | 71.2% | 79.2% | 41 s |
| gte-reranker-modernbert-base, decides alone | 75.8% | 84.2% | 232 s |
| gte-reranker-modernbert-base, with saved questions | 77.7% | 84.5% | |
| ms-marco-MiniLM-L-6-v2, with saved questions and the vote (now, before the rewritten question) | 79.6% | 86.9% | |

To run them again: `python eval/search_experiments.py run --embed MODEL` and `python eval/search_experiments.py run --gte`.
