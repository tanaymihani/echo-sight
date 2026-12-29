| Metric | One-step | v2 pipeline | Tool-calling agent | LangGraph graph |
|---|---|---|---|---|
| Accuracy (correct answers + correct refusals) | 73.9% | 77.2% | 83.7% | 75.0% |
| Answerable questions wrongly declined | 6.5% | 3.9% | 0.0% | 2.6% |
| Wrong answers on answerable questions | 2.6% | 1.3% | 2.6% | 1.3% |
| Partly correct answers on answerable questions | 22.1% | 20.8% | 14.3% | 26.0% |
| Out-of-scope questions declined | 15 / 15 | 14 / 15 | 13 / 15 | 15 / 15 |
| Citation precision (code check) | 84.0% | 78.6% | 78.3% | 74.8% |
| Median latency per question (timed side by side) | 0.47 s | 0.73 s | 1.27 s | 2.06 s |
| Mean tokens per question | 886 | 896 | 4,221 | 3,436 |
| Mean cost per question (list price) | $0.00032 | $0.00035 (est.) | $0.00144 | $0.00127 |

- Answering model: groq/openai/gpt-oss-120b. Judge: groq/qwen/qwen3.8-27b. Runs: onestep-groq, v2-groq, agent-groq, graph-groq. Test split: 92 questions (77 answerable, 15 out of scope).
- Graph: verifier retry on 29.3% of questions (27); caps fired: none; abstained 1.1%.
- Retries that changed the judged outcome: 14.8% of 27 (3 fixed, 1 broke).
- LangGraph graph vs One-step: accuracy difference +1.1%, 95% CI [-6.5%, +9.8%] (paired bootstrap, 10,000 resamples); McNemar p 1.000, 1.000 after Holm over 6 pairs: no clear difference.
- LangGraph graph vs v2 pipeline: accuracy difference -2.2%, 95% CI [-10.9%, +6.5%] (paired bootstrap, 10,000 resamples); McNemar p 0.815, 1.000 after Holm over 6 pairs: no clear difference.
- LangGraph graph vs Tool-calling agent: accuracy difference -8.7%, 95% CI [-18.5%, +1.1%] (paired bootstrap, 10,000 resamples); McNemar p 0.134, 0.669 after Holm over 6 pairs: no clear difference.
- Tool-calling agent vs One-step: accuracy difference +9.8%, 95% CI [+1.1%, +18.5%] (paired bootstrap, 10,000 resamples); McNemar p 0.049, 0.294 after Holm over 6 pairs: no clear difference.
- Tool-calling agent vs v2 pipeline: accuracy difference +6.5%, 95% CI [-3.3%, +16.3%] (paired bootstrap, 10,000 resamples); McNemar p 0.286, 1.000 after Holm over 6 pairs: no clear difference.
- v2 pipeline vs One-step: accuracy difference +3.3%, 95% CI [-4.3%, +12.0%] (paired bootstrap, 10,000 resamples); McNemar p 0.607, 1.000 after Holm over 6 pairs: no clear difference.
