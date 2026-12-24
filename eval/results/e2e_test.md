| System | LLM | Overall accuracy | Answer accuracy | Faithfulness | Citation accuracy | OOS refusal rate | False refusals | First sentence p50 (s) | Total p50 (s) | Total p95 (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| agent-groq | groq/openai/gpt-oss-120b | 83.7% | 83.1% | 93.5% | 94.7% | 86.7% | 0.0% |  |  |  |
| graph-groq | groq/openai/gpt-oss-120b | 75.0% | 70.1% | 98.7% | 92.0% | 100.0% | 2.6% |  |  |  |
| onestep-groq | groq/openai/gpt-oss-120b | 73.9% | 68.8% | 94.4% | 93.1% | 100.0% | 6.5% |  |  |  |
| v1-ollama | ollama/qwen3.5:4b | 64.1% | 58.4% |  |  | 93.3% | 10.4% | 6.88 | 10.21 | 12.61 |
| v2-groq | groq/openai/gpt-oss-120b | 77.2% | 74.0% | 97.3% | 93.2% | 93.3% | 3.9% | 0.95 | 0.99 | 2.80 |
| v2-ollama | ollama/qwen3.5:4b | 60.9% | 57.1% |  | 86.7% | 80.0% | 0.0% | 5.73 | 7.56 | 10.99 |
| v3-groq | groq/openai/gpt-oss-120b | 77.2% | 74.0% | 97.3% | 93.2% | 93.3% | 3.9% | 1.00 | 1.07 | 2.80 |
| v3-ollama | ollama/qwen3.5:4b | 62.0% | 57.1% |  | 86.7% | 86.7% | 0.0% | 5.69 | 7.55 | 10.99 |

No accuracy: the run is not fully graded yet. No times: the run waited on daily limits, which inflates them; latency_dev.json has the side-by-side timing.
