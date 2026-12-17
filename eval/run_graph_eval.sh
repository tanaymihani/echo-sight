#!/usr/bin/env bash
# The four-arm comparison on the test split: one-step, v2, the tool-calling agent and the LangGraph graph,
# all answered by Groq gpt-oss-120b and graded by the qwen3.8-27b judge. The v2 run already exists.
# Groq's free tier allows each model about 100 requests a day (refilled one every ~14 minutes) and ~200K
# tokens. ECHO_RATE_LIMIT_WAIT makes each model call wait out a rate limit and continue, so a question that
# needs several calls is never half-spent; any other failure retries every 15 minutes and resumes from the
# cached answers. At these limits the whole comparison takes about a week.
#   bash eval/run_graph_eval.sh        (needs GROQ_API_KEY in .env)
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
L=eval/results/e2e
TEST_QUESTIONS=92
export RETRY_WAIT=${RETRY_WAIT:-900} MAX_ATTEMPTS=${MAX_ATTEMPTS:-1000} ECHO_RATE_LIMIT_WAIT=1

judge_when_complete() {    # wait until a run has every test answer, then judge it
  local run=$1; shift
  until [ -f "$L/$run.jsonl" ] && [ "$(wc -l < "$L/$run.jsonl")" -ge "$TEST_QUESTIONS" ]; do sleep 300; done
  bash eval/run_resilient.sh "$PY eval/e2e_eval.py judge --run $run $* >> $L/judge.log 2>&1"
}

# Answers, on the gpt-oss-120b quota, one run after another (the graph first).
bash eval/run_resilient.sh \
  "$PY eval/e2e_eval.py generate --system graph --provider groq >> $L/graph-groq.log 2>&1" \
  "$PY eval/e2e_eval.py generate --system onestep --provider groq >> $L/onestep-groq.log 2>&1" \
  "$PY eval/e2e_eval.py generate --system agent --provider groq >> $L/agent-groq.log 2>&1" &

# Judgements, on the qwen3.8-27b quota, as each run completes.
(
  judge_when_complete graph-groq --faithfulness
  judge_when_complete graph-groq --faithfulness --first-drafts
  judge_when_complete onestep-groq --faithfulness
  judge_when_complete agent-groq --faithfulness
) &

wait
$PY eval/e2e_eval.py report > "$L/report.log" 2>&1
echo "[$(date +%T)] ALL DONE"
