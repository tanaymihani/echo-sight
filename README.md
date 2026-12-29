# Echo-Sight

A voice assistant for blind and low-vision students. Ask Northeastern University's Code of Student Conduct a question out
loud, and hear a short answer with the section and page it comes from.

It runs for free: on Groq's free API by default, or fully offline on a laptop with Ollama.

**Try it in the browser: [echo-sight-seven.vercel.app](https://echo-sight-seven.vercel.app).** Type a question or ask by voice, and
choose the tool-calling agent or the multi-agent mode, which shows each step it takes. The web version still has an older and
simpler search (keywords and a re-ranker), so the results below are not about it.

## Why

The Code is a 16-page PDF with 11,500 words. A screen-reader user who listens from the top reaches a typical answer after about
30 minutes. An expert who jumps between headings at double speed needs 27 to 49 seconds, if they recognise the right heading at
once.

With Echo-Sight you say your question, and it repeats what it understood, so that a mistake is noticed. With Groq the answer
starts right after that: about 9 seconds after you began to speak, or 17 for a long question. Offline it takes about 18 to 23
seconds. [How this was measured](EVALUATION.md#the-time-a-screen-reader-user-saves)

## Results

The main test has 160 questions in everyday words, written by AI helpers who never saw the Code. It compares the app before and
after its December 2026 update, which changed how it searches and gives the model eight passages to read instead of four. The
questions were locked before any experiment and used once to compare answers. In the default mode gpt-oss-120b answers on Groq,
offline a much smaller model (qwen3.5:4b) on a laptop.

<!-- SUMMARY:START -->
**Everyday questions**: 160 test questions (132 answerable, 28 out of scope).

| Metric | Default mode, before | Default mode, now | Offline, before | Offline, now |
|---|---|---|---|---|
| Right answer or right refusal | 63.1% | **77.5%** | 51.9% | **67.5%** |
| Answerable questions fully correct | 55.3% | **75.0%** | 45.5% | **66.7%** |
| The same, if the question asks one thing (89) | 69.7% | **89.9%** | 57.3% | **85.4%** |
| The same, if the question asks several things (43) | 25.6% | 44.2% | 20.9% | 27.9% |
| Answers that contradict the Code | 9.8% | 8.3% | 29.5% | **16.7%** |
| Answerable questions wrongly declined | 22.7% | **2.3%** | 4.5% | **0.0%** |
| Out-of-scope questions declined | 100.0% | 89.3% | 82.1% | 71.4% |
| Needed text among the passages the model gets | 48.0% | **86.0%** | 48.0% | **85.4%** |

**Bold**: clearly better than the other version (p < 0.05, each row on its own). Where nothing is bold, the difference can be chance.
<!-- SUMMARY:END -->

"Now" is the version of 26 December 2026. Since then the re-ranker was removed from the search, which finds about as much without it:
84.6% of the needed text instead of 86.0% in the default mode, 84.7% instead of 85.4% offline. The answers without it were only
compared offline, on 61 practice questions: 41 were right instead of 43, which is no clear difference.
[What else changed](EVALUATION.md#changes-since-this-test)

- **Many more answers are right, in both modes.** In the default mode 35 questions went from wrong to right and 12 the other way
  (p = 0.001), offline 34 and 9 (p < 0.001).
- **The model now usually gets the text it needs.** Before, it got none of it for 45% of the answerable questions, now for 8% in the
  default mode and 9% offline. So the default mode rarely gives up any more: it said "I couldn't find that" to 30 of the 132
  answerable questions before, and to 3 now.
- **Questions that ask several things are still weak.** The default mode answers 44% of them fully and the offline mode 28%. That is
  more than before, but the gain is not clear in either mode (p = 0.10 and 0.51).
- **A right answer can still mislead.** AI readers went through every right answer to an answerable question, without knowing that
  there were two versions. They found [something misleading](EVALUATION.md#what-the-grading-cannot-see) in one of nine in the default
  mode and in one of four offline. So in the default mode two thirds of the answerable questions now get an answer that is right and
  does not mislead (48% before), and offline half (30% before).
- **Two things got worse.** Offline, the first sentence starts after 13.5 seconds instead of 9.8. The default mode has not been timed
  again yet. And both modes now answer more of the 28 out-of-scope questions, which they should decline: the default mode 3 instead
  of none, the offline mode 8 instead of 5. Neither is a clear difference (p = 0.25 and 0.38), but both go the wrong way.

AI models graded every answer. No person has checked the grades yet. [EVALUATION.md](EVALUATION.md) explains how the questions were
made and how the grading was checked. It also has the other tests: what each part of the search adds, four answer modes
compared, questions in a conversation, and where the tests are weak.

### Example

A real answer from the default mode. The wording varies a little from run to run.

```
$ python app.py -q "My friend is dangerously drunk. Will I get in trouble if I call for help?"

If anyone is in danger now, call 911 or your local emergency number. Northeastern University Police in Boston:
617-373-3333.

No, you will not be subject to university disciplinary action for calling for help for a dangerously drunk
friend. The policy states that neither the caller nor the student needing assistance will be disciplined for
possession or consumption when emergency help is sought, and the caller must stay with the student until help
arrives [1].
Sources: [1] Medical Amnesty, page 8
```

All of it is read out as well. The `[1]` is left out, and the last words are "Source: Medical Amnesty, page 8."

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TB
    accTitle: From a question to a spoken answer
    accDescr: The PDF is cut into 154 passages along its headings. A question is searched for as it was asked and also as the rule that would settle it, which a small model writes. Three searches run with both wordings, by keywords, by meaning and among saved everyday questions. Their rankings are merged, and the best eight passages go to the language model. It writes a short answer with citations, which is spoken sentence by sentence and ends with the source.
    question(["Question, typed or spoken"]) --> rule["A small model writes the rule<br>that would settle it"]
    pdf[("The Code, a PDF")] --> parts["154 passages,<br>cut along the headings"]
    question --> search["Three searches with both wordings:<br>keywords, meaning,<br>saved everyday questions"]
    rule --> search
    parts --> search
    search -- "best 8 passages" --> model["The language model writes<br>a short answer with citations"]
    model --> spoken(["Spoken sentence by sentence,<br>then the source"])
```

1. **Parsing** ([document.py](echosight/document.py)). Headings are found by their font size and weight. The result is the Code's
   real outline: 9 parts, 50 sections and 18 subsections, the same as in the PDF's own accessibility tags.
2. **Chunking** ([chunking.py](echosight/chunking.py)). The text is cut into 154 passages of at most 800 characters that never
   cross a heading. Each one is indexed with its place in the outline, like `Standards of Conduct > DOXING`.
3. **Search** ([retrieval.py](echosight/retrieval.py)). Students say "my roommate hit me", the Code says "physical abuse". Three
   steps close that gap ([what each one adds](EVALUATION.md#what-each-part-of-the-search-adds)):
   - *The question is also asked as a rule.* A short model call writes the rule that would settle it, in policy words ("Students
     who experience physical abuse may request ..."). The guess can be wrong, so it is only used to search, and the answering
     model never sees it.
   - *Three searches run with both wordings:* keywords (BM25), meaning (bge-base-en-v1.5 vectors in Chroma), and the closest of
     923 [everyday questions](echosight/passage_questions.json) that were written once for the passages.
   - *Every ranking gets one vote* (reciprocal rank fusion), and the top 8 passages go to the model.
4. **Answer** ([rag.py](echosight/rag.py), [prompts.py](echosight/prompts.py)). The model answers in two to four short sentences and
   cites passages as `[n]`. When the passages don't hold the answer, it says so in a fixed sentence. Code puts a few slips right
   before anybody hears them, like a "Yes" in front of a "not" ([polish.py](echosight/polish.py)), and the app warns when an answer
   names no section. In a conversation, a question like "how long does it take?" is first completed with what came before it, and
   the app says which question it understood.
5. **Voice** ([voice.py](echosight/voice.py)). Each sentence is spoken as soon as it is written, and the citation becomes a spoken
   source: "Source: Doxing, page 9". With `--voice` you ask by speaking: a tone says that the microphone is on, and a local
   Whisper model turns your words into text.

### Tool-calling agent

With `--agent` ([agent.py](echosight/agent.py)) the model looks things up itself. It has two tools: `search_code` runs the search
above with words the model chooses, and `read_section` opens a section by its number in the table of contents. It can look again
if the first search misses. This mode scored highest on the first question set, though not by a clear margin, and it uses almost
five times the tokens.

### Multi-agent mode (LangGraph)

With `--graph` ([graph_agent.py](echosight/graph_agent.py)) four roles share the work in a LangGraph `StateGraph`:

```mermaid
flowchart LR
    accTitle: The multi-agent mode
    accDescr: The question goes to the planner, then to the tools, the answerer and the verifier. If the verifier passes the draft, it becomes the cited answer. If not, its notes go back to the planner, at most twice. If the draft fails again or a limit is hit, the answer is that it could not be found.
    question([Question]) --> planner[Planner] --> tools[Tools] --> answerer[Answerer] --> verifier{Verifier}
    verifier -- passes --> answer([Cited answer])
    verifier -- "fails, at most twice" --> planner
    verifier -- "fails again" --> none(["I couldn't find that"])
```

The planner chooses what to look up, the tools fetch it, the answerer writes, and the verifier checks. Code checks first that every
cited number is a passage that was really retrieved. Then a short model call checks each sentence against the passage it cites. If the
draft fails, the planner gets the verifier's notes and tries again, at most twice. Limits on steps (14), tool calls (9) and tokens
(20,000) stop a question that goes round in circles, and every question leaves a trace of what happened.

**It did not beat the simpler modes.** On 92 test questions of the first set, the graph got 75.0% right, the standard mode 77.2% and
the tool-calling agent 83.7%. None of these differences is clear, so the simplest and fastest of the three stays the default.
[The full comparison](EVALUATION.md#four-answer-modes-compared)

## Getting started

You need Python 3.11 to 3.14, on a Mac with Apple silicon (macOS 14 or newer) or on Linux. Echo-Sight was built and used on a Mac.
On Linux only the unit tests have been run. Speech needs eSpeak there, and the microphone needs PortAudio
(`sudo apt install espeak-ng libespeak1 libportaudio2`).

```bash
git clone https://github.com/tanaymihani/echo-sight.git
cd echo-sight
python3.11 -m venv .venv && source .venv/bin/activate      # or python3.12, python3.13, python3.14
pip install -r requirements.txt
cp .env.example .env        # add a free Groq key from https://console.groq.com/keys
python app.py               # the first start downloads the search models (about 450 MB)
```

| Command | What it does |
|---|---|
| `python app.py` | Type questions and hear answers (Groq `openai/gpt-oss-120b`) |
| `python app.py --voice` | Ask by speaking: press Enter, speak after the tone, press Enter again |
| `python app.py --mute` | Only print, for use with a screen reader |
| `python app.py --provider ollama` | Fully offline. First install and start [Ollama](https://ollama.com/download), then run `ollama pull qwen3.5:4b` |
| `python app.py -q "Can I appeal?"` | Answer one question and exit |
| `python app.py --agent` | The model searches and opens sections itself |
| `python app.py --graph` | Planner, tools, answerer and verifier, with retries |
| `python app.py --stair` | Experiment, only with Groq: decline questions that fit no section of the [table of contents](EVALUATION.md#stair-table-of-contents-routing) |
| `python app.py -v` | Also show the second wording the search used, and the timings |

**After an answer** you can say or type "repeat that", "read me that section" or "tell me more" (the rule itself, word for word),
"slower", "faster", "help" or "goodbye". Enter interrupts the voice, and Ctrl-C drops a question that takes too long.

**With a screen reader,** start with `--mute`, or you will hear two voices at once. Everything the app says is also printed.

**Where your questions go.** By default they are sent to Groq, which [does not keep them](https://console.groq.com/docs/your-data) except
for logs of up to 30 days when it looks into errors or abuse. The app says so when it starts. With `--provider ollama` they stay on
your computer. Your voice is turned into text on your computer either way.

**In danger.** When a question sounds like somebody is in danger, the app first says to call 911 and gives the number of Northeastern's
police in Boston. It goes by a list of words, so it will not notice every time.

### Search tools for other AI apps (MCP)

`python -m echosight.mcp_server` ([mcp_server.py](echosight/mcp_server.py)) gives the agents' two tools to any MCP client, such as Claude
Desktop or Claude Code, with the table of contents as a resource. It only searches, so it needs no API key. Add it to the client's
MCP config with your own path:

```json
{
  "mcpServers": {
    "echo-sight": {
      "command": "/path/to/echo-sight/.venv/bin/python",
      "args": ["-m", "echosight.mcp_server"],
      "env": {"PYTHONPATH": "/path/to/echo-sight"}
    }
  }
}
```

## Limitations

- **Answers can be wrong.** In the default mode more than one in five everyday questions does not get a right answer, one answer in
  twelve contradicts the Code, and one in nine of the right ones misleads somewhere. Offline it is one in three, one in six and one in
  four. Say "read me that section" before you act on an answer.
- **It has not been tested with people.** No blind or low-vision student has tried it yet, no person has graded its answers, and the test
  questions do not come from real students.
- **Several questions at once** often get only a part of the answer. Ask them one at a time.
- **Conversations are barely tested.** The main test asks every question on its own. There is only
  [a small practice test](EVALUATION.md#questions-in-a-conversation) with earlier questions.
- **Offline it is slow.** On an 8 GB laptop the first sentence takes 10 to 20 seconds. Ollama 0.40 keeps every prompt in memory, so the
  app reloads the model after about every second question. That takes 12 seconds, mostly while the answer is read out.
- **Offline, use the standard mode.** The 4B model is too strict as a verifier: in a small check, `--graph` declined all three questions
  it could have answered. `--agent` answered both of its test questions, but left out the citations.
- **Groq's free limits** are 8,000 tokens per minute and 100 requests per day for each model (December 2026). A question takes one request
  to the large model, a later question in a conversation two, and `--agent` and `--graph` take several.
- **One document.** The parser relies on this PDF's font styles. Another handbook would need its heading styles mapped.
- **Not legal advice.** Echo-Sight explains policy. Confirm anything important with the Office of Student Conduct and Conflict
  Resolution (OSCCR).

## Project structure

```
echosight/
  config.py       search settings and model providers (the providers can be changed in .env)
  document.py     PDF to heading tree
  chunking.py     passages that never cross a heading
  index.py        vectors in a Chroma collection on disk
  retrieval.py    keyword, vector and saved-question search, and the vote
  passage_questions.json   923 everyday questions for the 154 passages
  toc.py          table-of-contents router, after the STAIR paper (--stair)
  llm.py          streaming client for any OpenAI-compatible API
  prompts.py      all prompts
  rag.py          standard mode: reword, search, answer, cite
  polish.py       small corrections to an answer, for somebody who only hears it
  agent.py        tool-calling agent
  graph_agent.py  multi-agent mode (LangGraph)
  mcp_server.py   the two tools as an MCP server
  phrases.py      spoken commands like "repeat that", and the words that sound like an emergency
  voice.py        speech output and speech recognition
app.py            the assistant on the command line
ingest.py         builds the index (the app also does this by itself when the PDF changes)
eval/             question sets, experiments, graders and all results
tests/            unit tests, no network needed
EVALUATION.md     how it is tested, all results, and how to run them again
```

## License

For academic and research purposes.
