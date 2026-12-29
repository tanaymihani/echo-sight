# How Echo-Sight is tested

The [README](README.md) has the main result. This file has the rest: how the questions were made, how answers are graded, what
else was measured, where the tests are weak, and how to run them again.

- [The main test: everyday questions](#the-main-test-everyday-questions)
- [Questions in a conversation](#questions-in-a-conversation)
- [What each part of the search adds](#what-each-part-of-the-search-adds)
- [The first question set](#the-first-question-set), with [the time a screen-reader user saves](#the-time-a-screen-reader-user-saves)
- [Four answer modes compared](#four-answer-modes-compared): one call, the standard mode, the tool-calling agent, the LangGraph graph
- [STAIR: table-of-contents routing](#stair-table-of-contents-routing)
- [What went wrong in v1](#what-went-wrong-in-v1)
- [Limits of these tests](#limits-of-these-tests)
- [Run it again](#run-it-again)

No person has graded an answer yet. Every grade comes from an AI model, and other AI models checked the grading.

## The main test: everyday questions

The [first question set](#the-first-question-set) was written with the Code at hand, and it shows: its questions often use the
Code's own words. So a second set was made to be fairer ([eval/data/questions_2.jsonl](eval/data/questions_2.jsonl)).

- Five AI helpers (Claude) wrote 250 questions, each in the voice of one kind of student (a first-year, an international graduate
  student, a blind student who uses voice, an athlete who runs a club, and someone accused, reporting or a witness). They
  got a list of everyday topics and never saw the Code. "my roommate hit me last night and i'm scared to sleep there" is
  one of theirs.
- Each question was labelled from the Code before any system had answered it: the passages that settle it, copied word for
  word, and the points a complete answer must make. Two other helpers checked every label. 29 questions were dropped because
  the Code leaves them open or because too many had the same answer.
- That leaves 221 questions: 61 for practice and 160 for the test. Questions on one topic are never split between the two.
- The test questions and the rules for using them were [written down and pushed](eval/data/questions_2.md) before any
  experiment was run on this set. They are used once to compare answers.
- The search compares a question with 923 everyday questions that were saved for the passages. Those did not come from the test:
  another model, gpt-oss-20b, wrote them and saw only the passages. None is the same as a test question, and they are less like
  the test questions than like the practice ones. (Cosine similarity to the closest saved question: 0.73 in the median and 0.89 at
  most for the test, 0.76 and 0.98 for practice.)

Answers are graded against the points. The judge model (qwen3.8-27b) only says which points an answer states and whether it
contradicts one. It is not told which points are required or which version wrote the answer. An answer is right when it
states every required point and contradicts none.

The judge was checked three times by another model (Claude), which saw neither its verdicts nor which version wrote an answer
([all checks](eval/results/new_questions/judge_checks.md)). On 38 practice answers the two agreed on 36 (Cohen's kappa 0.89).
On the 47 test questions whose result changed in the default mode, the check found 32 right answers now and 8 before, and the
judge 35 and 12. On the 43 that changed offline it found 30 and 10 and called 5 borderline, and the judge found 34 and 9. No
person has graded answers yet.
The judge and the offline model are both Qwen models, so a [second judge](#the-same-test-with-a-second-judge) from another family
graded the offline answers as well. The default mode's answers come from another family than the judge anyway.

These are still not questions from real students, and that is the set's main limit.

### What it shows

The [README](README.md#results) has the main numbers. This is the whole table:

<!-- NEW:START -->
| Metric | Until December 2026 | Now | Change in points (95% interval) |
|---|---|---|---|
| Default mode: needed evidence in the four best passages | 48.0% | **69.2%** | +21.2 (+12.5 to +29.9) |
| Default mode: needed evidence in all the passages the model gets (4 then, 8 now) | 48.0% | **86.0%** | +38.0 (+29.4 to +46.6) |
| Default mode: right answer or right refusal | 63.1% | **77.5%** | +14.4 (+6.2 to +22.5) |
| Default mode: answerable questions fully correct | 55.3% | **75.0%** | +19.7 (+10.6 to +28.8) |
| Default mode: the same, if the question asks one thing (89) | 69.7% | **89.9%** | +20.2 (+10.1 to +30.3) |
| Default mode: the same, if the question asks several things (43) | 25.6% | 44.2% | +18.6 (+0.0 to +37.2) |
| Default mode: answers that contradict the Code | 9.8% | 8.3% | -1.5 (-8.3 to +4.5) |
| Default mode: citations that lead to the needed evidence, in the answers that cite | 65.4% | 86.0% |  |
| Default mode: answerable questions wrongly declined | 22.7% | **2.3%** | -20.5 (-28.0 to -12.9) |
| Default mode: out-of-scope questions declined | 100.0% | 89.3% | -10.7 (-21.4 to +0.0) |
| Offline: needed evidence in the four best passages | 48.0% | **72.5%** | +24.5 (+15.8 to +33.2) |
| Offline: needed evidence in all the passages the model gets (4 then, 8 now) | 48.0% | **85.4%** | +37.4 (+29.0 to +45.7) |
| Offline: right answer or right refusal | 51.9% | **67.5%** | +15.6 (+8.1 to +23.1) |
| Offline: answerable questions fully correct | 45.5% | **66.7%** | +21.2 (+12.9 to +29.5) |
| Offline: the same, if the question asks one thing (89) | 57.3% | **85.4%** | +28.1 (+18.0 to +38.2) |
| Offline: the same, if the question asks several things (43) | 20.9% | 27.9% | +7.0 (-7.0 to +20.9) |
| Offline: answers that contradict the Code | 29.5% | **16.7%** | -12.9 (-21.2 to -5.3) |
| Offline: citations that lead to the needed evidence, in the answers that cite | 54.2% | 77.0% |  |
| Offline: answerable questions wrongly declined | 4.5% | **0.0%** | -4.5 (-8.3 to -1.5) |
| Offline: out-of-scope questions declined | 82.1% | 71.4% | -10.7 (-25.0 to +3.6) |
| Offline: first spoken sentence (median, 8 practice questions in conversations) | **9.8 s** | 13.5 s |  |

**Bold**: clearly better than the other version (p < 0.05, each row on its own). Where nothing is bold, the difference can be chance. The citations were not tested.
<!-- NEW:END -->

The details behind it:

- **The gain does not come from a few topics.** In the default mode 35 questions went from wrong to right and 12 from right to
  wrong (p = 0.001), offline 34 and 9 (p < 0.001). Both hold after correcting for the two answer comparisons that were planned.
  Questions on one topic are related; counted by topic, the gain is between 5.2 and 23.4 points in the default mode and between
  7.2 and 24.3 offline.
- **Without the right passage, the large model often gave up and the small one guessed.** Before the update the default mode wrongly
  declined 30 of the 132 answerable questions. Now it declines 3. The offline model declined only 6, but 39 of its answers
  contradicted the Code. Now 22 do. In the default mode the update did not measurably change that (13 before, 11 now, p = 0.81).
- **The better search is the larger part of what the model now gets to read.** With eight passages the old search would have
  found 63.1% of the needed evidence, and the new one finds 85.4% (86.0% in the default mode). The test does not say how many right
  answers each part brought.
- **Questions that ask several things fail twice.** The search finds only about 72% of the evidence they need, against 92.1% for
  questions that ask one thing. And where it found everything, the answer often leaves out a required point: 9 of 23 in the default
  mode, 15 of 24 offline. Letting the offline model answer each part on its own did not help: on 11 practice questions that ask two
  things, each answered three times, 17 of 33 answers were right instead of 16, and 12 contradicted the Code instead of 6
  ([all of them](eval/results/new_questions/part_by_part_check.jsonl)).
- **With everything at hand, both models still slip.** They had all the evidence in 15 of the 33 wrong answers to answerable
  questions in the default mode and in 26 of the 44 offline, and left out a point or said something wrong.
- **The wait** was measured in conversations on an 8 GB laptop, with each answer heard to its end. Single waits ran from 10 to
  20 seconds, and they grow when other programs fill the memory. This was before the re-ranker left the search, which saves about
  0.4 seconds. The speeds in the tables below are for single questions, which are faster, because a later question is first read
  in the light of the conversation.

### The same test with a second judge

gpt-oss-20b graded the same 320 offline answers. It comes from another model family than the main judge and the offline model. It is
also the model that wrote the saved questions for the search, but as a judge it only sees the question, the points and the answer:

<!-- JUDGES2:START -->
| Judge | Right until December 2026 | Right now | Change in points (95% interval) | p-value |
|---|---|---|---|---|
| qwen3.8-27b | 51.9% | 67.5% | +15.6 (+8.1 to +23.1) | < 0.001 |
| gpt-oss-20b | 55.0% | 73.8% | +18.8 (+10.0 to +26.9) | < 0.001 |

The two judges agree on 79.1% of the 320 answers. Cohen's kappa is 0.56.
<!-- JUDGES2:END -->

- **Both judges see the improvement,** and the second one sees more of it. The main judge is the stricter one, so there is no sign
  that it favours a model from its own family.
- **How many answers count as right depends on the judge.** Of the answers to answerable questions now, the second judge calls 79.5%
  fully correct and the main judge 66.7%.
- **The second judge is less reliable on refusals.** It took 6 plain refusals ("I couldn't find that in the Code of Student Conduct")
  for answers, the main judge none. So the results in this project are the main judge's.

### What the grading cannot see

The judge only looks at the points, so an answer can count as right and still mislead. That is why AI readers (Claude) went through
all 320 right answers to answerable questions, 172 from the default mode and 148 offline, from both versions. They had the question
and the Code's own text, and were not told that there were two versions ([how it was done](eval/close_reading.py)). Every answer they
flagged is saved: [default mode](eval/results/new_questions/close_reading_default.json),
[offline](eval/results/new_questions/close_reading_offline.json).

<!-- READING:START -->
| Answerable test questions (132) | Until December 2026 | Now |
|---|---|---|
| Default mode: right by the judge's points | 73 (55.3%) | 99 (75.0%) |
| Default mode: of these, nothing misleading found | 64 (48.5%) | 88 (66.7%) |
| Default mode: of these, right but misleading | 9 | 11 |
| Default mode: of these, wrong after all | 0 | 0 |
| Offline: right by the judge's points | 60 (45.5%) | 88 (66.7%) |
| Offline: of these, nothing misleading found | 40 (30.3%) | 66 (50.0%) |
| Offline: of these, right but misleading | 18 | 22 |
| Offline: of these, wrong after all | 2 | 0 |
<!-- READING:END -->

- **The update helps here too.** In the default mode there are 36 questions for which only the new version's answer is right and does
  not mislead, and 12 for which only the old one's is (+18.2 points, 8.3 to 28.0, p < 0.001). Offline it is 36 and 10 (+19.7 points,
  9.8 to 28.8, p < 0.001).
- **The large model misleads less often,** in one of nine right answers. The small one does in one of four, so offline only half of the
  answerable questions get an answer that is right and does not mislead.
- **In the default mode it is most often a rule that does not fit,** in 5 of the 11 answers. A photo sent around for a laugh is not
  "doxing", as one answer says. Others are too sure: "she cannot graduate until the conduct case is resolved", where the Code only says
  that the university may delay the degree.
- **Offline it is mostly the first or the last sentence.** 10 of the 22 misleading answers go wrong in the first one, often with a "Yes"
  that does not fit. In 9 the wrong part comes in the third sentence or later, after the question has been answered. A student whose
  roommate takes their food was told about "a hold on your record". Stopping after two sentences is no way out: of 129 practice
  answers 78 were then right instead of 82, because the third sentence sometimes holds a fact the student needs.
- **Offline, some speak to a victim about punishment.** A student who got a threat was told "you may face interim actions like
  suspension".

Code can count some of the slips in all answers:

- Offline, 4 of the 132 answers to answerable questions open with a "Yes" and then say no, like "Yes, you may not prop a dorm door
  open". In the default mode none does. The app now drops a "Yes" that stands in front of a "not".
- 8 of the 160 answers in the default mode and 11 offline (5 and 8 before the update) open with "Yes" when the question asked
  something else, like "how many days after a hearing do they tell you the result". The app now leaves that "Yes" out.
- 6 of the 160 answers in the default mode and 13 offline (1 and 11 before the update) give the office a name that does not exist, like
  the "Office of Student Conduct and Community Relations". It is the Office of Student Conduct and Conflict Resolution. The app now
  corrects the name.
- Offline, 17 of the 160 talk about "the passages", which the listener has never heard of. In the default mode none does. The app now
  says "the parts of the Code I found".
- Offline, 10 of the 132 answers to answerable questions name no section, and only 5 of those are right (83 of the other 122 are). In
  the default mode every answer that is not a refusal names one. The app now warns the listener when an answer names none.

### Changes since this test

The test was run with the version of 26 December 2026 and is not repeated for small changes. Since then:

- **What the listener hears.** The app corrects the slips described above (the wrong or misplaced "Yes", the talk of passages and the
  wrong office name) and reads out only the site's name of a web address.
- **In a conversation** it rewords fewer questions (next section) and says which question it understood. A question that it declined
  now stays part of the conversation.
- **The search no longer uses the re-ranker** ([why](#on-everyday-questions)). On the locked questions it finds as much of the needed
  evidence without it: offline 84.7% instead of 85.4% (-0.6 points, -3.4 to +2.1;
  [numbers](eval/results/new_questions/final_search_shipped.md)), in the default mode 84.6% instead of 86.0% (-1.4 points, -4.5 to
  +1.5; [numbers](eval/results/new_questions/final_search_shipped_hosted.md)). This was looked up after the decision, which only used
  practice questions.
- **Its answers were only compared on practice questions.** Of the 61, the offline model got 41 right without the re-ranker and 43
  with it. Of the 51 answerable ones it got 34 right both times (3 changed each way), and 7 answers contradicted the Code both times
  ([numbers](eval/results/new_questions/no_reranker_practice.md)). It declined 7 of the 10 out-of-scope questions instead of 9, so
  that was checked again with all 25 practice questions of this kind, each asked twice, with a slightly longer prompt that was not
  adopted. The fixed refusal came in 34 of 50 answers without the re-ranker and in 37 with it
  ([all answers](eval/results/new_questions/out_of_scope_check.jsonl)). None of these is a clear difference.

## Questions in a conversation

The main test asks every question on its own. In the app a question can follow others ("and how long does that take?"), so the
model first rewords it to make sense alone. Models reword every question, also one about something new. That is why the app now
uses the new wording only if it brings in something from the conversation, like "my packages" for "it".

A small practice test with the offline model asked 51 questions, each after two others on different topics, and 27 follow-ups
that make no sense without the question before them:

<!-- CONVERSATION:START -->
| Offline, practice questions | Needed evidence in the 8 passages | Fully correct | Contradicts the Code |
|---|---|---|---|
| 51 new questions: asked alone, for comparison | 82.7% | 66.7% | 13.7% |
| 51 new questions: always reworded (until December 2026) | 78.4% | 58.8% | 21.6% |
| 51 new questions: reworded only if that adds something from the conversation | 80.7% | 58.8% | 19.6% |
| 27 follow-ups: always reworded (until December 2026) | 85.2% | 63.0% | 11.1% |
| 27 follow-ups: reworded only if that adds something from the conversation | 88.9% | 66.7% | 11.1% |
<!-- CONVERSATION:END -->

- **The answers did not measurably change.** 47 of the 78 were right with the old way and 48 with the new one. The rule stays
  because it finds a little more of the needed text.
- **Half of the new questions are still reworded,** 25 of 51, because the models like to add words that also came up before, such as
  "specific" or "process". No harm was found: 3 of these answers were worse than when the question was asked alone, and 4 were better.
- **A new question may do worse inside a conversation than alone:** 30 against 34 of 51 right. That difference is too small to be
  sure of (p = 0.42).
- **"Tell me more" reads out the rule itself, not a longer answer.** The offline model was also asked to add what its answer had left
  out. Of the 51 answerable practice questions, 1 answer became right that way and 2 stopped being right
  ([all of them](eval/results/new_questions/more_check.jsonl)).
- **One run of a small model is noisy.** The old way answered the same 78 questions twice, and 17 of them changed between right
  and wrong. A difference of a few answers in one run means nothing. The intervals of the main test allow for that.

## What each part of the search adds

### On everyday questions

The search was chosen on 130 answerable practice questions: 79 from the first set and 51 from the second.

<!-- STEPS:START -->
| Search | Needed evidence in the top 4 | In the top 8 | Change in the top 4, in points (95% interval) |
|---|---|---|---|
| Until December 2026: words and vectors, the re-ranker decides | 71.2% | 79.2% |  |
| The re-ranker gets one vote instead of deciding | 71.4% | 77.3% | +0.3 (-4.7 to +5.3) |
| Saved everyday questions added, the re-ranker decides | 72.7% | 81.8% | +1.5 (+0.0 to +3.8) |
| Saved questions, the re-ranker gets one vote | 79.6% | 86.9% | +8.5 (+2.7 to +14.6) |
| Saved questions and the question as a rule, the re-ranker gets one vote (in the locked test) | 84.9% | 90.5% | +13.7 (+6.8 to +21.0) |
| **Saved questions and the question as a rule, no re-ranker (now)** | **84.6%** | **90.9%** | +13.5 (+6.5 to +20.8) |
<!-- STEPS:END -->

What the practice questions show:

- **The re-ranker was hiding the right passage.** While it had the last word, the saved everyday questions added only 1.5
  points. With the re-ranker as one vote among the searches, they added 8.2 (from 71.4% to 79.6%).
- **All of the gain is on everyday questions.** On those, the needed evidence in the top 4 went from 40.2% to 74.5%. On the
  first set's practice questions it stayed at 91.1%.
- **The re-ranker is no longer worth its time.** Without it the search finds as much of the needed text, in 0.13 seconds instead of
  0.51. So since 29 December 2026 the app leaves it out. Only `--stair` still loads it, because its scope gate needs the score.
- **Splitting a question did not help.** 13 of the 130 questions can be cut into parts, like "how many days do I have to appeal and who
  do I send it to". Searching for each part as well found 82.1% of the text they need in the top 8, against 85.9% without it.
- **Bigger or newer models were not worth it.** Four other embedding models mostly found more on their own, but made no clear
  difference once the rankings were combined. A newer re-ranker (gte-reranker-modernbert-base) did better than the old one
  when it had the last word, but not better than the votes, and it was several times slower
  ([numbers](eval/results/new_questions/other_models.md)).
- **Eight passages looked better than four.** The offline model got 70.5% of the 61 new practice questions right with eight,
  against 60.7% with four. That was not yet a clear difference (p = 0.15), so the test had to decide.
- **Other wordings of the answer prompt did not help.** Four of them gave 55.7% to 65.6% with four passages, against 60.7%
  ([all of them](eval/results/new_questions/answers_practice.md)). Two later ones gave 68.9% and 65.6% with the search the app has now,
  against 67.2% ([numbers](eval/results/new_questions/no_reranker_practice.md)). None was adopted.

### On the first question set

This table is about the search until December 2026, which is the row marked "final". Each row
adds one change to the row above it. The "alt" rows swap one component of the final configuration instead. These are
test-split numbers, computed once after the settings were fixed on dev ([dev table](eval/results/retrieval_dev.md)). Latency
covers query embedding, BM25, fusion and reranking on an M2 CPU.

<!-- ABLATION:START -->
| Configuration | Hit@1 | Hit@5 | MRR@10 | Evidence recall@4 | Latency p50 |
|---|---|---|---|---|---|
| **v1 baseline** (regex sections, 500/80 chunks, MiniLM, dense) | 51.9% | 75.3% | 0.619 | 72.7% | 8 ms |
| v2 parsing + heading-aware chunks | 59.7% | 84.4% | 0.703 | 80.5% | 6 ms |
| + heading path prepended to chunks | 64.9% | 84.4% | 0.740 | 82.5% | 7 ms |
| bge-small-en-v1.5 embeddings | 68.8% | 87.0% | 0.763 | 83.1% | 12 ms |
| bge-base-en-v1.5 embeddings | 74.0% | 85.7% | 0.796 | 84.4% | 32 ms |
| BM25 only | 62.3% | 85.7% | 0.717 | 81.8% | <1 ms |
| hybrid: bge-base + BM25 (RRF) | 71.4% | 89.6% | 0.797 | 87.0% | 37 ms |
| **+ ms-marco-MiniLM-L-6 reranker (final)** | **76.6%** | **89.6%** | **0.827** | **89.0%** | 322 ms |
| alt: bge-reranker-base instead | 79.2% | 92.2% | 0.845 | 90.3% | 1181 ms |
| alt: final with 400-char chunks | 67.5% | 87.0% | 0.761 | 85.1% | 155 ms |
| alt: final with 1200-char chunks | 75.3% | 90.9% | 0.825 | 89.0% | 311 ms |
<!-- ABLATION:END -->

What the ablation shows:

- **Consistent overall gain.** Hit@1 improves by +24.7 points on test and +19.0 on dev. Individual steps vary
  more between the splits: parsing alone gives +7.8 points on test but only +1.3 on dev. Read the per-step
  numbers as directional.
- **BM25 matters on policy text.** Students and the Code share many exact terms ("appeal", "hazing",
  "Husky Card"), so BM25 alone is competitive and costs under a millisecond. Fusing it with dense
  retrieval gives the best candidate pool.
- **Reranker choice is a latency tradeoff.** bge-reranker-base scores 2–3 points higher but takes about
  1.1 s per query on CPU. For a voice interface the 0.2–0.3 s MiniLM model is the better default; switch with
  `RetrievalConfig.reranker`.
- **No chunk size is clearly best.** Against 800 characters, 400 gained 1.3 points of Hit@1 on dev but lost 9.1 on
  test, and 1200 gained 3.8 on dev but lost 1.3 on test. 800 stays as the middle choice, since 1200 sends the LLM up
  to 50% more text.

## The first question set

[eval/data/questions.jsonl](eval/data/questions.jsonl) holds 186 questions, split 50/50 into dev and test,
stratified by type:

| Type | Count | Example |
|---|---|---|
| Direct | 34 | "How does the Code define bullying?" |
| Detail | 55 | "How many days do I have to file an appeal?" |
| Scenario (everyday wording, no policy terms) | 57 | "My friend is dangerously drunk. Will I get in trouble if I call for help?" |
| Multi-section | 10 | "If I'm caught with alcohol a second time, what sanctions should I expect, and could my parents be notified?" |
| Out of scope (18 near-misses, 12 unrelated) | 30 | "How do I appeal a campus parking ticket?" |

Each answerable question has a reference answer and one or more **evidence quotes**, copied verbatim from
the PDF. A test checks that every quote really appears in the document. A retrieved passage counts as
relevant only if it contains an evidence quote. Because this doesn't depend on how a pipeline splits the
text, v1 and every v2 variant are scored the same way. When a long quote is cut by a chunk boundary, a
chunk holding at least half of it at the cut (the chunk ends with the quote's beginning or starts with its
end) still gets credit, which avoids penalising v1's character-based chunks.

Before the final scoring, a separate model instance independently audited every label against the PDF.
It found 14 items to fix, including 4 reference answers that overstated the Code and quotes that were too
generic, and it showed that the original partial-credit rule credited unrelated passages. All of it was
corrected and every number re-computed. The audit found all 30 out-of-scope labels correct.

The questions were written for this project with AI assistance. Every label is checked programmatically,
but the set has not been reviewed by OSCCR staff.

### Results

These numbers are for the app before the December 2026 update, on the 92 questions of the test half. The set was written with
the Code at hand, and it turned out to be too easy: the same search found 89.0% of the needed evidence on it, but only 48.0%
on the everyday questions above. "v1" is the first version of the
project ([what went wrong in it](#what-went-wrong-in-v1)), and "v2" is the Echo-Sight of these tables.

<!-- RESULTS:START -->
**Retrieval**: 77 answerable test questions, no LLM involved.

| Metric | v1 | Echo-Sight |
|---|---|---|
| Top-ranked passage contains the answer (Hit@1) | 51.9% | **76.6%** |
| Answer in the top 5 passages (Hit@5) | 75.3% | **89.6%** |
| Required evidence among the 4 passages the LLM sees | 72.7% | **89.0%** |
| Mean reciprocal rank (MRR@10) | 0.619 | **0.827** |

**Answers**: 92 test questions (77 answerable, 15 out of scope).

| Metric | v1 pipeline<br>(local qwen3.5:4b) | Echo-Sight offline<br>(local qwen3.5:4b) | Echo-Sight default<br>(Groq gpt-oss-120b) | Echo-Sight agent, tool use<br>(Groq gpt-oss-120b) |
|---|---|---|---|---|
| Overall accuracy (correct answer or correct refusal) | 64.1% | 60.9% | 77.2% | 83.7% |
| Answer accuracy (fully correct, LLM-judged) | 58.4% | 57.1% | 74.0% | 83.1% |
| Partly or fully correct | 85.7% | 98.7% | 94.8% | 97.4% |
| Faithful to the retrieved passages (LLM-judged) | — | — | 97.3% | 93.5% |
| Citations point to the evidence | — | 86.7% | 93.2% | 94.7% |
| Out-of-scope questions declined | 93.3% | 80.0% | 93.3% | 86.7% |
| Answerable questions wrongly declined | 10.4% | 0.0% | 3.9% | 0.0% |
| Required evidence in the LLM's context | 77.3% | 89.0% | 89.0% | 94.8% |
| Tokens per question (prompt + answer) | 997 | 846 | 896 | 4,221 |
| First spoken sentence, median | 6.9 s | 5.7 s | 0.9 s | 1.3 s |
| Full answer, median | 10.2 s | 7.6 s | 1.0 s | 1.3 s |
| Full answer, 95th percentile | 12.6 s | 11.0 s | 2.8 s | — |

Judge: groq/qwen/qwen3.8-27b. Citation accuracy is computed without a judge. The v1 pipeline does not cite. The agent's speed comes from the side-by-side timing under [Four answer modes compared](#four-answer-modes-compared), where the default mode took 0.7 s.
<!-- RESULTS:END -->

What these numbers show:

- **Offline, v2 stopped the wrong refusals but gave no more fully correct answers than v1.** With the same local 4B
  model, v1 wrongly declined 8 of 77 answerable questions and v2 declined none (p = 0.008). Answers that were at
  least partly correct rose from 85.7% to 98.7% (p = 0.002). Fully correct answers did not improve: 57.1% against
  v1's 58.4%. Overall accuracy was 60.9% against 64.1%, not a clear difference (p = 0.68). v2 declined 12 of the 15
  out-of-scope questions with the standard sentence and v1 declined 14.
- **The current prompt scored lower offline than the older one here, but not on new questions.** The 30 October run of
  v2 offline used an earlier answer prompt and got 71.4% fully correct on the same passages with the same judge
  (p = 0.013 for the drop). The prompt was changed so that a "Yes" or "No" answers the question as asked. On 61 new
  practice questions the older prompt was no better (57.4% right, against 60.7%), so the current one stays.
- **When the default mode declines, it has a reason.** All 3 answerable questions it declined had no evidence
  in the 4 retrieved passages, and it said so rather than guessing. 97.3% of its answers were fully supported by
  their passages.
- **Everyday wording was the main weakness.** The default mode got 57.1% of the "scenario" questions fully
  correct, against 85.2% of detail questions. For half of the ones it missed (6 of 12), the evidence was not
  among the retrieved passages. The tool-calling agent picks its own search words and got 78.6% of them. This is what the
  December 2026 update set out to fix.
- **Speed.** With Groq the first sentence was spoken after about a second. The next section compares that with listening to the PDF.

### The time a screen-reader user saves

How long does it take to reach the answer in the PDF with a screen reader, and how long with Echo-Sight? The app was timed before
the December 2026 update. Offline it is slower now, as [the main test's table](#what-it-shows) says.

<!-- LISTENING:START -->
| Way to the answer | Median | 90th percentile |
|---|---|---|
| Listen from the top of the PDF at 180 words/min | 30 min | 52 min |
| Expert at 360 words/min, from heading to heading | 49 s | 92 s |
| Expert at 360 words/min, level by level | 27 s | 58 s |
| Ask (4.0 s) and hear the first sentence: Echo-Sight offline (local qwen3.5:4b) | 9.7 s | — |
| Ask (4.0 s) and hear the first sentence: Echo-Sight default (Groq gpt-oss-120b) | 4.9 s | — |
| Ask (4.0 s) and hear the first sentence: Echo-Sight agent, tool use (Groq gpt-oss-120b) | 5.3 s | — |
<!-- LISTENING:END -->

The two experts are assumed to recognise the right heading at once, which makes them hard to beat. "Level by level" means
jumping from part to part first, then through the sections of the right part. The app's rows count the time to say the question
(4.0 seconds for 10 words, at 150 words per minute) and the wait for the first sentence.

**By voice it takes longer now.** The app turns the question into text (about 0.5 seconds) and then repeats what it understood, so that a
misheard question is noticed. That takes 4 seconds for these questions, so with Groq the answer starts about 9 seconds after the
student begins to speak. The everyday questions are longer, 23 words in the median: 9 seconds to say and almost 7 to repeat, about
17 in all. Offline nothing is lost, because the model needs longer than the repeating: 18 seconds for a short question, 23 for a long
one.

There is one more difference: the experts end up at the rule itself, while the app's answer can be wrong. That is why "read me that
section" reads the rule out.

### A second judge for the offline runs

The main judge and the offline model are both Qwen models, so gpt-oss-20b graded the offline answers to all 77
answerable questions as well.

<!-- JUDGES:START -->
| Judge | v1 fully correct | v2 fully correct | Difference | 95% confidence interval | p-value |
|---|---|---|---|---|---|
| qwen3.8-27b | 58.4% | 57.1% | -1.3 points | -13.0 to +10.4 | 1.000 |
| gpt-oss-20b | 77.9% | 87.0% | +9.1 points | -1.3 to +19.5 | 0.143 |

The two judges agree on 75.3% of the 154 answers (77 questions, two pipelines). Cohen's kappa is 0.45.
<!-- JUDGES:END -->

The Qwen judge is the stricter one, so there is no sign that it favours its own family. How many answers count as
fully correct depends a lot on the judge. The conclusion does not: neither judge finds a clear difference in fully
correct answers between v1 and v2 offline. Both find that v2 gives more answers that are at least partly correct (98.7%
against 85.7% with the first judge, 97.4% against 88.3% with the second, p = 0.039).

### What the numbers mean

- **Hit@k / MRR@10**: whether an evidence passage ranks in the top k, and how high.
- **Evidence recall@4**: the share of required evidence present in the top 4 passages, which is what the LLM saw before
  December 2026. Now it sees 8.
- **Answer accuracy** (first question set): an LLM judge (qwen3.8-27b) compares each answer with the reference answer and grades it
  fully correct, partly correct or wrong. The headline number counts only fully correct answers. For the Groq
  modes the judge comes from a different model family than the answering model (gpt-oss). The two local columns
  are answered by a smaller Qwen model, from the judge's own family, so a second judge from another family
  (gpt-oss-20b) graded them too. See [A second judge for the offline runs](#a-second-judge-for-the-offline-runs).
- **Faithfulness**: the judge checks every claim in the answer against the passages the model was given.
- **Citation accuracy**: for answers that cite, whether a cited passage contains the evidence. This is
  computed deterministically, with no judge.
- **Refusals**: the share of out-of-scope questions the system declines (higher is better), and the share
  of answerable questions it wrongly declines (lower is better).
- **Latency**: time to the first complete spoken sentence and to the full answer, measured on an 8 GB
  Apple M2 laptop with retrieval models on CPU and other apps open. Local-model numbers include running the
  4B LLM on the same machine.

## Four answer modes compared

**How it is compared.** Four answer modes on the 92 test questions of the first set, all answered by the same model
(Groq gpt-oss-120b) and graded by the same judge from a different model family (qwen3.8-27b):

1. a one-step baseline: one model call over the top 4 hybrid search results, with no reranker, tools or
   verifier;
2. the v2 pipeline: hybrid search plus the reranker, then one model call;
3. the tool-calling agent;
4. the LangGraph graph.

Accuracy counts correct answers plus correct refusals. Citation precision is checked by code: the share of
cited passages that contain the labelled evidence. Cost is the pay-as-you-go equivalent at Groq's list price
for gpt-oss-120b ($0.33 per million input tokens and $0.71 per million output tokens, December 2026); the runs
themselves use the free tier. Accuracy differences come with paired bootstrap 95% confidence intervals over
10,000 resamples and the p-value of an exact McNemar test. Testing six pairs makes a chance result more likely,
so the p-values are also corrected for that (Holm's method), and a difference counts as clear only if the
corrected p-value is below 0.05. Nothing was tuned on the test questions.

This comparison used the first question set and the search from before December 2026. The agents now use the new search,
and they have not been measured with it. Small fixes also came after these runs. `read_section` now says when it shows only part
of a long section (this had come up on one question each for the agent and the graph) and when a section goes on in its own
subsections (9 of the graph's 84 section reads got only the introduction of such a section). The verifier now rejects a draft
when its own check is unreadable, where it used to let the draft pass.

**Results.**

<!-- ARMS:START -->
| Metric | One-step | v2 pipeline | Tool-calling agent | LangGraph graph |
|---|---|---|---|---|
| Accuracy (correct answers + correct refusals) | 73.9% | 77.2% | **83.7%** | 75.0% |
| Answerable questions wrongly declined | 6.5% | 3.9% | **0.0%** | 2.6% |
| Wrong answers on answerable questions | 2.6% | **1.3%** | 2.6% | **1.3%** |
| Partly correct answers on answerable questions | 22.1% | 20.8% | **14.3%** | 26.0% |
| Out-of-scope questions declined | **15 / 15** | 14 / 15 | 13 / 15 | **15 / 15** |
| Citation precision (code check) | **84.0%** | 78.6% | 78.3% | 74.8% |
| Median latency per question, timed side by side | **0.47 s** | 0.73 s | 1.27 s | 2.06 s |
| Mean tokens per question | **886** | 896 | 4,221 | 3,436 |
| Cost per question at list price | **$0.0003** | $0.0004 (est.) | $0.0014 | $0.0013 |

| Accuracy difference | Points | 95% confidence interval | p-value | p-value, corrected for 6 comparisons | Clear difference? |
|---|---|---|---|---|---|
| LangGraph graph vs One-step | +1.1 | -6.5 to +9.8 | 1.000 | 1.00 | No |
| LangGraph graph vs v2 pipeline | -2.2 | -10.9 to +6.5 | 0.815 | 1.00 | No |
| LangGraph graph vs Tool-calling agent | -8.7 | -18.5 to +1.1 | 0.134 | 0.67 | No |
| Tool-calling agent vs One-step | +9.8 | +1.1 to +18.5 | 0.049 | 0.29 | No |
| Tool-calling agent vs v2 pipeline | +6.5 | -3.3 to +16.3 | 0.286 | 1.00 | No |
| v2 pipeline vs One-step | +3.3 | -4.3 to +12.0 | 0.607 | 1.00 | No |
<!-- ARMS:END -->

**The multi-agent graph did not beat the simpler modes.** It scored 1.1 points above the one-step baseline, 2.2
below v2 and 8.7 below the tool-calling agent.

**The tool-calling agent scored highest, but no difference here is clear.** Its 9.8-point lead over one-step is
the closest: taken alone, its interval leaves out zero and its p-value is just under 0.05. Across six comparisons
one result like that can turn up by chance, and it does not hold after the correction.

**Where the agent gained.** Mostly on scenario questions, the ones asked in everyday words: 22 of 28 fully
correct, against 17 for the graph, 16 for v2 and 15 for one-step. It rarely searched twice (1.04 lookups per
question on average). What helped was choosing its own search words: "now the student is threatening to tank my
grade" became a search for "retaliation witness grade threat". All the required evidence reached the model on 73
of 77 answerable questions, against 68 for v2.

**Where it fell short.** It answered two out-of-scope questions that it should have declined (a reporting deadline
and a pet rule), and both answers stated things the Code doesn't say. The graph and one-step declined all 15.

**What the verifier did.** It sent 27 of 92 questions back for another try (all 15 out-of-scope questions and 12
answerable ones). Four retries changed the graded result: three went from wrong to right and one from right to
wrong. No step, tool or token limit fired. The judge found one unsupported answer among the graph's 75, but more
of its answers were only partly correct, and its citations were the least precise. It costs about four times as
much as one-step, for no clear gain in accuracy.

**Which mode to use.** The standard mode stays the default: no other mode is clearly more accurate, and it answered in
under a second here. `--agent` did best on questions in everyday words. It takes about half a second longer and uses almost
five times the tokens, so the free tier allows far fewer questions. The December 2026 update gives the standard mode the
agent's main advantage, better search words, so the agent may lead by less now. This comparison gives no reason to prefer
`--graph`.

**How speed was measured.** The accuracy runs can't be compared on speed. On the free tier many questions waited
about 14 minutes for the next request, long enough for the laptop to move the search models out of memory, and
one-step's search then took 1.4 s instead of 0.07 s. So [eval/latency_eval.py](eval/latency_eval.py) times all
four modes on the same 8 dev questions, one after another, in rotating order, with the models warm. The order was
the same on 7 of the 8 questions. That gives a fair ranking, not exact times.

The test set is small (92 questions), so the confidence intervals are wide. `python eval/compare_arms.py` and then
`python eval/update_readme.py` rebuild both tables from the saved runs.

## STAIR: table-of-contents routing

[STAIR](https://arxiv.org/abs/2609.03874) (Kumar et al., IBM, 2026) retrieves by giving an LLM the
document's table of contents with the query and generating the section that answers it. Generation is
constrained to valid ToC entries. Echo-Sight already recovers a clean 78-entry ToC, so
[echosight/toc.py](echosight/toc.py) implements the zero-shot version. Groq's gpt-oss-20b picks up to 3
section numbers, and a strict JSON schema whose enum lists every ToC number rejects anything that isn't a real
section. The paper fine-tunes Mistral-7B with LoRA, which isn't practical on an 8 GB laptop.
[eval/stair_eval.py](eval/stair_eval.py) has the evaluation, on the first question set with the search until December 2026.

**As a retriever, zero-shot routing loses to the existing pipeline.** Section-level Recall@k, the paper's
metric, on the test split:

<!-- STAIR:START -->
| Method | Recall@1 | Recall@3 |
|---|---|---|
| BM25 | 70.1% | 84.4% |
| Dense (bge-base) | 77.9% | 85.7% |
| Hybrid (RRF) | 76.6% | 89.6% |
| v2 (hybrid + reranker) | **83.1%** | **90.9%** |
| STAIR ToC router, zero-shot gpt-oss-20b | 59.7% | 71.4% |
<!-- STAIR:END -->

This matches the paper, where out-of-the-box LLMs also trail BM25 (Claude Haiku 45.6% Recall@1). STAIR's
82.6% comes from fine-tuning on synthetic queries. Fusing the routes into retrieval didn't help on dev
either. Adding them before reranking left results unchanged. Fusing them after reranking or restricting
reranking to routed sections cost 14–15 points of Hit@1. None of the three was adopted. No router output (of 92) named
a section that does not exist.

**As a scope check, it worked on the first question set.** When the router finds no relevant section *and* the top rerank score is
below 0.05, `--stair` refuses without calling the LLM. Both conditions and the threshold were chosen on
dev. On the test split the gate:

- refused 9 of 15 out-of-scope questions before generation, and **0 of 77 answerable questions**;
- raised the offline model's correct refusals from 80.0% to 86.7% (overall accuracy 60.9% → 62.0%). Groq's model already
  declines 14 of the 15 out-of-scope questions, and the gate does not catch the one it answers, so with Groq the gate only
  saves those 9 LLM calls;
- costs nothing on confident queries, because the app waits for the router (p50 0.64 s, running alongside
  retrieval) only when the rerank score is low.

**It is not tested on everyday questions.** Their rerank scores are almost always low, also when the right passage is found:
128 of the 132 answerable test questions of the second set are below 0.05. There the router decides alone, and it may refuse
questions that the app could answer. Treat `--stair` as an experiment.

These end-to-end gate numbers are computed from the cached test answers by
[eval/stair_gate.py](eval/stair_gate.py). The gate runs before generation and changes nothing else, so the
result is exact, not an estimate.

## What went wrong in v1

The first version used a regex for all-caps headings. It never indexed the first 8.5% of the document
(scope, off-campus jurisdiction, general expectations), and it missed every heading containing a comma,
slash or hyphen, plus all title-case headings. As a result, one "section" held a quarter of the document:
sanctions, interim suspension, no-contact orders and record keeping were all labelled
`VIOLATION OF UNIVERSITY POLICIES`. The v1 pipeline is reproduced exactly in
[eval/v1_baseline.py](eval/v1_baseline.py) and serves as the baseline throughout.

The missing text changes answers, not just scores. Here are both pipelines with the same local LLM, on a
test question:

> **Can I get disciplined for something I did off campus?**
>
> **v1:** "Yes, you can be disciplined for actions taken off campus *if your violation involves possession or
> consumption of drugs, alcohol, or marijuana* as outlined in the Sanction Guidelines section..." This is
> wrong: the jurisdiction section was never indexed, so the model reasoned from the drug sanctions.
>
> **v2:** "Yes, you can be disciplined for behavior that occurs off campus if it negatively affects the
> university's mission or relationship with the community [1]..." This is correct, and it cites *Applicability
> of the Code On and Off Campus*.

## Limits of these tests

- **No questions from real students.** Both question sets were written with AI help. The second one avoids the Code's wording, but
  real students may still ask differently.
- **No people in the grading.** Answers are graded by AI models. [eval/person_check.py](eval/person_check.py) makes a page on
  which a person can grade 50 answers without knowing which version wrote them. Nobody has done that yet. On both sets a second
  judge marked more of the offline answers as right, so compare versions within one judge and don't read a single percentage as
  exact. On the second set the judge works from a checklist of points, and its verdicts matched another model's on 36 of 38
  answers.
- **Small test sets.** With 77 answerable test questions in the first set, differences of 2 to 3 points between configurations
  are within noise. The second set has 132, and its intervals are still about 8 points either way.
- **Conversations are barely tested.** The practice test above is small, and the locked test asks one question at a time.
- **Prompt example.** The yes/no instruction in the standard prompt ([echosight/prompts.py](echosight/prompts.py)) uses the
  example "Will I get in trouble?", worded like one test question of the first set (a089). The agent prompt uses a neutral example
  instead. In the four-mode comparison, the one-step, v2 and multi-agent modes use the standard prompt, so that one question could
  favour them over the tool-calling agent.
- **A rerank-score gate alone doesn't work.** The cross-encoder gives very low scores to everyday questions even when the right
  passage ranks first. On dev, any threshold that refused meaningful out-of-scope traffic also refused about 1 in 16 answerable
  questions. Combined with the STAIR router (`--stair`) it refused none.

## Run it again

The tests and the evaluation need a few more packages than the app: `pip install -r requirements-dev.txt`. Then
`bash eval/run_all.sh` runs the steps for the first question set in order, and `python eval/update_readme.py` rewrites every
results table in the README and in this file from `eval/results/`.

```bash
python eval/check_dataset.py                       # validate every evidence quote against the PDF
python eval/retrieval_eval.py --split test         # retrieval ablation (no API calls)
python eval/listening_baseline.py --split test     # screen-reader listening-time baseline
python eval/e2e_eval.py generate --system v2 --provider groq      # default mode
python eval/e2e_eval.py generate --system v2 --provider ollama    # offline mode
python eval/e2e_eval.py generate --system v1 --provider ollama    # original pipeline, same local LLM
python eval/e2e_eval.py judge --run v2-groq --faithfulness
python eval/e2e_eval.py judge --run v2-ollama
python eval/e2e_eval.py judge --run v1-ollama
python eval/second_judge.py grade                  # a second judge grades both offline runs (about 154 requests)
python eval/second_judge.py report                 # how far the two judges agree
python eval/stair_eval.py --split test             # STAIR ToC routing (section + chunk level)
python eval/stair_gate.py                          # end-to-end effect of the STAIR scope gate
python eval/e2e_eval.py report
bash eval/run_graph_eval.sh                        # four-arm comparison: graph, one-step, agent (about a week)
python eval/latency_eval.py                        # times the four modes side by side (about 60 requests)
python eval/compare_arms.py                        # comparison table, confidence intervals and p-values
python -m pytest                                   # unit tests, no network needed
```

The second question set has its own steps:

```bash
python eval/passage_questions.py                   # everyday questions for each passage (already saved)
python eval/search_experiments.py rewrite --splits dev dev2 test2      # questions rewritten as rules, by the offline model
python eval/search_experiments.py run --save search_practice           # every search idea on the practice questions
python eval/answer_variants.py passages --split dev2 --search rewrite       # practice answers: four or eight passages, five prompts
python eval/answer_variants.py answer --split dev2 --runs rewrite.current rewrite.current.k8 rewrite.october rewrite.whole rewrite.example rewrite.facts
python eval/point_judge.py grade dev2.rewrite.current dev2.rewrite.current.k8 dev2.rewrite.october dev2.rewrite.whole dev2.rewrite.example dev2.rewrite.facts --split dev2
python eval/point_judge.py report dev2.rewrite.current dev2.rewrite.current.k8 dev2.rewrite.october dev2.rewrite.whole dev2.rewrite.example dev2.rewrite.facts --split dev2 --save answers_practice
python eval/answer_variants.py passages --split test2 --search default      # what the model is given, before the update
python eval/answer_variants.py passages --split test2 --search rewrite      # and now
python eval/answer_variants.py evidence --split test2 --runs default rewrite.k8 rewrite default.k8 --save final_search
python eval/answer_variants.py answer --split test2 --runs default.current rewrite.current.k8      # offline answers
python eval/point_judge.py grade test2.default.current test2.rewrite.current.k8 --split test2
python eval/point_judge.py report test2.default.current test2.rewrite.current.k8 --split test2 --save final_offline
python eval/point_judge.py grade test2.default.current test2.rewrite.current.k8 --split test2 --judge second       # the second judge
python eval/point_judge.py report test2.default.current test2.rewrite.current.k8 --split test2 --judge second --save final_offline_second_judge
export ECHO_RATE_LIMIT_WAIT=1                       # the same test in the default mode takes days on the free limit: wait, don't fail
python eval/search_experiments.py rewrite --splits test2 --provider groq
python eval/answer_variants.py passages --split test2 --search hosted
python eval/answer_variants.py evidence --split test2 --runs default hosted.k8 hosted --save final_search_hosted
python eval/answer_variants.py answer --split test2 --runs default.current hosted.current.k8 --provider groq --model openai/gpt-oss-120b
python eval/point_judge.py grade test2.default.current.gpt-oss-120b test2.hosted.current.gpt-oss-120b.k8 --split test2
python eval/point_judge.py report test2.default.current.gpt-oss-120b test2.hosted.current.gpt-oss-120b.k8 --split test2 --save final_default
python eval/close_reading.py sheets offline FOLDER # the right answers for close readers, then: report offline FOLDER (or default)
python eval/answer_variants.py cut --runs dev2.rewrite.current.k8 conversation.now     # the same answers, two sentences only
python eval/point_judge.py grade dev2.rewrite.current.k8.two conversation.now.two --split dev2
python eval/point_judge.py grade conversation.now.two --split follow_ups
python eval/person_check.py sheet grading.html     # the page on which a person can grade 50 answers, then: report GRADES.json
python eval/latency_versions.py                    # how long the listener waits, before and now (--provider groq: default mode)
python eval/conversation_eval.py ask               # practice questions inside a conversation, offline model
python eval/point_judge.py grade dev2.rewrite.current.k8 conversation.reworded conversation.now --split dev2
python eval/point_judge.py grade conversation.reworded conversation.now --split follow_ups
python eval/conversation_eval.py report
```

And the changes since the test, without the re-ranker:

```bash
python eval/answer_variants.py passages --split test2 --search plain   # only what the search finds
python eval/answer_variants.py evidence --split test2 --runs rewrite.k8 plain.k8 rewrite plain --save final_search_shipped
python eval/answer_variants.py passages --split test2 --search plain_hosted      # the same in the default mode
python eval/answer_variants.py evidence --split test2 --runs hosted.k8 plain_hosted.k8 hosted plain_hosted --save final_search_shipped_hosted
python eval/answer_variants.py passages --split dev2 --search plain
python eval/answer_variants.py answer --split dev2 --runs plain.current.k8 plain.named.k8 plain.fit.k8      # practice answers
python eval/point_judge.py grade dev2.plain.current.k8 dev2.plain.named.k8 dev2.plain.fit.k8 --split dev2
python eval/point_judge.py report dev2.rewrite.current.k8 dev2.plain.current.k8 dev2.plain.named.k8 dev2.plain.fit.k8 --split dev2 --save no_reranker_practice
```

No script writes these five: the checks of the judge ([judge_checks.md](eval/results/new_questions/judge_checks.md), graded by Claude),
the table of other search models ([other_models.md](eval/results/new_questions/other_models.md), copied from what `search_experiments.py
run` printed with `--embed` and `--gte`), the 100 answers to out-of-scope questions
([out_of_scope_check.jsonl](eval/results/new_questions/out_of_scope_check.jsonl), one run with the prompt "named"), the 66 answers given
as a whole or part by part ([part_by_part_check.jsonl](eval/results/new_questions/part_by_part_check.jsonl)), and the 55 answers with
what the model added when asked for more ([more_check.jsonl](eval/results/new_questions/more_check.jsonl)).

Answers and judgements are cached in `eval/results/e2e/`, so reruns cost no API calls. The evaluator
throttles itself to stay within Groq's free-tier limit of 8,000 tokens per minute. `eval/run_graph_eval.sh`
also sets `ECHO_RATE_LIMIT_WAIT=1`, so a run waits out the daily limits instead of failing, and the waiting
time is left out of the latency numbers. A stopped run picks up where it left off.
