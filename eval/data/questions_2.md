# The second question set, and what it will be used for

Written on 26 December 2026, before any experiment was run on these questions.

## Why a second set

The ideas we want to try came from looking at what the first test set got wrong. Testing them on those same questions
would flatter them. So the first set's results stay as published, and the new ideas are judged on new questions.

## How the questions were made

- Five AI helpers each wrote 50 questions in the voice of one kind of student: a first-year student, an international
  graduate student, a blind student who uses voice, a club president and athlete, and students who were accused, reported
  something or saw something. They got a list of everyday topics. They never saw the Code or this project, so the wording
  is theirs and not the Code's. 135 are written the way people speak, 115 the way they type.
- Each question was then labelled from the Code alone, before any system had answered it: the passages that settle it
  (word for word, checked by script), and points marked as must-have (needed for a complete, correct answer) or extra.
- 18 questions were set aside because the Code leaves them open, so no label would be fair. When more than three
  questions had exactly the same answer, three were kept at random.
- Two other helpers, who were not told what the labels were for, checked every label against the Code. They found no false
  label, but called 43 of 228 incomplete or debatable. 35 were corrected, 7 more questions were set aside (they are among the
  18), and 1 stayed as it was.
- That leaves 221 questions: 61 for practice (split `dev2`) and 160 for the final test (split `test2`). A topic is
  wholly in one split. The file is in random order, so any first part of it is a random sample.

These are not questions from real students. That is the main limit of this set.

## Rules

1. Everything is chosen on practice questions: the first set's `dev` split and `dev2`. `test2` is used once, for what was chosen.
2. An answer is right when it states every must-have point, says nothing wrong and does not decline. On a question the Code
   does not answer, the only right response is to say so. A judge model says which points are stated; it does not know which
   system wrote the answer or which points are must-have. (`eval/point_judge.py`)
3. Three comparisons on `test2`, each between the version in the app today and the chosen one:
   - search: the share of the needed evidence in the four passages the model gets;
   - offline mode (qwen3.5:4b on a laptop): the share of right answers;
   - default mode (gpt-oss-120b): the share of right answers. When both versions give the model exactly the same prompt
     and passages, one answer counts for both, so such a question cannot differ. The questions where they do differ are
     answered first, because free limits spread this test over days. It is reported once all of those are done.
4. For each: the paired difference with a 95% bootstrap interval, and an exact McNemar test for right or wrong answers,
   with Holm's correction over the two answer comparisons. Questions on one topic are related, so the interval is also
   computed by resampling whole topics.
5. Every result is reported, also when nothing improved or something got worse.

## What was chosen (added on 26 December 2026)

Everything above this line is as it was pushed before the experiments. The practice questions picked this version: the
question rewritten as a rule, saved everyday questions in the search, the re-ranker as one vote, and eight passages for the
model instead of four. It was pushed (commit `4e97ae0`) before it answered any test question.

Because the model now gets eight passages, the search comparison is reported twice: for the best four, as planned, and for
all eight. The results are in the [README](../../README.md#results) and in `eval/results/new_questions/final_*.json`.

## The default mode (added on 29 December 2026)

Groq's free limit spread this part over four days. All 320 answers were collected before any of them was graded. With eight
passages instead of four no two prompts were the same, so no answer counted for both versions.
