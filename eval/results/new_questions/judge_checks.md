# Three checks of the checklist judge

All were done by Claude, a model from another family than the judge (qwen3.8-27b). No person has graded answers yet.

1. **38 practice answers**, all to answerable questions, graded with the same checklist without seeing the judge's verdicts
   or which run wrote them. Same verdict, right or not, on 36 of 38 (Cohen's kappa 0.89), and on 97 of 102 single points.
2. **The 43 test questions whose result changed offline** between the version until December 2026 and the one now, both answers
   graded in random order without the version names. The check calls 30 of the new answers right and 10 of the old ones, and
   5 questions borderline. The judge calls 34 and 9 right.
3. **The 47 test questions whose result changed in the default mode**, checked in the same way. The check calls 32 of the new
   answers right and 8 of the old ones, the judge 35 and 12. Same verdict on 85 of the 94 answers.

Every grade is in `judge_checks.json`.
