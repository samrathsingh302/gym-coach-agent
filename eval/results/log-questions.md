# Questions about the training log, marked strictly

Asked of the live coach on 01/01/2027. An AI model wrote the questions and worked out the right answers from the log in code. A separate session of the same model, which had built none of it, then read all 42 replies in full against its own answers from the log. These are its counts.

**Fully right** means every weight, rep count, date and count in the reply is true, the whole question is answered, every day that ties is named, and the cited sessions hold the answer.

| set | fully right | partly right | refused wrongly | a false statement |
|---|---|---|---|---|
| 12 questions the coach was improved on | 12 of 12 | 0 | 0 | 0 |
| 30 new questions, asked once | 27 of 30 | 2 | 1 | 0 |

- **The 12** are two questions about each of six lifts: when it was last done and the heaviest set that day, and the heaviest weight of 2026 with its dates. In one reply a true sentence about two days cites only one of them. The sentence before it cites both.
- **The 30** use other lifts. None was shown to the builders. Four hit a server error when Amazon limited the rate of requests and were sent again. The first reply each one got is the one marked. 14 have the same two shapes and all 14 were fully right. 14 are in ordinary words, such as the change between two days or the longest gap, and 11 were fully right. Two ask about lifts never logged, and both were refused, as they should be.
- **The three misses:** one gave both weights but not whether that was up or down. One counted three months without naming the busiest. One refused a question the log can answer.

## Before the change

The same 12, asked of the live coach on 31/12/2026 and marked by script to the same rules, scored 8 of 12. The usual fault was a heaviest weight reached on several days: the model read up to 40 sessions and left days out, or named a wrong one. Records and dates are now [worked out in code](../../src/gym_coach/logfacts.py) over every matching session.

The coach was changed four times while the 12 and an earlier set of 30 were used to find faults. So the 12 show that those faults are fixed. The 30 new questions are the fairer test of what it does with a question it has not met.

The questions and replies quote a private training log, so only this summary is here.
