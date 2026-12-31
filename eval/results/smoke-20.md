# The 20 questions, asked of the live endpoint

Both runs asked [the same 20 questions](../questions-20.jsonl) on 31/12/2026. The first run showed the coach refusing ordinary questions it had the evidence for. The code was then fixed and they were asked again once. The builder of the fix did not see the questions, but its brief described the kinds of failure in the first run and used some of the same lift names. One small part, accepting a citation id without its label, was written by the session that ran the test. So the second score is a second attempt, not a fresh test.

**A pass means the right source was cited**: every sentence has a citation and at least one is in the expected set, or a question with no evidence was refused. It does not mean every word of the answer is right. All 20 answers of the second run were then read against the log and the papers. Every weight, rep and date was right. At least three passing advice answers misstate a paper: q16 gives 45° as the angle where the work shifts to the shoulder (the paper says 30°), q17 applies a finding about strength and muscle size to endurance, and q19 calls Nordic curls a multijoint exercise. The one failure (q14) answered from a different protein paper than the expected one, with a lower figure.

The full answers quote a private training log, so only this summary is here. After these runs a blind reviewer corrected the expected sources of q17, q18 and q19. None of the results below depends on those changes.

## Second run, after the fix

passed 19 of 20 (required 14): PASS

command: `uv run python scripts/smoke.py --questions questions-20.jsonl --out <private> --workers 4 --require-pass 14`

| id | kind | expect | refused | tokens | latency ms | result | reason |
|---|---|---|---|---|---|---|---|
| q01 | history | answer | no | 5280 | 9054 | PASS | cited, gold id cited |
| q02 | history | answer | no | 6808 | 8581 | PASS | cited, gold id cited |
| q03 | history | answer | no | 4524 | 8845 | PASS | cited, gold id cited |
| q04 | history | answer | no | 3968 | 8184 | PASS | cited, gold id cited |
| q05 | history | answer | no | 7550 | 3314 | PASS | cited, gold id cited |
| q06 | history | answer | no | 4145 | 1859 | PASS | cited, gold id cited |
| q07 | history | answer | no | 7426 | 3259 | PASS | cited, gold id cited |
| q08 | history | refuse | yes | 2500 | 1009 | PASS | refused with the exact sentence and nearest |
| q09 | evidence | answer | no | 19479 | 2703 | PASS | cited, gold id cited |
| q10 | evidence | answer | no | 11485 | 3415 | PASS | cited, gold id cited |
| q11 | evidence | answer | no | 9866 | 2556 | PASS | cited, gold id cited |
| q12 | evidence | answer | no | 11132 | 2709 | PASS | cited, gold id cited |
| q13 | evidence | answer | no | 16550 | 3174 | PASS | cited, gold id cited |
| q14 | evidence | answer | no | 10159 | 3083 | FAIL | no gold id among the citations |
| q15 | coaching | answer | no | 18056 | 4439 | PASS | cited, gold id cited |
| q16 | coaching | answer | no | 10598 | 3788 | PASS | cited, gold id cited |
| q17 | coaching | answer | no | 9758 | 3695 | PASS | cited, gold id cited |
| q18 | coaching | answer | no | 19701 | 4841 | PASS | cited, gold id cited |
| q19 | coaching | answer | no | 12082 | 4166 | PASS | cited, gold id cited |
| q20 | coaching | refuse | yes | 2489 | 984 | PASS | refused with the exact sentence and nearest |

## First run, before the fix

passed 11 of 20 (required 14): FAIL

command: `uv run python scripts/smoke.py --questions questions-20.jsonl --out <private> --workers 4 --require-pass 14`

| id | kind | expect | refused | tokens | latency ms | result | reason |
|---|---|---|---|---|---|---|---|
| q01 | history | answer | yes | 1071 | 7821 | FAIL | refused where an answer was expected |
| q02 | history | answer | yes | 1070 | 7796 | FAIL | refused where an answer was expected |
| q03 | history | answer | no | 2455 | 5321 | PASS | cited, gold id cited |
| q04 | history | answer | no | 2969 | 8657 | PASS | cited, gold id cited |
| q05 | history | answer | yes | 9932 | 4407 | FAIL | refused where an answer was expected |
| q06 | history | answer | no | 2084 | 1870 | PASS | cited, gold id cited |
| q07 | history | answer | yes | 1079 | 1191 | FAIL | refused where an answer was expected |
| q08 | history | refuse | yes | 1001 | 1102 | PASS | refused with the exact sentence and nearest |
| q09 | evidence | answer | no | 10286 | 2921 | PASS | cited, gold id cited |
| q10 | evidence | answer | no | 10181 | 2911 | PASS | cited, gold id cited |
| q11 | evidence | answer | no | 7956 | 2841 | PASS | cited, gold id cited |
| q12 | evidence | answer | no | 8170 | 4368 | PASS | cited, gold id cited |
| q13 | evidence | answer | no | 6707 | 2652 | PASS | cited, gold id cited |
| q14 | evidence | answer | no | 8216 | 2454 | PASS | cited, gold id cited |
| q15 | coaching | answer | yes | 8191 | 3015 | FAIL | refused where an answer was expected |
| q16 | coaching | answer | yes | 1218 | 1911 | FAIL | refused where an answer was expected |
| q17 | coaching | answer | yes | 8337 | 2533 | FAIL | refused where an answer was expected |
| q18 | coaching | answer | yes | 16866 | 4298 | FAIL | refused where an answer was expected |
| q19 | coaching | answer | yes | 2095 | 1609 | FAIL | refused where an answer was expected |
| q20 | coaching | refuse | yes | 10607 | 2726 | PASS | refused with the exact sentence and nearest |
