# Decision replay

## Financial tables · 64 cases

Released means the rule would skip review. A mismatch is a released value that differs from the dataset label. The interval estimates the mismatch fraction among released cases (95% Wilson).

Sequential replay adds 0 seconds per pair for configuration changes. Total time includes all requests, even late ones. Human work is excluded.

| Deadline | Rule | Released | Matched | Mismatched | Review | Mismatch interval | Request min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | Four | 63 | 50 | 13 | 1 | 12.5% to 32.2% | 7.12 |
| None | Eight | 64 | 58 | 6 | 0 | 4.4% to 19.0% | 8.92 |
| None | Eight, same review count | 51 | 48 | 3 | 13 | 2.0% to 15.9% | 8.92 |
| None | Agreement | 51 | 50 | 1 | 13 | 0.3% to 10.3% | 16.04 |
| 5 s | Four | 17 | 17 | 0 | 47 | 0.0% to 18.4% | 7.12 |
| 5 s | Eight | 5 | 5 | 0 | 59 | 0.0% to 43.4% | 8.92 |
| 5 s | Eight, same review count | 0 | 0 | 0 | 64 | n/a | 8.92 |
| 5 s | Agreement | 0 | 0 | 0 | 64 | n/a | 16.04 |
| 15 s | Four | 63 | 50 | 13 | 1 | 12.5% to 32.2% | 7.12 |
| 15 s | Eight | 62 | 57 | 5 | 2 | 3.5% to 17.5% | 8.92 |
| 15 s | Eight, same review count | 32 | 30 | 2 | 32 | 1.7% to 20.1% | 8.92 |
| 15 s | Agreement | 32 | 32 | 0 | 32 | 0.0% to 10.7% | 16.04 |
| 30 s | Four | 63 | 50 | 13 | 1 | 12.5% to 32.2% | 7.12 |
| 30 s | Eight | 63 | 57 | 6 | 1 | 4.4% to 19.3% | 8.92 |
| 30 s | Eight, same review count | 51 | 48 | 3 | 13 | 2.0% to 15.9% | 8.92 |
| 30 s | Agreement | 51 | 50 | 1 | 13 | 0.3% to 10.3% | 16.04 |

For the matched review count, release the fastest valid eight-expert replies in the batch up to the number released by agreement. The batch ranking is retrospective. Agreement requires two parseable matching values. These are two settings of the same model. Intervals do not capture label errors or selection bias.

## Label sensitivity · no deadline

Edited labels for 2 cases after inspecting the outputs. All routing decisions stay fixed. The original results above remain primary.

| Rule | Review | Mismatches before | Mismatches after |
| --- | ---: | ---: | ---: |
| Eight, same review count | 13 | 3 | 1 |
| Agreement | 13 | 1 | 1 |

## Python assistant · 164 functions

The time limit applies to receiving the full generation. Tests grade the outputs offline. Each row splits the same attempts into three mutually exclusive outcomes.

| Deadline | Experts | Passed on time | Failed on time | Late |
| --- | ---: | ---: | ---: | ---: |
| 5 s | 4 | 35 | 2 | 127 |
| 5 s | 8 | 6 | 0 | 158 |
| 15 s | 4 | 106 | 12 | 46 |
| 15 s | 8 | 127 | 9 | 28 |
| 30 s | 4 | 134 | 21 | 9 |
| 30 s | 8 | 152 | 11 | 1 |
