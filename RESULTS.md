# Do faster tokens produce more passing programs?

On a 6 GiB RTX 3060 Laptop GPU, routing each token to four experts increased median decode throughput by 39%. The four-expert configuration also produced nearly four times as many output tokens on the coding benchmark. It took **13.85 seconds per passing program** compared with **7.49 seconds** at eight experts.

These are measurements from one local run on December 15–16, 2026 (India time). The model was Qwen4-35B-A3B UD-IQ2_XS using CUDA, CPU experts and memory-mapped storage. The [run instructions](README.md#reproduce-the-qwen4-routing-study) identify the exact model revision, runtime and source prompts. A second experiment is described in the [follow-up protocol](PROTOCOL.md).

## Compare the same tasks

Each row lists four experts first and eight second. Total request seconds include unsuccessful attempts. Dividing by the number of passes gives a workload-level cost. A ratio above one means higher cost with four experts.

| Benchmark | Scored pairs | Passes, 4 / 8 | Seconds per pass, 4 / 8 | Cost ratio | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| MBPP coding | 256 | 196 / 213 | 13.85 / 7.49 | 1.85 | 1.60–2.14 |
| GSM8K math | 32 | 29 / 31 | 10.63 / 14.05 | 0.76 | 0.61–0.96 |
| MMLU multiple choice | 32 | 29 / 30 | 15.23 / 22.05 | 0.69 | 0.56–0.85 |

On MBPP, 180 tasks passed under both settings, 16 passed only with four experts and 33 passed only with eight. The other 27 failed under both. Four experts reduced the observed pass rate by 6.64 percentage points (paired 95% interval −12.11 to −1.17 points, two-sided exact McNemar p = 0.0213). This is an exploratory comparison. The smaller math and multiple-choice samples both favored four experts on time and eight on number solved. A service with an accuracy floor should check that constraint separately.

## Where the extra time went

All 257 MBPP prompt pairs contribute to the following timing table. They had identical input token counts within each pair. The reference program on MBPP 123 exhausted the WebAssembly instruction budget, so its two responses contribute only to the timing and structural analysis. One four-expert candidate on another task also exhausted its budget and counts as a failure.

| Measurement across 257 prompts | 4 experts | 8 experts |
| --- | ---: | ---: |
| Median decode tokens/s | 35.28 | 25.31 |
| Median request seconds | 8.13 | 4.31 |
| Prompt processing, summed seconds | 510.7 | 781.2 |
| Decoding, summed seconds | 2,238.2 | 828.5 |
| Total wall time, seconds | 2,749.9 | 1,610.8 |
| Total output tokens | 77,979 | 20,015 |
| Responses reaching the 1,024-token limit | 18 | 3 |
| Responses with multiple complete Python or untagged code blocks | 88 | 2 |
| Responses with over 20 trimmed characters after the first complete block | 157 | 11 |

Four experts saved about 271 seconds processing prompts and spent about 1,410 additional seconds decoding. Small differences between the two stages and total time include request overhead. The median paired change in wall time was +3.24 seconds (95% interval +2.12 to +4.15). The paired median and the difference of the two medians answer different questions.

**What changed on coding prompts?** A large part of the additional output followed an already closed code block. The four-expert responses had 138,974 trimmed trailing characters versus 9,213. That difference accounts for 75.3% of the 172,248-character gap in total output. Characters and tokens have different denominators. This comparison gives no direct estimate of the seconds an early stop would save. A longer answer may also include a useful correction.

In contrast, four experts produced 8,397 versus 7,759 tokens on GSM8K and 12,809 versus 13,224 on MMLU. The much smaller output-length differences allowed the throughput advantage to translate into lower aggregate time. The workload, prompts and scoring rules vary together. These data cannot identify why internal routing changed the model's writing behavior.

## Checks that could have overturned the result

| MBPP subset or alternative | Paired tasks | Four/eight seconds per pass |
| --- | ---: | ---: |
| All jointly graded | 256 | 1.85× |
| Both settings solved the task | 180 | 1.65× |
| Neither setting reached the output limit | 237 | 1.82× |
| Exclude the 26 slowest pairs by maximum time | 230 | 1.71× |
| Four experts run first | 127 | 1.74× |
| Eight experts run first | 129 | 1.96× |
| Exclude the interrupted and resumed block | 246 | 1.89× |
| Grade the first Python block using the original full generation times | 256 | 1.91× |

The original grader selects the longest matching fenced code block. Switching to the first changed 15 four-expert submissions. Seven passes became failures and one failure became a pass. The eight-expert score was unchanged. The alternative totals are **190 versus 213**. The original outputs still ran to completion. A live stop rule requires a separate timing experiment.

For the 97 graded pairs where neither response had over 20 trailing characters, the cost ratio was 1.14. For the 156 pairs where the four-expert response had over 20, it was 2.25. These are outcome-selected groups. They differ in task difficulty and do not estimate the causal effect of stopping.

## Early stopping

These are fresh paired trials using the same first-block grading policy in both arms. Total request time includes failures. The table reads from the full reply to the early stop. Ratios below one favor stopping. Intervals resample paired problems.

| Dataset | Active experts | Graded pairs | Seconds per pass | Passes | Stop/full ratio (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MBPP | 4 | 256 | 13.52 → 6.44 | 190 → 189 | 0.476 (0.431–0.524) |
| MBPP | 8 | 256 | 6.77 → 6.02 | 213 → 213 | 0.890 (0.809–0.970) |
| HumanEval | 4 | 164 | 14.05 → 8.06 | 133 → 132 | 0.574 (0.519–0.636) |
| HumanEval | 8 | 164 | 10.81 → 10.91 | 153 → 153 | 1.010 (0.975–1.047) |

On MBPP 422 the model wrote the program before the explanation. Both replies passed, taking 8.16 and 2.71 seconds. On MBPP 125 and HumanEval 20 the explanation came first. A newline followed by three backticks marked the **start** of the program, so the early stop left only the preamble. These were the only losses with four experts. No new passes offset the losses. With eight experts, no problem changed pass status.

On HumanEval, four experts generated 56,485 tokens in full and 27,789 with stopping. Eight experts generated 30,982 and 30,818 respectively. The latter left little text to remove. A sample with one lost pass cannot establish that a shortcut is safe on future tasks.

All 257 MBPP prompts and 164 HumanEval prompts matched their expected prefixes at each expert count. One MBPP prompt lacked a valid paired grade. The [CPU replay](replay_stop.py) recomputes timings, intervals and outcomes from [per-problem numbers](evidence/early-stop.json). It counts stored prefix checks. Verifying the strings and regrading the programs requires the [full protocol](PROTOCOL.md). MBPP motivated this intervention. HumanEval had previously been run without stopping. Neither trial measures repeat-run variability.

## Statistical scope

The [analysis](audit.py) resamples whole question pairs 20,000 times with seed 80973, recomputing each ratio from totals inside the draw. Intervals use the 2.5th and 97.5th percentiles. A second analysis resamples the 28 paired MBPP blocks together to retain shared runtime conditions. Its cost ratio interval was 1.61–2.15. The original run paused after 145 generations because a status file was locked. It resumed from intact checkpoints. No prompt was counted twice.

These are descriptive uncertainty checks for a specific task mix. Each configuration ran once per task, and the MBPP set covers the supplied test split. Resampling does not measure repeat-run variance, produce a new test set or establish generalization to other devices. The sensitivity analyses were selected after viewing the results. P-values are unadjusted. Code scores use visible tests under WASI. The number and letter extractors are heuristic.

## Reproduce on a CPU

From the repository root, run the following command. The [measurements](evidence/rtx3060.json) contain per-question timings, counts and grade flags. They omit prompts, generated code, credentials and local paths. The [expected audit](evidence/rtx3060-audit.json) makes the aggregates inspectable.

```sh
uv run --no-project --with-requirements requirements-extras.txt python audit.py evidence/rtx3060.json results/replay
```

The output is `results/replay/audit.json`. Use the full inference and grading workflow in the README to check raw generation and grading independently.
