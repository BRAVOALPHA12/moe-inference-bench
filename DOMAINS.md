# How often does a faster model answer correctly within 15 seconds?

This follow-up measures the same Qwen4 model with four and eight active experts on 388 distinct tasks. Two science experiments repeat the same items under two instructions or evidence conditions. This gives 548 prompts and 1,096 measured requests. Each condition gets one greedy response per question and expert count. The current MBPP stopping experiment is separate. Here both configurations use normal generation without an added stop string.

## Workloads selected before inference

| Dataset | Distinct items | Requests | Question |
| --- | ---: | ---: | --- |
| [HumanEval](https://github.com/openai/human-eval) | 164 | 328 | Does the MBPP pattern also appear when Python unit tests are withheld from the prompt? |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | 96 | 384 | Does a short explanation improve the final science answer enough to justify the latency? |
| [SciQ](https://huggingface.co/datasets/allenai/sciq) | 64 | 256 | Does a supplied supporting passage change the gap between four and eight experts? |
| [FinQA](https://github.com/czyssrs/FinQA) | 64 | 128 | Can the model calculate a numeric answer from a financial report table within the deadline? |

[Source revisions and SHA-256 values](domain_sources.json) pin all four inputs. The data builder uses Python 3.12, seed 20261216 with fixed offsets, and a final shuffle. A digest check freezes both the prompts and the order. A changed sample requires a separate study and output directory.

- HumanEval uses all problems. We request a full function and retain the original stub and imports before the extracted candidate. The longest completed Python fence is preferred. The reference implementation and candidate run separately against the original tests inside the [WASI grader](grade_mbpp.py). A reference failure excludes that pair from accuracy and cost per success. Candidate errors, traps and timeouts count as misses. This tests small functions, with possible training overlap on a widely known dataset.
- ARC uses four-option A–D questions from the Challenge test split. Each item has identical options in direct and explanation conditions. Only the final choice is graded. The explanation itself is ungraded.
- SciQ uses the test split with four distinct choices and nonempty support up to 1,800 characters. The seeded draw excludes row 942 before inference. The two prompts share one shuffle of the options. The provided passage is oracle context. There is no retrieval system in this test.
- Both science scorers accept a final isolated letter or an answer label with the choice. Unparseable responses count as misses and are tallied separately.
- FinQA uses short development tables with table-only annotated evidence and a plain numeric label that agrees with the executed gold answer within tolerance. The filter excludes several percentage and ratio terms and uses at most one item per source page. The last line must give an answer label and a plain number. Compare to two decimals with half-up rounding. This tests a selected subset with a custom final-answer metric. It does not evaluate the generated program or verify each arithmetic step.

## Reproduce

First run a four-versus-eight expert comparison using the [baseline instructions](README.md#reproduce-the-qwen4-routing-study). Keep the same working directory as the baseline. The runner inherits server, model, GPU and offload settings from its manifest. Put the [CPython WASI archive](https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip) in `data/`. Use separate environments for preparing data and running inference. Source data, model files and outputs stay local and are excluded from Git.

```sh
uv run --no-project --python 3.12 --with-requirements requirements-data.txt python prepare_domains.py data/domains --download
uv run --no-project --python 3.12 --with-requirements requirements-extras.txt python domains.py results/qwen4 data/domains data/python-3.15.2-wasi_sdk-33.zip results/domains --check
uv run --no-project --python 3.12 --with-requirements requirements-extras.txt python domains.py results/qwen4 data/domains data/python-3.15.2-wasi_sdk-33.zip results/domains
```

To wait for a [code stopping trial](PROTOCOL.md) and its analysis, append `--after results/fence-trial` to the last command. The queue requires a complete generation count, a complete analysis status and `analysis/contrasts.json`. If the predecessor fails, the queue stays waiting. A live process lock prevents two workers from sharing the destination.

Read `queue.json` for the stage and `status.json` for inference progress. Create an empty `STOP` file in the destination to pause while waiting or before the next generation. Once paused, remove the marker and repeat the same command to resume saved requests. The detached process needs an awake machine. A restart requires relaunching it. Grading and analysis can be repeated from checkpoints.

## Read the outcome

Use `RESULTS.md` and `domain-report.json`. The generic inference summary leaves these custom tasks unscored until the domain grader runs.

1. **Time per success** divides total request seconds across all jointly gradable attempts by the number of passes for that setting. It includes failed attempts. A four-to-eight ratio above 1 favors eight experts. Undefined ratios are omitted from bootstrap quantiles. Always show pass counts.
2. **Correct by the deadline** counts correct responses whose full request time is at most 15 seconds, divided by all jointly gradable attempts in that condition. Five and 30 seconds show sensitivity. These are retrospective deadlines, with no early cancellation. Timings exclude loading, warm-up and grading.
3. **Prompt effects** compare the two science conditions within each setting. Subtract the four-minus-eight accuracy gap in the control condition from the gap with explanations or support. Resample all four outputs of each science item together. The interaction measures whether the prompt condition changes the advantage of either setting.
4. **Uncertainty** uses 20,000 paired resamples with seed 80973. The routing analysis also reports intervals from resampling whole blocks. These exploratory intervals reflect the observed items, with no adjustment for multiple comparisons. They cannot estimate variation across repeated GPU runs, other devices or models. Inspect caps, format errors and reference failures alongside the timing results. Keep workloads separate.

These are adapted local experiments. Report the model, quantization, hardware, prompts and denominators with any conclusions. The code license covers original code only. Check the linked dataset terms before reuse, including SciQ's noncommercial restriction.

## Repeat the science conditions

Use a complete run as the first argument. Give the repeat a fresh destination. The command reads the original outputs, verifies every science output against its saved grade and digest, and checks that the prompts match the frozen source file. Append `--check` for the offline verification alone.

```sh
uv run --no-project --python 3.12 --with-requirements requirements-extras.txt python science_repeat.py results/domains data/domains results/science-repeat
```

Each run has 160 distinct questions, 320 prompts and 640 generations. The repeat preserves the prompt text, option order, relative question order, server, routing and decoding settings. Removing other workloads changes the block boundaries and can affect latency. Repeated greedy generations test reproducibility. Keep the runs separate when estimating uncertainty.

The first run motivated the additional scorers. The repeat freezes scorer file digests and the input digest in `protocol.json` before starting inference. The same three rules apply to both configurations and both runs.

1. **Final line** is the original primary metric. It accepts an isolated choice on the final line with optional answer label and punctuation. A valid choice followed by prose may fail this rule.
2. **Earlier fallback** replays the exploratory check only when the final line is unparseable. It accepts a unique letter across line-leading answer labels and lettered option markers. A truncated answer can still receive credit.
3. **Guarded** is a sensitivity check. It requires a final-line or leading choice, a normal stop, and no competing detected labels. It can reject a correct explanation that enumerates multiple options. Treat its flags as review candidates. Do not interpret them as confirmed reasoning errors.

Each unresolved answer counts as a miss for that rule. Use `original.json` and `repeat.json` to inspect disagreements by ID, including the prediction before grading and the output digest. Review the matching local output files before interpreting ambiguous cases. `RESULTS.md` displays the two sets of counts side by side. `comparison.json` includes prediction changes, exact text agreement and paired intervals. These checks do not provide an independent test of science knowledge on unseen data.
