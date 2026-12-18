# MoE Inference Bench

**39% faster token generation. 85% more time per passing solution.** What happened between the first token and the last?

[![More experts, better code? Watch four versus eight active experts on the same coding tasks.](docs/moe-inference-bench.jpg)](docs/moe-inference-bench.mp4)

**[▶ Watch the benchmark walkthrough](docs/moe-inference-bench.mp4)** · 2:07 · Narrated with captions · [Download MP4 (18.1 MB)](https://github.com/BRAVOALPHA12/moe-inference-bench/raw/refs/heads/main/docs/moe-inference-bench.mp4) · [Subtitles](docs/moe-inference-bench.srt)

Follow one coding problem from the prompt to the test results, then see why the same shortcut saved 5.44 seconds on one task and cut off the entire program on another.

Use this toolkit to compare **local LLMs on your own tasks** with llama.cpp. Change how many experts a mixture-of-experts model uses per token, compare GGUF models, or test how often you get a correct answer before a deadline.

[Run your own models](#run-your-own-models) · [Replay without a GPU](#a-result-you-can-check-without-a-gpu) · [Technical graphs](#technical-graphs) · [Full results](RESULTS.md) · [Apache 2.0](LICENSE)

## A result you can check without a GPU

![Four experts versus eight on 256 MBPP tasks. Median throughput rose from 25.32 to 35.28 tokens per second, but output grew 3.87 times and time per passing solution rose from 7.49 to 13.85 seconds.](docs/speed.gif)

We ran Qwen4-35B-A3B (UD-IQ2_XS) on a 6 GiB RTX 3060 Laptop GPU with CPU expert offload. On the same 256 graded MBPP programming problems, four active experts produced **76,955 tokens** against **19,908** with eight. Median decoding speed rose from 25.32 to 35.28 tokens per second, but there were nearly four times as many tokens to generate.

Replay the [saved measurements](evidence/rtx3060.json) without model weights, a server, or an external dataset.

```sh
uv run --no-project --with-requirements requirements-extras.txt python audit.py evidence/rtx3060.json results/replay
```

### Count the time spent on failures

![Running MBPP totals. Four experts spent 2,714.1 seconds on 196 passes. Eight spent 1,596.3 seconds on 213 passes.](docs/cost.gif)

**Seconds per pass** divides the time spent on all graded attempts by the number of passing programs. This measures the cost of useful output across a workload. A single user’s wait is better described by the [request latency distribution](#technical-graphs).

### Check which problems changed

![256 cells showing paired outcomes. Both configurations passed 180 problems, only four passed 16, only eight passed 33, and neither passed 27.](docs/paired.gif)

Eight experts passed 17 more problems overall. That net difference hides **49 problems where the outcome changed**. Switching to eight gained 33 passes and lost 16. If a particular task matters to your product, check its result individually.

## Does stopping early help?

A code block usually ends with a marker on a new line. What happens if the server stops as soon as it sees that marker?

![MBPP 422 and 125 with four experts. Cutting the explanation saved 5.44 seconds on the calculator. Cutting before the program turned a pass into a failure.](docs/stop.gif)

On **MBPP 422**, the model wrote a working calculator first. On **MBPP 125**, it explained its plan first. The same marker opened the program in the second reply, so the shortcut returned only the explanation.

We generated fresh full and stopped replies, then tested the **first Python block in both**. The original run above graded the longest block. Compare the columns within each experiment.

| Task set | Active experts | Seconds per pass, full → stopped | Passes, full → stopped |
| --- | ---: | ---: | ---: |
| MBPP · 256 graded | 4 | 13.52 → **6.44** | 190 → 189 |
| MBPP · 256 graded | 8 | 6.77 → **6.02** | 213 → 213 |
| HumanEval · 164 graded | 4 | 14.05 → **8.06** | 133 → 132 |
| HumanEval · 164 graded | 8 | 10.81 → **10.91** | 153 → 153 |

### Why did the savings disappear with eight experts?

![Early stopping removed 50.8% of HumanEval output tokens with four experts and 0.5% with eight. On MBPP it removed 62.4% and 19.9% respectively.](docs/trim.gif)

On HumanEval, early stopping removed **28,696 tokens** with four experts and just **164 tokens** with eight. The eight-expert setting left little text to cut, and its timing difference was within the [paired uncertainty interval](#technical-graphs).

Recompute all four comparisons from the [compact measurements](evidence/early-stop.json).

```sh
uv run --no-project --with-requirements requirements-extras.txt python replay_stop.py
```

See the [paired results and failure cases](RESULTS.md#early-stopping) and [trial protocol](PROTOCOL.md).

## Correct answers within a deadline

![HumanEval deadline replay. At five seconds, four experts pass 35 tasks and eight pass six. At fifteen seconds, eight lead with 127 passes versus 106.](docs/deadlines.gif)

**How long will your user wait?** At five seconds, four experts delivered 35 passing answers against six. At fifteen seconds, eight experts led 127 to 106. Each mark is one of 164 HumanEval tasks. The timer stops when the full response arrives. Tests ran offline. These are [original full replies](evidence/business.json) without early stopping.

Try the [business decision replay](BUSINESS.md) for these deadlines and two review policies on 64 financial tables.

```sh
uv run --no-project python decisions.py evidence/business.json --sensitivity evidence/finqa-sensitivity.json --deadlines 5 15 30
```

The [cross-domain protocol](DOMAINS.md) also covers science questions, supplied evidence and prompts that request explanations.

## Technical graphs

### How long do users wait?

![Empirical cumulative distribution of full request times. At the 90th percentile four experts took 26.78 seconds and eight took 11.66 seconds.](docs/latency.png)

**Follow the dots down to the time axis.** With eight experts, 90% of replies finished within **11.66 seconds**. With four, it took **26.78 seconds** to reach the same mark. Both successful and failed attempts count.

### How closely does output length track latency?

![Paired scatter plot of changes in tokens and seconds for 256 tasks. Four experts generated more tokens but finished sooner on 32 problems.](docs/length-time.png)

**Each dot is one problem.** The 195 dots right of center are tasks where four experts generated more tokens than eight. Of those, **163 finished later** (orange, above zero) and **32 finished sooner** (cyan, below zero).

Both plots use 256 graded MBPP pairs. The [timing audit](RESULTS.md#where-the-extra-time-went) includes one extra prompt whose reference program exhausted its grading budget.

### How much uncertainty is there?

![Time per pass ratios and paired bootstrap intervals. Four experts cost more on MBPP but less on small GSM8K and MMLU samples. Only the eight-expert HumanEval stop interval crosses one.](docs/intervals.png)

**The 1× line means a tie.** Dots to its left favor four experts in the top group and early stopping in the bottom group. The horizontal bars show 95% intervals from resampling the same problem pairs 20,000 times.

Early stopping saved time per pass in **three of four comparisons**. The bar for HumanEval with eight experts crosses 1×, so the data show no clear time savings there.

The GSM8K and MMLU samples have only 32 problems each. See [the saved audit](evidence/rtx3060-audit.json), [statistical scope](RESULTS.md#statistical-scope) and [how to rebuild the graphics](CONTRIBUTING.md#readme-graphics).

## Run your own models

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and a local [llama-server binary](https://github.com/ggml-org/llama.cpp/releases/tag/b12973). These examples use the command syntax tested with build b12973. Substitute your own file paths.

```sh
uv run --no-project --with-requirements requirements.txt python bench.py --server /path/to/llama-server --model first.gguf second.gguf --tasks examples/smoke.ndjson --out results/demo
uv run --no-project --with-requirements requirements.txt python report.py results/demo --save
```

Pass just one model to collect a baseline. Replace the four synthetic smoke questions with a UTF-8 JSON Lines file from your own workload. Give each record a unique ID. Group like questions under the same task.

```json
{"id":"invoice-01","task":"totals","prompt":"What is 15 plus 28? Reply with the integer only.","gold":"43","metric":"exact"}
```

- `exact` compares trimmed text. `number` checks the last explicit “answer is” number, falling back to the final number in the reply. `choice` looks for an answer marked A through D after “Answer:”. These parsers are heuristics. Review a sample of failures.
- `unscored` records timing and length only. Omit the gold label to use this default. Keep open-ended tasks separate from scored ones.
- The runner uses a loopback-only server with a per-process token. Keep the output directory private. It contains prompts, labels, completions, paths and server logs. The report includes task labels, so check them before sharing.
- To pause, create an empty file named `STOP` in the run directory. The current request finishes before shutdown. Remove that file and repeat the identical command to resume. Use a new directory for changed settings, weights or prompts. Run one writer per directory.
- Check `status.json` for progress and `paired.json` for live matched totals. Run `report.py` at any time to include available offline grades. `--save` writes an aggregate `report.json`. An inference status of complete can precede grading.

## How to read the results

The primary metric is **total request seconds divided by successful answers**, including the time spent on failed attempts. At concurrency one, 3,600 divided by that metric estimates successes per hour under the measured conditions. This is an aggregate cost, not the latency of an individual successful response. A zero pass count leaves the ratio undefined.

Each task uses only prompts completed by every configuration. The console reports median request time, median server decode tokens/s, capped completions and costs per success. Success costs use the subset graded in every configuration. The JSON adds paired differences in seconds, the number of times the first configuration won, first-to-other ratios and a separate comparison on prompts both solved. A negative time difference favors the first configuration. Check sample counts and caps before drawing conclusions.

Wall time runs from submitting each HTTP request until the full response arrives. It includes prefill, generation and local transport. It excludes model loading, two warm-ups per server launch, grading and idle time. Requests are sequential, greedy and seeded, with thinking and prompt caching disabled. The first three prompts form a short block. Later blocks default to 12 and alternate configuration order. Each prompt runs once per configuration. Repeat in fresh directories for run-to-run variability. Different tokenizers can produce very different token counts.

## Reproduce the Qwen4 routing study

The local study uses [Unsloth Qwen4-35B-A3B UD-IQ2_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XS). Put both shards together. This quantization differs from the upstream phone weights. The 6 GiB RTX 3060 Laptop configuration uses CUDA for part of the model, CPU experts and memory-mapped storage. It does not fit entirely in VRAM.

Use the pinned checkout described below as `upstream`. The source adapter reads prompts and labels only for generation. It selects all 257 MBPP problems and seeded samples of 32 GSM8K and 32 MMLU questions. It never sends upstream answers to the model.

```sh
uv run --no-project --with-requirements requirements.txt python bench.py --server /path/to/llama-server --model /models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --expert-key qwen4exp.expert_used_count --experts 4 8 --cpu-moe 36 --gpu-layers all --require-gpu 3060 --source upstream --out results/qwen4
```

The study uses a 3,072-token context, a 1,024-token output limit, six CPU threads and seed 1234. The server startup log must confirm the requested active expert count. For other models, check the architecture-specific metadata key and supported expert counts. The CPU placement and GPU name above are specific to this laptop. Omit them for automatic placement.

For optional NVIDIA device sampling, start this in another terminal after the run begins. The sampled maximum covers the whole device, including other programs, from the sampler start time onward.

```sh
uv run --no-project --with-requirements requirements-extras.txt python monitor.py results/qwen4
```

### Optional isolated MBPP grading

Download [Google's sanitized MBPP file](https://raw.githubusercontent.com/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json) and the [CPython WASI archive](https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip) into `data/`. The grader checks both SHA-256 digests and matches assertions to prompts. The following command waits for inference to stop, grades available outputs and writes the report.

```sh
uv run --no-project --with-requirements requirements-extras.txt python grade_mbpp.py results/qwen4 data/python-3.15.2-wasi_sdk-33.zip data/sanitized-mbpp.json --wait
```

Each program runs in a fresh Wasmtime instance with a read-only Python standard library, no inherited host files or network access, 192 MiB memory, a fuel limit and a 15-second deadline. Never run completions directly on the host. The grader runs the supplied reference solution first and excludes tasks whose reference fails. Candidate traps and resource limits count as failures and are listed separately. These are visible-test results under WASI, which may differ from native Python. They do not establish general program correctness.

Run `uv run --no-project --python 3.12 --with-requirements requirements-extras.txt python -m unittest discover -v` for all offline tests. [Contributing and regenerating the animation](CONTRIBUTING.md).

## Check uncertainty and test the stopping rule

For two local models with graded tasks, pass a finished run and a fresh output directory. The first arm is the numerator of each reported ratio. The paired statistics use complete, jointly graded IDs. Use the same prompt IDs and scoring rules in both arms. The block-6 exclusion is specific to the interrupted original study.

```sh
uv run --no-project --with-requirements requirements-extras.txt python audit.py results/demo results/demo-audit --arms model1 model2
```

For the Qwen4 experiment, finish MBPP grading first. The following commands rescore the first block, analyze the original run, run a controlled stop experiment and grade it. Use the same working directory and original model files. Both scoring commands require the pinned files above. See [the protocol](PROTOCOL.md) for the comparison design.

```sh
uv run --no-project --with-requirements requirements-extras.txt python first_block.py results/qwen4 data/python-3.15.2-wasi_sdk-33.zip data/sanitized-mbpp.json results/validation
uv run --no-project --with-requirements requirements-extras.txt python audit.py results/qwen4 results/validation
uv run --no-project --with-requirements requirements.txt python trial.py results/qwen4 results/fence
uv run --no-project --with-requirements requirements-extras.txt python finish_trial.py results/fence data/python-3.15.2-wasi_sdk-33.zip data/sanitized-mbpp.json --wait
```

The last command can run in a second terminal once trial status exists. It produces `results/fence/analysis/RESULTS.md` and `contrasts.json`. The trial also supports a `STOP` file and checkpoint resume. After an interruption, restart the trial and the waiting command. Run the full test suite with `uv run --no-project --with-requirements requirements-extras.txt python -m unittest -v`.

## License

The original benchmark code is licensed under [Apache 2.0](LICENSE). Model weights, upstream repositories, benchmark datasets and runtimes retain their respective licenses and are obtained separately.

## Earlier analysis of published Qwen4 logs

On MBPP, the four-expert configuration generated **5.99 times as many tokens** as the eight-expert configuration and solved 25 fewer problems. Even on the 163 problems both solved, the median completion was 224 tokens with four experts and 35 with eight.

This independent analysis pairs 7,684 published outputs across 1,921 questions and four configurations. The table uses the phone weights. Each pair lists four routed experts first and eight second.

| Benchmark | Questions | Passed (4 / 8) | Output tokens (4 / 8) | Token ratio |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 500 | 403 / 465 | 149,926 / 79,163 | 1.89× |
| MMLU | 1,000 | 779 / 857 | 322,219 / 256,079 | 1.26× |
| HumanEval | 164 | 126 / 145 | 59,542 / 35,681 | 1.67× |
| MBPP | 257 | 180 / 205 | 120,812 / 20,172 | 5.99× |

### Replay the published logs

Use Python 3.12 and Git from this repository's root. The replay uses only the standard library. The Git commands below fetch the [pinned source](https://github.com/off-grid-ai/qwen4-phone/tree/1dab7b50e9cab87e40d03f0a99d724f884309c66) into an ignored directory on the first run.

```sh
python -m unittest -v test_analyze
git init upstream
git -C upstream fetch --depth 1 https://github.com/off-grid-ai/qwen4-phone.git 1dab7b50e9cab87e40d03f0a99d724f884309c66
git -C upstream checkout --detach FETCH_HEAD
python analyze.py upstream --out results/report.json
```

If you already have the pinned checkout, pass its root directory directly to `analyze.py`. The report is generated locally.

### What the replay measures

- Within each dataset, all four logs must agree on IDs, prompts and gold labels. The script reads upstream pass flags and never executes generated code.
- For both phone and Q8 weights, the report compares all questions, questions both configurations passed, and questions where neither completion hit the length limit. Those subsets can overlap.
- `token_ratio` divides total four-expert output tokens by total eight-expert output tokens. `tokens_per_pass` includes tokens spent on failed attempts in the numerator. Undefined ratios are JSON `null`.
- On the 185 MBPP questions where neither phone-weight run hit the length limit, the ratio was 4.59×. This subset can favor easier problems.

### Limitations of the published logs

The [upstream methodology](https://github.com/off-grid-ai/qwen4-phone/blob/1dab7b50e9cab87e40d03f0a99d724f884309c66/docs/BENCHMARKS.md) describes CUDA evaluation with phone weights and a separate phone speed test using different prompts. These logs measure output length and recorded correctness. They cannot establish phone latency, energy use or a 5.99× slowdown. A timing study would need the same prompts, decoding limits and device for both configurations.
