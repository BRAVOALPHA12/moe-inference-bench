# MoE Inference Bench

Benchmark **local LLM inference** by how often a model returns a correct answer before a deadline. Compare routing settings on one mixture-of-experts model or run several GGUF models against identical prompts with llama.cpp.

![HumanEval deadline replay. At five seconds, four experts pass 35 tasks and eight pass six. At fifteen seconds, eight lead with 127 passes versus 106.](docs/deadlines.gif)

Each lit mark is one of 164 Python tasks with a complete response that passed the withheld tests within the displayed time budget. The animation replays [measured request times](evidence/business.json). The tests ran offline. This is the original HumanEval run with normal generation.

**Start here** · [Replay without a GPU](#a-result-you-can-check-without-a-gpu) · [Use your own models](#run-your-own-models) · [Trial design](PROTOCOL.md) · [Results](RESULTS.md) · [Apache 2.0](LICENSE)

## A result you can check without a GPU

On a 6 GiB RTX 3060 Laptop GPU, four routed experts decoded 39% faster and used **85% more total request time per passing program** than eight experts on MBPP. The same configuration used less time per success on two smaller samples. See [the local results and limitations](RESULTS.md), including the first-block grading check.

```sh
uv run --no-project --with-requirements requirements-extras.txt python audit.py evidence/rtx3060.json results/replay
```

This replays the paired analysis from 321 rows of measurements. It needs no weights, model server or external dataset. The saved [audit](evidence/rtx3060-audit.json) includes paired intervals, block intervals and sensitivity checks.

## Does stopping early help?

I compared full replies with a stop at the first code fence following a newline. I tested the first Python block in **both** versions. On MBPP with four experts, time per passing program fell by 52%. On HumanEval, it fell by 43%. Each time, one fewer program passed. With eight experts, HumanEval showed no clear time savings.

Replay all four comparisons from the [compact measurements](evidence/early-stop.json) on a CPU.

```sh
uv run --no-project --with-requirements requirements-extras.txt python replay_stop.py
```

See [the paired results and two failure cases](RESULTS.md#early-stopping) and [the trial protocol](PROTOCOL.md).

## Correct answers within a deadline

Try the [business decision replay](BUSINESS.md) to compare two review policies on 64 financial tables and two response deadlines on 164 Python problems. The replay includes a check of the two reference labels that drove the review decision.

```sh
uv run --no-project python decisions.py evidence/business.json --sensitivity evidence/finqa-sensitivity.json
```

How often does the model solve a problem in 15 seconds? The [cross-domain protocol](DOMAINS.md) compares four and eight experts on Python programming, science questions and financial tables. It also measures how the result changes when you ask for an explanation or supply evidence.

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
