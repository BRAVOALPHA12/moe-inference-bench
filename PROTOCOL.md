# Does a closing code fence change the routing tradeoff?

This is a follow-up to an exploratory run on one 6 GiB RTX 3060 Laptop GPU. The original 257 MBPP prompts motivated this experiment. Reusing them can test an intervention on these tasks, with no independent holdout.

## Plan recorded before the follow-up

- Replay all 257 prompts under four and eight routed experts. Within each configuration pair an ordinary response with a server stop sequence of newline plus three backticks. The stop can also match an opening fence following prose. Count those failures.
- Use the same GGUF, llama.cpp server, context, greedy settings, one slot, warm-ups and no prompt caching as the original. Shuffle sorted IDs with seed 20261216. Alternate expert order by block and policy order by item, block and expert count. Use two prompts in the first block and up to twelve thereafter. Checkpoint every response.
- The primary contrast is four experts with stopping versus four experts without it. Compare total request seconds divided by the number of passing programs, including failures in elapsed time. Always report the pass-rate difference alongside cost. Secondary contrasts are the eight-expert stop effect and the four-versus-eight comparison under stopping.
- Grade visible tests in bounded WASI. Apply the same first Python block extraction to both policies for the primary comparison. Separately report the original longest-block grader to reveal sensitivity to extraction. Exclude a prompt from graded comparisons if its reference cannot run. Report all timing pairs separately.
- Use 20,000 paired prompt bootstrap draws for descriptive 95% intervals. Recheck the cost ratio by resampling whole blocks. Use exact two-sided McNemar tests for discordant pass flags. Secondary comparisons are exploratory. These intervals describe sensitivity to task mix and do not establish performance across devices or future runs.
- Report how often stopped output matches the control prefix. Runtime and generation can vary across repeated requests. An early-stop speed gain can cost correct solutions. A failure to detect a quality difference does not establish equivalent quality.

Keep original outputs private. Publish only aggregate statistics and compact measurements with no prompts, generated programs, or local machine paths.

## HumanEval follow-up

Use the completed [domain study](DOMAINS.md) as the baseline. This tests the same stop sequence on another coding dataset. The original domain study used full generation and longest-block extraction. This experiment generates fresh controls alongside early stopping, then grades both with first-block extraction and reports the longest-block sensitivity separately. The earlier HumanEval outputs are used only to check reproduction of the full text.

```sh
uv run --no-project --with-requirements requirements-extras.txt python human_trial.py results/domains data/domains data/python-3.15.2-wasi_sdk-33.zip results/humaneval-stop --check
uv run --no-project --with-requirements requirements-extras.txt python human_trial.py results/domains data/domains data/python-3.15.2-wasi_sdk-33.zip results/humaneval-stop
```

The 164 functions each receive four conditions, making 656 measured responses. The protocol records the code digests before generation. Each reference and submission runs under WASI against the withheld unit tests. Check the graded denominator, prefix agreement and pass changes alongside the paired time ratios in `analysis/RESULTS.md`. Keep the same arguments and working directory to resume after a pause.
