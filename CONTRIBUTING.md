# Contributing to MoE Inference Bench

Start with a small reproducible change. A scorer fix should include a failing example and show how it changes the denominator. Include a synthetic test for new adapters. Keep private prompts, generated code, model files, access credentials, and absolute machine paths out of contributions.

## Offline checks

From the repository root, run the tests and two replays with Python 3.12 and uv. No model or GPU is needed.

```sh
uv run --no-project --python 3.12 --with-requirements requirements-extras.txt python -m unittest discover -v
uv run --no-project --python 3.12 python decisions.py evidence/business.json --deadlines 5 15 30
uv run --no-project --python 3.12 --with-requirements requirements-extras.txt python audit.py evidence/rtx3060.json results/check
```

When reporting inference results, identify the exact model revision, quantization, server build, hardware and offload settings. Preserve prompt order, pairing, stopping and grading policies. Show failed and excluded cases. Keep timings from live runs separate from policy simulations. Never execute generated code or third-party tests directly on your host. Use the isolated grading workflow in the README.

## README graphics

The [generator](tools/animate_deadlines.py) reads only the shareable HumanEval times and pass indicators in [business.json](evidence/business.json). It steps the deadline in half seconds, holding at five, fifteen and thirty seconds. Each time point counts tasks that passed and returned by the deadline. No smoothing or interpolation of counts is used.

The [other five animations and three graphs](tools/visualize_results.py) use the published MBPP pairs, the baseline audit and the two stopping trials. The running totals follow the order of records in the file. The timeline in the two stop examples illustrates response order. Only the printed times measure duration. The output order comes from the [two case studies](RESULTS.md#early-stopping).

Put [Barlow Condensed Bold](https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-Bold.ttf) and [Barlow Regular](https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Regular.ttf) in `tools/fonts/`. The font files remain external to this repository. Run these commands from the repository root. The graphics require no model or GPU.

```sh
uv run --no-project --python 3.13 --with pillow==12.3.0 python tools/animate_deadlines.py tools/fonts
uv run --no-project --python 3.12 --with pillow==13.0.0 --with-requirements requirements-extras.txt python tools/visualize_results.py tools/fonts
```

Check the held frames against the deadline report and the four comparisons from `replay_stop.py`. Check that alternative text in the README reflects any changed measurements. Run `git diff --cached --check` and review the staged file list before committing. Original code is released under the [Apache License 2.0](LICENSE). Upstream data, models and tooling retain their own terms.
