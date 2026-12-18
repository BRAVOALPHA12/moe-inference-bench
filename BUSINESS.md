# Is a second model pass worth the wait?

An analyst can review 13 of 64 extracted figures before a batch goes out. Which 13 should they inspect? We replayed two rules on the same [FinQA development cases](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/dataset/dev.json) using [previously recorded requests](DOMAINS.md). This is a simulated review queue. No figures were released and no human review time was measured.

## What changed the decision

The four-expert and eight-expert settings of the same model returned matching, parseable numbers on 51 cases. This set the review budget of 13. For a comparison at equal volume, the single-pass batch rule sends the 13 slowest eight-expert responses to review. The rules select different cases.

| Rule with no deadline | Review | Skip review | Label mismatches among those skipping review | Summed request time |
| --- | ---: | ---: | ---: | ---: |
| Use eight experts and review the slowest replies | 13 | 51 | 3 | 8.92 min |
| Run both settings and review disagreements or parsing failures | 13 | 51 | 1 | 16.04 min |

Inspecting the cases behind the difference changes the interpretation. Two published labels appear inconsistent with the provided tables. Both cases went to review under agreement. Both were returned by the single-pass rule.

| Local ID and source record | What the table implies | What the benchmark expects |
| --- | --- | --- |
| finqa-6 · AES/2003/page_52.pdf-2 | For the three months ending December, November and December proceeds total 78 + 145 + 150 = 373 million. The eight-expert answer was 373. | The reference calculation adds a further 23 million from August, giving 396. |
| finqa-41 · ABMD/2009/page_56.pdf-1 | The total of 20,147 thousand equals 20.147 million. The eight-expert answer was 20.15 after rounding. | The reference sums the total and its four components, which themselves sum to 20,147. The resulting 40,294 also omits the conversion to millions. |

As an exploratory sensitivity check, count only those two eight-expert answers as passes. Keep every review decision unchanged. **Both policies then have one mismatch in 51 released cases.** The original labels remain intact. These two cases were inspected after seeing outcomes. This is not a full independent audit of all 64 labels.

The remaining shared mismatch, finqa-26 (JPM/2013/page_209.pdf-1), illustrates correlated errors. Both settings divided 72,629 by 64,553 and returned 1.13. The reference subtracts them to give 8,076. The wording mixes a net amount with a comparison. A workflow could ask the analyst to specify the operation and unit before requesting a number.

**Decision for a pilot.** The evidence is too weak to justify spending 80% more request time on agreement alone. Review based on latency is a simple comparator, not a validated risk predictor. The 13-case budget came from the observed agreement rate. A stronger trial would preselect a review capacity, independently check labels and units before inference, then measure reviewer time and residual errors on unseen tables. Use different reviewers for label creation and delivery decisions.

## A second question for coding assistants

How many of the same 164 Python requests returned a test-passing answer before the user stopped waiting? At five seconds, four experts produced 35 passing answers and eight experts produced six. At 15 seconds the counts were 106 and 127. A fast preview and a background task may warrant different defaults. The time cutoff covers generation through the complete response. Tests ran later. These examples do not measure acceptance by developers, test execution latency or production concurrency.

## Run the replay

The [full report](evidence/decision-replay.md) includes missed deadlines, review counts, on-time failures and Wilson intervals. At 15 seconds, sequential agreement returned 32 of 64 without a label mismatch. Even 0 in 32 has a 95% Wilson upper bound of 10.7% under a binomial model. Cases were selected from a short, table-only subset and the intervals cannot correct for that.

```sh
uv run --no-project python decisions.py evidence/business.json --sensitivity evidence/finqa-sensitivity.json
uv run --no-project python decisions.py evidence/business.json --deadlines 3 8 20 --switch-seconds 5
uv run --no-project python decisions.py results/domains --export results/my-observations.json
```

Python 3.12 with the standard library is sufficient. A domain run directory must have its own grades, measurements and raw responses. Alternatively, supply a JSON array like [the exported observations](evidence/business.json) with unique IDs. Use `finqa` for numeric tasks with agreement on a normalized value and `humaneval` for binary test results. The `k4` and `k8` fields represent paired settings. Each includes request seconds (`s`), pass status (`ok`), and whether the output supplied a parseable number (`valid`, always true for code). Set `agree` independently of correctness, only when both values parse and match. The bundled numeric scorer uses two decimal places with half-up rounding.

The simulated sequential time sums two separately measured requests per case plus a user-defined switching overhead, zero by default. No server reloads, waiting in a queue or review labor are included. Every request runs to completion, even after the illustrative deadline. Keep these times separate from actual end-to-end service latency.
