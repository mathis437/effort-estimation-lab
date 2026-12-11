# effort-estimation-lab

[![CI](https://github.com/mathis437/effort-estimation-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mathis437/effort-estimation-lab/actions/workflows/ci.yml)

How accurate can a software effort estimate honestly be? A pre-registered backtest on two public datasets of real projects, with prediction ranges whose coverage is checked, not assumed.

**[Open the live explorer](https://mathis437.github.io/effort-estimation-lab/demo.html)**: slide a tolerance, turn one estimate into the range it needs, read the locked decisions.

## TL;DR

| Question | Answer | Where |
|---|---|---|
| Can an estimate be within 10% of the real effort 90% of the time? | **No.** 6% of projects (China) and 10% (Kitchenham) with the locked model; 7% and 19% with a plain rule of thumb; 40% for the original human estimates on Kitchenham | frozen set, 644 projects |
| What range holds 9 times out of 10? | Estimate divided and multiplied by about **3.8** (Kitchenham) to **6** (China) for the locked model; by **1.6** for the human estimates | same |
| Are the prediction ranges honest? | **Yes.** Measured coverage 80.4% and 90.0% (China), 80.0% and 90.3% (Kitchenham) for nominal 80% and 90% | jackknife+, leave-one-out |
| Does the model chosen on other datasets beat a rule of thumb? | **No.** It is worse on both frozen datasets, significantly (Holm p = 3e-4 and 6e-3) | pre-registered rule D3 |
| Is the model better than the original human estimate? | **No.** On Kitchenham the human estimate is much closer (median error factor 1.17 vs 1.71, p = 3e-14) | pre-registered rule D4 |

![Predicted vs actual](docs/fig_predicted_vs_actual.png)
![Claims vs reality](docs/fig_claims.png)

## What this is

Six public datasets of finished software projects, each with a functional size (function points or KLOC) and the effort actually spent. Four are used to choose a model, two are kept frozen and scored once. The estimators use size only:

- **Rule of thumb**: effort = size × median(effort/size) over the other projects.
- **Log-log regression**: ln(effort) = a + b·ln(size).
- **Analogy**: average effort of the k projects closest in size (k = 1, 2, 3, 5).

Every project gets a prediction from a model that never saw it (leave-one-out) and a **jackknife+** prediction interval at nominal 80% and 90%. The headline range, "estimate ÷ × f", is the empirical quantile of the absolute log error: the factor f such that the actual effort falls inside for 80% or 90% of projects.

## The protocol

1. **Write the plan first.** `plan.json` fixes the datasets, models, metrics and decision rules D1 to D5 before any model is fitted. It also lists what I had looked at beforehand (column names, row counts, effort ranges, a few rows).
2. **Tune on four datasets.** Desharnais, Maxwell, Miyazaki94 and NASA93 are used only to pick a primary model by a fixed rule (lowest mean rank of median absolute log error).
3. **Freeze.** `frozen/lock.json` stores hashes of the plan, the four code modules and the six data files, and the chosen model.
4. **Score once.** `evaluate-frozen` runs China and Kitchenham, refuses if anything changed since the lock, and refuses a second run unless `--allow-repeat`, which is logged in `frozen/access_log.jsonl`.
5. **Reproduce.** `reproduce` recomputes the report from a fresh download and compares it with the committed one (tolerance 1e-6). CI does this on every push.

### What the tuning rule picked, and why that matters

The rule picked the 3-nearest-analogues model, with a mean rank of 2.50 against 2.75 for the plain rule of thumb. That is a near tie, and it did not survive contact with new data: on both frozen datasets the rule of thumb is better. I report the locked model as the headline because the plan said to, not because it is the best model here.

## Results in detail

Frozen datasets, leave-one-out. Share of projects within 10% / 25% / 50% of the actual effort, and the factor f for 90% of projects:

| | Projects | Within 10% | Within 25% | Within 50% | f (90%) |
|---|---|---|---|---|---|
| China, rule of thumb | 499 | 7% | 19% | 42% | 5.2 |
| China, locked model | 499 | 6% | 19% | 36% | 6.1 |
| Kitchenham, rule of thumb | 145 | 19% | 39% | 62% | 3.2 |
| Kitchenham, locked model | 145 | 10% | 28% | 54% | 3.8 |
| Kitchenham, original human estimate | 145 | 40% | 62% | 86% | 1.6 |

Interval coverage of the locked model (nominal 80% / 90%): China 80.4% / 90.0%, Kitchenham 80.0% / 90.3%. The Wilson 95% intervals contain the nominal levels, so rule D2 (honest intervals) holds. Full numbers for all six models are in `reports/frozen.json`.

## What I would and would not conclude

- A claim of 90% accuracy on size-only estimates is not supported by these data. The honest statement is a range: about ÷ × 3 to 6 around the estimate for 9 in 10 projects.
- Honest ranges are cheap to build and check, and they are the useful output. A single number with a stated precision is not.
- On Kitchenham the human estimate is far better than anything built from size alone. This does not show that humans beat software in general: the human estimators probably knew things the size measure does not capture, and the data cannot say what.

## Limits

- **No text, no LLM test.** The datasets have no project descriptions, so "an AI reading a project brief" could not be tested. This is a size-only study.
- **Size is often measured late.** The model gets the final size; the human estimate was made earlier. That favours the model, and it still loses on Kitchenham.
- **I cannot say when or how the human estimate was made.** It is a column called first estimate in one company's data.
- **Two datasets.** Different companies, countries, eras and measurement methods; the results will not transfer automatically.
- **The tuning pick was a near tie** (see above), so the "locked model" results mostly say that a near-tie pick is fragile.
- **Peeking at basic facts.** I looked at columns, row counts and effort ranges before writing the plan. I fitted nothing. The split into tuning and frozen datasets is written in the plan, which was fixed before any model was fitted.
- **Leave-one-out intervals** have coverage guarantees under exchangeability; projects from the same company are probably not fully exchangeable.
- **Dataset licences are not verified** for the original donors; the data is not redistributed.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                # 44 tests
python -m effortlab fetch          # downloads the six files, checks each SHA-256
python -m effortlab reproduce      # recomputes the frozen report and compares it with the committed one
python scripts/make_figures.py     # figures and demo data
```

`tune`, `freeze` and `evaluate-frozen` are the protocol steps, kept for reference. The lock is already in place, so freezing or re-scoring will be refused.

## Layout

```
effortlab/models.py      size-only estimators with closed-form leave-one-out   (hashed in the lock)
effortlab/conformal.py   jackknife+ intervals                                  (hashed)
effortlab/metrics.py     PRED, log error, coverage, Wilcoxon                   (hashed)
effortlab/protocol.py    tune, freeze, score once, reproduce                   (hashed)
effortlab/data.py        fetch + checksum, standardise
plan.json                the pre-registered plan
frozen/                  lock.json, access_log.jsonl
reports/                 tuning.json, frozen.json
docs/                    figures and the live explorer
DATA_NOTICE.md           why the data is not in this repo
```

MIT licence for the code. The datasets belong to their original authors; see `DATA_NOTICE.md`.
