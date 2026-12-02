# Loan decisions with recourse

[![tests](https://github.com/aryamanajmera/loan-recourse/actions/workflows/tests.yml/badge.svg)](https://github.com/aryamanajmera/loan-recourse/actions/workflows/tests.yml)

A model that approves or declines loan applicants, plus an answer to the question a declined applicant actually has: **what would I need to change?**

Most credit models stop at a score. This project trains three of them on 150,000 real borrower records, then generates the smallest realistic changes that would flip each rejection and measures how good those suggestions are.

**Live app:** https://loan-recourse.streamlit.app

*Free hosting puts the app to sleep when nobody has used it for a while. If you see a sleep screen, click the wake button and give it about a minute.*

![The app showing three options for a declined applicant](reports/figures/app.png)

## What it does

1. **Cleans the data.** Drops impossible records, fixes a column that silently means two different things and fills gaps using the training split only.
2. **Trains three models** on the same ten features: logistic regression, gradient boosting (XGBoost) and a small neural network. Each gets its own approval cutoff, chosen on validation data. A fourth, XGBoost with common sense rules built in, is a follow up experiment.
3. **Generates recourse.** For applicants every model rejects, [DiCE](https://github.com/interpretml/DiCE) proposes counterfactuals. A refinement step then makes them sparse, minimal and distinct.
4. **Scores the suggestions** on validity, sparsity, proximity and effort, and compares the three models on how much recourse they leave people.
5. **Serves it** in a Streamlit app where you can enter an applicant and see the decision and the options.

## Results

Trained on 104,811 borrowers and evaluated on a held out test set of 22,460.

### Model comparison

| Model | ROC AUC | PR AUC | Cutoff | Precision | Recall | F1 | Approval rate |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.853 | 0.373 | 0.212 | 0.379 | 0.469 | 0.419 | 91.8% |
| Gradient boosting (XGBoost) | 0.862 | 0.385 | 0.192 | 0.374 | 0.514 | 0.433 | 90.9% |
| Neural network (MLP) | 0.859 | 0.388 | 0.263 | 0.410 | 0.445 | 0.427 | 92.8% |
| XGBoost with monotonic rules | 0.862 | 0.389 | 0.241 | 0.415 | 0.447 | 0.430 | 92.9% |

![ROC and precision recall curves](reports/figures/roc_pr_curves.png)

Only about 1 in 15 borrowers defaults, so accuracy is misleading here. ROC AUC and PR AUC measure ranking quality. Precision, recall and approval rate are measured at each model's cutoff.

The first three models are close. XGBoost ranks borrowers best, but the gap to logistic regression is under 0.01 AUC. The fourth row is a follow up experiment, covered further down.

### Recourse quality

Measured on 500 applicants sampled from the 1,376 in the test set that all three models reject, so every model is judged on the same people.

| Model | Stage | Coverage | Validity | Options per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|---|
| Logistic regression | dice_raw | 79.2% | 100% | 2.37 | 1.59 | 5.22 | 61.4% |
| Logistic regression | refined | 79.2% | 100% | 0.79 | 1.01 | 2.62 | 78.6% |
| Gradient boosting (XGBoost) | dice_raw | 53.2% | 100% | 1.53 | 1.78 | 5.76 | 28.4% |
| Gradient boosting (XGBoost) | refined | 53.2% | 100% | 0.93 | 1.56 | 3.54 | 40.4% |
| Neural network (MLP) | dice_raw | 54.2% | 100% | 1.59 | 1.67 | 4.91 | 36.2% |
| Neural network (MLP) | refined | 54.2% | 100% | 0.97 | 1.34 | 2.08 | 47.6% |

| Column | Meaning |
|---|---|
| Coverage | Share of rejected applicants who get at least one valid suggestion |
| Validity | Share of returned suggestions that really flip the decision when checked against the model |
| Options per applicant | Average number of distinct valid suggestions, out of 3 asked for |
| Mean features changed | Sparsity: how many features a suggestion changes |
| Median distance | Proximity: total change in median absolute deviations. Lower is closer |
| One feature fix | Share of applicants who can flip the decision by changing a single feature |

`dice_raw` is what DiCE returns. `refined` is the same candidates after the cleanup described below.

What stands out:

- **The simplest model leaves the most recourse.** Logistic regression gives 79% of rejected applicants a way to flip the decision. XGBoost and the neural network give it to just over half.
- **Logistic regression gives one kind of advice.** 99% of its top suggestions are a single change: lower card utilization. The other two models spread their suggestions across utilization, debt payments and income.
- **Refinement matters.** It cut the median distance of a suggestion by 39% to 58% depending on the model and raised the share of applicants with a one feature fix.
- **No recourse means payment history.** Applicants with no valid suggestion under XGBoost average 2.0 payments that were 90+ days late, against 0.4 for those who get one.

### Effort against distance

Distance says how far a suggestion is. It doesn't say how hard it is. So each suggestion also gets an **effort score**: every change is measured as a share of where the applicant starts, then weighted by how hard that kind of change is to make (card utilization 1, debt payments 2, income 3).

For applicants with more than one option, does the easiest option match the closest one?

| Model | Applicants with 2+ options | Rankings disagree | Share |
|---|---|---|---|
| Logistic regression | 1 | 0 | 0.0% |
| Gradient boosting (XGBoost) | 141 | 100 | 70.9% |
| Neural network (MLP) | 155 | 91 | 58.7% |
| All models | 297 | 191 | 64.3% |

**With these weights, the closest suggestion is not the easiest one in 64% of the cases where an applicant has more than one option.** Ranking by distance alone would put a harder option first most of the time.

The first example in the app shows it. Distance ranks "cut card utilization from 95% to 58%" last of three options. Effort ranks it first by a wide margin, because the other two also need a 35% raise or halving debt payments. The app lets you switch between the two rankings.

Logistic regression barely appears here because it almost always offers a single option.

**How much does that depend on the weights?** The three weights are a judgment call, so `src/effort_sensitivity.py` reruns the comparison for every combination of 1, 2 and 3.

| | Easiest option is not the closest |
|---|---|
| My weights (1, 2, 3) | 64% |
| Equal weights (1, 1, 1) | 54% |
| Lowest of 25 weightings | 41% |
| Median | 54% |
| Highest | 65% |

![Disagreement between effort and distance for each weighting](reports/figures/effort_sensitivity.png)

The disagreement never goes away. It is at least 41% under every weighting and over half under 19 of 25. But my weights sit near the top of the range, so 64% is the generous end. The safer claim is that the easiest option differs from the closest one in roughly 40% to 65% of cases, and in 54% when all three kinds of change are treated as equally hard.

### Experiment: building common sense into the model

Plain XGBoost is free to learn any pattern, including ones that make no sense as advice. `src/check_rules.py` takes 300 test applicants, changes one feature at a time while holding the rest fixed and looks for the predicted risk moving the wrong way by at least one percentage point.

| Wrong way move | Model | Applicants affected (of 300) | Largest move |
|---|---|---|---|
| Card utilization goes up, risk goes down | Gradient boosting (XGBoost) | 298 | 16.4 points |
| Card utilization goes up, risk goes down | XGBoost with monotonic rules | 0 | 0.0 points |
| Debt payments go up, risk goes down | Gradient boosting (XGBoost) | 109 | 11.3 points |
| Debt payments go up, risk goes down | XGBoost with monotonic rules | 0 | 0.0 points |
| Income goes up, risk goes up | Gradient boosting (XGBoost) | 162 | 26.8 points |
| Income goes up, risk goes up | XGBoost with monotonic rules | 0 | 0.0 points |

The fourth model is the same XGBoost with ten rules built in, listed as `MONOTONE_RULES` in `src/config.py`. Risk may never fall as card utilization, debt or late payments rise. Risk may never rise as income rises.

**Accuracy.** On the test set plain XGBoost scores 0.8617 ROC AUC and 0.3851 PR AUC. With the rules it scores 0.8620 and 0.3891.

**Recourse.** Each comparison uses 500 applicants that both versions reject. There are two, because the F1 rule gives the constrained model a more lenient cutoff, and a more lenient model is easier to get approved by no matter how it was built.

*Same approval rate.* The constrained model's cutoff is moved so both approve the same share of applicants.

| Model | Cutoff | Approval rate | Precision | Recall |
|---|---|---|---|---|
| Gradient boosting (XGBoost) | 0.192 | 90.9% | 0.374 | 0.514 |
| XGBoost with monotonic rules | 0.189 | 91.0% | 0.372 | 0.509 |

| Model | Stage | Coverage | Validity | Options per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|---|
| Gradient boosting (XGBoost) | dice_raw | 61.8% | 100% | 1.78 | 1.71 | 4.91 | 40.2% |
| Gradient boosting (XGBoost) | refined | 61.8% | 100% | 1.15 | 1.46 | 2.48 | 51.6% |
| XGBoost with monotonic rules | dice_raw | 73.0% | 100% | 2.11 | 1.76 | 5.06 | 41.0% |
| XGBoost with monotonic rules | refined | 73.0% | 100% | 1.42 | 1.51 | 2.71 | 57.6% |

*Each model at its own cutoff.*

| Model | Cutoff | Approval rate | Precision | Recall |
|---|---|---|---|---|
| Gradient boosting (XGBoost) | 0.192 | 90.9% | 0.374 | 0.514 |
| XGBoost with monotonic rules | 0.241 | 92.9% | 0.415 | 0.447 |

| Model | Stage | Coverage | Validity | Options per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|---|
| Gradient boosting (XGBoost) | dice_raw | 57.0% | 100% | 1.65 | 1.77 | 5.54 | 33.0% |
| Gradient boosting (XGBoost) | refined | 57.0% | 100% | 1.01 | 1.57 | 3.46 | 44.8% |
| XGBoost with monotonic rules | dice_raw | 83.8% | 100% | 2.43 | 1.77 | 5.30 | 48.8% |
| XGBoost with monotonic rules | refined | 83.8% | 100% | 1.59 | 1.47 | 2.49 | 66.0% |

**A closer look.** `src/rules_analysis.py` resamples the data to see which gaps are real, then asks how demanding the suggestions are.

| Question | Result |
|---|---|
| Accuracy gap in ROC AUC, rules minus plain | 0.0002, 95% interval −0.0018 to 0.0023 |
| How often rules scores higher when the test set is resampled | 59% of the time. 50% would be a coin flip |
| Coverage gain at the same approval rate | 11.2 points, 95% interval 8.4 to 14.4 |
| Applicants covered by both, only with rules, only by plain | 303, 62 and 6 |
| Median effort of the easiest option, applicants both cover | 0.48 plain, 0.45 with rules |
| Median effort of the easiest option, applicants only rules covers | 2.03 |
| Asked to cut debt payments by 90% or more | 5% of those both cover, 56% of the newly covered |

Effort is the score from the section above.

**What I take from this.** The rules cost nothing in accuracy. The two scores are too close to tell apart: when I resampled the test set, the version with rules came out ahead 59% of the time, barely better than a coin flip. The rules do fix the advice. Plain XGBoost moved risk the wrong way on card utilization for 298 of the 300 applicants I tested. The constrained model never did.

On recourse, the fair comparison is the one at the same approval rate, where coverage rises from 62% to 73%. The 84% figure flatters the constrained model because its own cutoff is more lenient.

The gain comes with a catch. For the 303 applicants both versions cover, the suggestions are about as easy as before. The 62 newly covered applicants get much harder ones: a median effort of 2.0 against 0.45, and over half are asked to cut their debt payments by 90% or more. Coverage alone would have hidden that. The effort score is what shows it.

I would still ship the constrained model, because it is as accurate and its advice never contradicts common sense. I would not claim it gives many more people a realistic way forward. The other caveats are that I chose the ten rules by judgment and tested them on one dataset.

## How the recourse step works

**What a suggestion may change.** Only three things, each in one direction: lower card utilization, lower monthly debt payments or raise income by at most 50%. Age and dependents are locked. So are past late payments, because that history only changes with time. This is set in `src/config.py`.

That choice matters. Late payments are the strongest signal in the data, so locking them means some applicants have no valid suggestion at all. Coverage below 100% is an honest result, not a bug.

**Generate.** DiCE's random search samples points inside each applicant's permitted ranges and keeps the ones the model approves.

**Refine.** Raw candidates are valid but far away, so each one goes through four steps:

1. **Sparsify:** undo any change the flip doesn't need, smallest first.
2. **Shrink:** bisect along the line back to the applicant and stop at the closest point that is still approved, with half a percentage point to spare.
3. **Round and verify:** round to readable values, always away from the applicant, then check against the model again.
4. **Pick distinct options:** keep up to three, closest first, skipping any that is the same advice with extra steps.

Feature engineering lives inside each model pipeline. A suggestion changes raw inputs like income, and derived features such as debt to income are recomputed automatically.

## Run it yourself

Needs Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# put cs-training.csv in data/ first (see data/README.md)
python -m src.train              # trains the models, writes models/ and reports/
python -m src.recourse --n 500   # generates and scores recourse, about 3 minutes
python -m src.compare_rankings   # effort ranking against distance ranking
python -m src.effort_sensitivity # the same comparison across 25 different weightings
python -m src.check_rules        # which models break the common sense rules

# the monotonic rules experiment: plain XGBoost against XGBoost with rules
python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone
python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone_matched --same-approval-rate
python -m src.rules_analysis     # are the gaps real, and how demanding are the new suggestions

streamlit run app.py
```

If `import xgboost` fails on a Mac with a `libomp` error, run `brew install libomp`.

## Tests

42 automated checks run on every push through GitHub Actions. They need no Kaggle data, only the trained models in this repo and a few made up applicants.

They confirm that every suggestion really flips the decision, never touches a locked feature and only moves features the allowed way. They also confirm that the model with monotonic rules never moves risk the wrong way, and that plain XGBoost does, so the check is able to fail.

```bash
pip install pytest
pytest
```

## Project layout

```
app.py              Streamlit app
src/config.py       column names and the recourse rules
src/data.py         loading, cleaning and splitting
src/features.py     feature engineering used inside the pipelines
src/train.py        trains and compares the three models
src/recourse.py     DiCE generation, refinement and scoring
src/effort.py       effort score
src/examples.py     made up applicants used by the app and the tests
src/compare_rankings.py   effort ranking against distance ranking
src/effort_sensitivity.py reruns that comparison across different weights
src/check_rules.py  checks each model against the common sense rules
src/rules_analysis.py   a closer look at the rules experiment
models/             trained pipelines and summary statistics the app needs
reports/            metrics, tables and figures
tests/              automated checks
```

## Limits

- Suggestions describe what would change **this model's** decision. They are not causal claims about what makes someone less likely to default.
- Features are treated as independent. In real life paying down a card and lowering debt payments move together.
- The effort weights are my own judgment. The sensitivity check shows the conclusion survives other weightings, but none of them are fitted to how people actually choose between options. Testing against real choices is the next step.
- The cutoff maximizes F1 on validation data. A real lender would set it from the cost of a default against the profit on a good loan.

## Data

[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit), a public Kaggle competition dataset. The raw file is not included here. Only trained models and summary statistics are.
