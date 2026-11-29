# Loan decisions with recourse

A model that approves or declines loan applicants, plus an answer to the question a declined applicant actually has: **what would I need to change?**

Most credit models stop at a score. This project trains three of them on 150,000 real borrower records, then generates the smallest realistic changes that would flip each rejection and measures how good those suggestions are.

**Live app:** https://loan-recourse.streamlit.app

![The app showing three options for a declined applicant](reports/figures/app.png)

## What it does

1. **Cleans the data.** Drops impossible records, fixes a column that silently means two different things and fills gaps using the training split only.
2. **Trains three models** on the same ten features: logistic regression, gradient boosting (XGBoost) and a small neural network. Each gets its own approval cutoff, chosen on validation data.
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

![ROC and precision recall curves](reports/figures/roc_pr_curves.png)

Only about 1 in 15 borrowers defaults, so accuracy is misleading here. ROC AUC and PR AUC measure ranking quality. Precision, recall and approval rate are measured at each model's cutoff.

The three models are close. XGBoost ranks borrowers best, but the gap to logistic regression is under 0.01 AUC.

### Recourse quality

Measured on 500 applicants sampled from the 1,376 in the test set that all three models reject, so every model is judged on the same people.

| Model | Stage | Coverage | Validity | Options per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|---|
| Logistic regression | dice_raw | 79.2% | 100% | 2.37 | 1.59 | 5.22 | 61.4% |
| Logistic regression | refined | 79.2% | 100% | 0.80 | 1.01 | 2.62 | 78.6% |
| Gradient boosting (XGBoost) | dice_raw | 53.2% | 100% | 1.53 | 1.78 | 5.76 | 28.4% |
| Gradient boosting (XGBoost) | refined | 53.2% | 100% | 0.93 | 1.57 | 3.55 | 40.4% |
| Neural network (MLP) | dice_raw | 54.2% | 100% | 1.59 | 1.67 | 4.91 | 36.2% |
| Neural network (MLP) | refined | 54.2% | 100% | 0.98 | 1.35 | 2.06 | 47.6% |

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
- **Logistic regression gives one kind of advice.** 97% of its top suggestions are a single change: lower card utilization. The other two models spread their suggestions across utilization, debt payments and income.
- **Refinement matters.** It cut the median distance of a suggestion by 38% to 58% depending on the model and raised the share of applicants with a one feature fix.
- **No recourse means payment history.** Applicants with no valid suggestion under XGBoost average 1.4 payments that were 90+ days late, against 0.4 for those who get one.

### Effort against distance

Distance says how far a suggestion is. It doesn't say how hard it is. So each suggestion also gets an **effort score**: every change is measured as a share of where the applicant starts, then weighted by how hard that kind of change is to make (card utilization 1, debt payments 2, income 3).

For applicants with more than one option, does the easiest option match the closest one?

| Model | Applicants with 2+ options | Rankings disagree | Share |
|---|---|---|---|
| Logistic regression | 3 | 1 | 33.3% |
| Gradient boosting (XGBoost) | 143 | 100 | 69.9% |
| Neural network (MLP) | 157 | 91 | 58.0% |
| All models | 303 | 192 | 63.4% |

**In 63% of the cases where an applicant has more than one option, the closest suggestion is not the easiest one.** Ranking by distance alone would put a harder option first most of the time.

The first example in the app shows it. Distance ranks "cut card utilization from 95% to 58%" last of three options. Effort ranks it first by a wide margin, because the other two also need a 35% raise or halving debt payments. The app lets you switch between the two rankings.

Logistic regression barely appears here because it almost always offers a single option.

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
streamlit run app.py
```

If `import xgboost` fails on a Mac with a `libomp` error, run `brew install libomp`.

## Project layout

```
app.py              Streamlit app
src/config.py       column names and the recourse rules
src/data.py         loading, cleaning and splitting
src/features.py     feature engineering used inside the pipelines
src/train.py        trains and compares the three models
src/recourse.py     DiCE generation, refinement and scoring
src/effort.py       effort score
src/compare_rankings.py   effort ranking against distance ranking
models/             trained pipelines and summary statistics the app needs
reports/            metrics, tables and figures
```

## Limits

- Suggestions describe what would change **this model's** decision. They are not causal claims about what makes someone less likely to default.
- Features are treated as independent. In real life paying down a card and lowering debt payments move together.
- The effort weights are my own judgment. They are not fitted to how people actually choose between options. Testing them against real choices is the next step.
- The cutoff maximizes F1 on validation data. A real lender would set it from the cost of a default against the profit on a good loan.

## Data

[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit), a public Kaggle competition dataset. The raw file is not included here. Only trained models and summary statistics are.
