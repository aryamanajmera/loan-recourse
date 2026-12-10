# Loan decisions with recourse

[![tests](https://github.com/aryamanajmera/loan-recourse/actions/workflows/tests.yml/badge.svg)](https://github.com/aryamanajmera/loan-recourse/actions/workflows/tests.yml)

A model that approves or declines loan applicants, plus an answer to the question a declined applicant actually has: **what would I need to change?**

The dataset contains 150,000 borrower records. I trained the models on 104,811 of them, then searched for small, allowed changes that would flip a rejection.

The first version found suggestions with a random search. This version checks every combination on a grid, proves when no suggestion exists for one of the models and audits the first version's published numbers against the new search. [What the audit changed](#checking-the-first-version) is below.

**Live app:** https://loan-recourse.streamlit.app

**Live API:** https://loan-recourse-api.onrender.com/docs

*Free hosting puts both to sleep when nobody has used them for a while. If the app shows a sleep screen, click the wake button and give it about a minute. The API wakes by itself when a request arrives and that first request can take about a minute.*

![The app showing three options for a declined applicant](reports/figures/app.png)

## What it does

1. **Cleans the data.** Drops impossible records, fixes a column that silently means two different things and fills gaps using the training split only.
2. **Trains three models** on the same ten features: logistic regression, gradient boosting (XGBoost) and a small neural network. Each gets its own approval cutoff, chosen on validation data. A fourth, XGBoost with common sense rules built in, is a follow up experiment.
3. **Searches for recourse.** For applicants every model rejects, an exhaustive search tries every combination of the allowed changes on a grid and keeps the smallest ones that flip the decision. Each applicant is shown up to three: the closest, the easiest and one more.
4. **Scores the suggestions** on validity, sparsity, proximity and effort, then compares the three models on how much recourse they leave people.
5. **Checks itself.** The first version used a random search. An audit puts its published numbers next to the exhaustive search and reports what moved.
6. **Serves it** two ways: a Streamlit app where you can enter an applicant and see the decision and the options, plus [a web API](#the-api) that answers the same questions as JSON.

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

Measured on 500 applicants sampled from the 1,376 in the test set that all three models reject, so every model is judged on the same people. The numbers are from the exhaustive search and `reports/search_summary.md`.

| Model | Coverage | Validity | Suggestions per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|
| Logistic regression | 79.2% | 100% | 0.88 | 1.11 | 2.58 | 78.4% |
| Gradient boosting (XGBoost) | 63.4% | 100% | 1.48 | 2.03 | 3.24 | 34.4% |
| Neural network (MLP) | 58.6% | 100% | 1.34 | 1.51 | 1.77 | 48.8% |

| Column | Meaning |
|---|---|
| Coverage | Share of rejected applicants with at least one suggestion. A suggestion has to clear a bar: risk below the cutoff with half a percentage point to spare |
| Validity | Share of the suggestions shown that clear that bar when the model scores them again |
| Suggestions per applicant | Average number of suggestions an applicant is shown, out of at most 3 |
| Mean features changed | Sparsity: how many features a suggestion changes |
| Median distance | Proximity: total change in median absolute deviations. Lower is closer |
| One feature fix | Share of applicants who are shown a suggestion that changes a single feature |

An applicant is shown up to three suggestions: the closest, the easiest (the one with the lowest effort score) and one more that offers a different trade-off. [How the recourse step works](#how-the-recourse-step-works) explains how they are found and picked.

What stands out:

- **The simplest model leaves the most recourse.** Logistic regression gives about 8 in 10 rejected applicants a way to get approved (79.2%). XGBoost and the neural network give it to about 6 in 10 (63.4% and 58.6%).
- **392 of the 396 applicants covered by logistic regression were shown an option that changed just one thing.** Its suggestions change 1.11 features on average, against 2.03 for XGBoost and 1.51 for the neural network.
- **Applicants without an option had more late payments.** Under XGBoost, applicants the grid found no option for average 2.23 payments that were 90+ days late, against 0.54 for those it found one for.

### Checking the first version

The first version of this project found suggestions with [DiCE](https://github.com/interpretml/DiCE)'s random search. A random search can only report what it happened to find, so `src/search_audit.py` puts the same applicants through the exhaustive search and compares the two. The full tables are in `reports/search_audit.md`.

Applicants with at least one suggestion, out of the 500 sampled:

| Model | Random search | Exhaustive search | Found only by the exhaustive search | Found only by the random search |
|---|---|---|---|---|
| Logistic regression | 396 (79.2%) | 396 (79.2%) | 0 | 0 |
| Gradient boosting (XGBoost) | 266 (53.2%) | 317 (63.4%) | 51 | 0 |
| Neural network (MLP) | 271 (54.2%) | 293 (58.6%) | 22 | 0 |

**The headline still holds.** The simplest model leaves the most recourse. The gap is smaller than the first version said, because the random search undersold XGBoost by about 10 points and the neural network by about 4. It missed nobody under logistic regression.

**Why it missed some.** The random search only tries a limited number of random points, so it can miss an option that works in a very narrow range. Logistic regression's risk changes smoothly, which likely made its options easy to land on. XGBoost and the neural network can have tiny pockets of approval. That is the likely reason. I have not tested it across the 500.

**What it missed is hard to do.** The table takes each applicant's easiest option on the grid and splits applicants by whether the random search had found anything for them.

| Model | Found by | Applicants | Median effort of the easiest option | Easiest option cuts debt payments by 90% or more |
|---|---|---|---|---|
| Gradient boosting (XGBoost) | both searches | 266 | 0.60 | 9.8% |
| Gradient boosting (XGBoost) | only the exhaustive search | 51 | 2.86 | 90.2% |
| Neural network (MLP) | both searches | 271 | 0.39 | 13.7% |
| Neural network (MLP) | only the exhaustive search | 22 | 2.24 | 95.5% |

The random search mostly missed options that are hard to follow. For more than 9 in 10 of the applicants it missed under either model, even the easiest option the grid found means cutting monthly debt payments by at least 90%. For scale, paying off every debt payment scores an effort of 2.0. So the exhaustive search gives a fuller picture of who could get approved. It does not make these two models look better, because most of the extra options would be tough to pull off.

**Where both searches found something,** the exhaustive search's closest suggestion was closer for 227 of 266 applicants under XGBoost and 155 of 271 under the neural network. The random search was closer for 4 applicants, all under XGBoost. Each of those 4 suggestions holds a value the grid does not try: 3 hold an unrounded value the random search kept as a last resort and 1 holds a value between two grid values.

**The other published numbers moved too.** Each one is covered in its own section below.

| The first version said | Under the exhaustive search |
|---|---|
| Coverage of 79.2%, 53.2% and 54.2% | 79.2%, 63.4% and 58.6% |
| The closest option is not the easiest in 64.3% of cases, pooled over the three models | 78.3% under XGBoost, 71.0% under the neural network and 7.7% under logistic regression |
| Logistic regression almost always offers a single option | The grid found two or more options for 351 of the 396 applicants who had at least one |
| Applicants with no suggestion under XGBoost average 2.0 payments 90+ days late, against 0.4 | 2.23 against 0.54 |
| The rules raise coverage by 11.2 points at the same approval rate (95% interval 8.4 to 14.4) | 18.8 points (15.4 to 22.6) |
| 62 applicants are covered only with the rules and 56.5% of them are asked to cut debt payments by 90% or more | 95 applicants and 82.1% |

The second row and the last one are not like for like. There the first version worked from the up to three suggestions the random search returned per applicant and the audit works from every option the grid found.

### Effort against distance

Distance says how far a suggestion is. It doesn't say how hard it is. So each suggestion also gets an **effort score**: every change is measured as a share of where the applicant starts, then weighted by how hard that kind of change is to make (card utilization 1, debt payments 2, income 3). The **easiest** option is the one with the lowest effort score.

For applicants with two or more options, is the easiest option also the closest one?

| Model | Applicants with 2+ options | Easiest is not the closest | Share |
|---|---|---|---|
| Logistic regression | 351 | 27 | 7.7% |
| Gradient boosting (XGBoost) | 290 | 227 | 78.3% |
| Neural network (MLP) | 259 | 184 | 71.0% |

**With these weights, the closest option is not the easiest one for most applicants who have a choice under XGBoost and the neural network: 78.3% and 71.0%.** Ranking by distance alone would put a harder option first most of the time.

Logistic regression is the exception. The grid found two or more options for 351 of the 396 applicants who had at least one. For 27 of them the easiest option is not the closest one. In all 27 one of the two is the other with an extra step, so under logistic regression the two rankings never disagree about a different kind of option.

I report each model on its own. Pooled over the three models the share is 48.7% (438 of 900), which hides more than it shows: logistic regression's 351 applicants pull it down while the other two models sit above 70%.

**How this was measured.** The table compares every option the exhaustive search found for an applicant. The first version compared the up to three suggestions the random search returned per applicant and got 64.3% pooled: 70.9% for XGBoost, 58.7% for the neural network and a single logistic regression applicant with a choice. The two sets of numbers are not like for like.

The first example in the app shows the gap. Under XGBoost the closest option is to pay off the monthly debt payments in full. Cutting card utilization from 95% to 58% is last of the three options by distance and first by effort by a wide margin. The app labels the two "Closest" and "Easiest" and lets you switch between the two rankings.

**How much does that depend on the weights?** The three weights are a judgment call, so `src/effort_sensitivity.py` reruns the comparison for every combination of 1, 2 and 3. This check was run on the first version's results: the up to three suggestions per applicant from the random search, pooled over the models. It has not been rerun on the exhaustive search, so its percentages belong next to the first version's 64% and not next to the table above.

| | Easiest option is not the closest |
|---|---|
| My weights (1, 2, 3) | 64% |
| Equal weights (1, 1, 1) | 54% |
| Lowest of 25 weightings | 41% |
| Median | 54% |
| Highest | 65% |

![Disagreement between effort and distance for each weighting](reports/figures/effort_sensitivity.png)

For the first version's suggestions the disagreement never goes away. It is at least 41% under every weighting and over half under 19 of 25. But my weights sit near the top of the range, so 64% is the generous end. The safer claim is that the easiest option differs from the closest one in roughly 40% to 65% of cases and in 54% when all three kinds of change are treated as equally hard. Under the exhaustive search the weights also decide which option the app calls the easiest.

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

**Accuracy.** Plain XGBoost and XGBoost with rules had nearly identical ROC AUC on this test set: 0.8617 and 0.8620. Their PR AUC was 0.3851 and 0.3891.

**Recourse.** Each comparison uses 500 applicants that both versions reject. There are two, because the F1 rule gives the constrained model a more lenient cutoff and a more lenient model is easier to get approved by no matter how it was built. The recourse numbers are from the exhaustive search.

*Same approval rate.* The constrained model's cutoff is moved so both approve the same share of applicants.

| Model | Cutoff | Approval rate | Precision | Recall |
|---|---|---|---|---|
| Gradient boosting (XGBoost) | 0.192 | 90.9% | 0.374 | 0.514 |
| XGBoost with monotonic rules | 0.189 | 91.0% | 0.372 | 0.509 |

| Model | Coverage | Validity | Suggestions per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|
| Gradient boosting (XGBoost) | 70.6% | 100% | 1.75 | 1.92 | 2.15 | 46.0% |
| XGBoost with monotonic rules | 89.4% | 100% | 2.09 | 1.88 | 2.40 | 51.6% |

*Each model at its own cutoff.*

| Model | Cutoff | Approval rate | Precision | Recall |
|---|---|---|---|---|
| Gradient boosting (XGBoost) | 0.192 | 90.9% | 0.374 | 0.514 |
| XGBoost with monotonic rules | 0.241 | 92.9% | 0.415 | 0.447 |

| Model | Coverage | Validity | Suggestions per applicant | Mean features changed | Median distance | One feature fix |
|---|---|---|---|---|---|---|
| Gradient boosting (XGBoost) | 69.4% | 100% | 1.64 | 2.04 | 3.10 | 37.0% |
| XGBoost with monotonic rules | 96.6% | 100% | 2.26 | 1.80 | 2.17 | 60.6% |

**A closer look.** `src/rules_analysis.py` resamples the test set to see whether the accuracy gap is real. The audit resamples the applicants to put an interval on the coverage gain, then asks how demanding the suggestions are. The recourse rows are at the same approval rate.

| Question | Result |
|---|---|
| Accuracy gap in ROC AUC, rules minus plain | 0.0002, 95% interval −0.0018 to 0.0023 |
| How often rules scores higher when the test set is resampled | 59% of the time. 50% would be a coin flip |
| Coverage gain at the same approval rate | 18.8 points, 95% interval 15.4 to 22.6 |
| Applicants covered by both, only with rules, only by plain | 352, 95 and 1 |
| Median effort of the easiest option, applicants both cover | 0.52 plain, 0.51 with rules |
| Median effort of the easiest option, applicants only rules covers | 2.71 |
| Easiest option cuts debt payments by 90% or more | 14.8% of those both cover, 82.1% of the newly covered |

Effort is the score from the section above. The easiest option is taken over every option the grid found.

**A proof of when no suggestion exists.** A suggestion has to clear a bar: the risk must end up more than half a percentage point below the cutoff, so it doesn't sit right on the line. The best case moves all three things a suggestion may change as far as they are allowed to go. Under XGBoost with rules, if the best case misses the bar then no allowed change lowers the risk enough to meet the app's safety margin for a suggestion. That model's risk can only fall or stay the same when a feature moves the allowed way, so every other option is a smaller version of the best case and cannot be safer. The exhaustive search agrees with the proof. It found nothing for any applicant whose best case missed the bar: 53 of the 500 at the same approval rate and 17 at the model's own cutoff.

Missing the bar is not the same as being declined. A best case can land under the cutoff and still inside that half point. Then the applicant could be approved but the app has no suggestion to show. The app's message says which of the two it is.

Under the other three models a smaller change can sometimes work better than a bigger one, so a best case that misses the bar only rules out that one combination. The grid found a suggestion anyway for 16 of 120 such applicants under logistic regression, 78 of 261 under XGBoost and 36 of 243 under the neural network.

**What I take from this.** Plain XGBoost and XGBoost with rules had nearly identical ROC AUC on this test set. When I resampled the test set, the version with rules came out ahead 59% of the time, barely better than a coin flip. The rules do fix the advice. Plain XGBoost moved risk the wrong way on card utilization for 298 of the 300 applicants I tested. The constrained model never did.

On recourse, the fair comparison is the one at the same approval rate, where coverage rises from 70.6% to 89.4%. The 96.6% figure flatters the constrained model because its own cutoff is more lenient.

The gain comes with a catch and the exhaustive search made both bigger. The gain is 18.8 points where the first version measured 11.2. For the 352 applicants both versions cover, the easiest option is about as easy either way. For 82.1% of the 95 applicants who got an option only with the rules even the easiest option required cutting monthly debt payments by at least 90%. Coverage alone would have hidden that. The effort score is what shows it.

I would still ship the constrained model, because its ROC AUC is nearly identical, its advice never contradicts common sense and it can say for certain when no allowed change will meet the safety margin. I would not claim it gives many more people a realistic way forward. The other caveats are that I chose the ten rules by judgment and tested them on one dataset.

## How the recourse step works

**What a suggestion may change.** Only three things, each in one direction: lower card utilization, lower monthly debt payments or raise income by at most 50%. Age and dependents are locked. So are past late payments, because that history only changes with time. This is set in `src/config.py`.

That choice matters. Late payments are the strongest signal in the data, so locking them means some applicants have no valid suggestion at all. Coverage below 100% is an honest result, not a bug.

**Search.** The search gives each of the three dials a suggestion may change (card utilization, debt payments and income) a ladder of up to 51 values, from where the applicant is now to the furthest allowed. It tries every combination (132,651 of them when all three have room to move) and the model approves or declines each one. Most approved combinations are pointless to offer, because nobody would choose the harder one when an easier one already works. So an option is dropped when another approved option asks for the same or less on every dial. The rungs are 2% of the range apart, so the real tipping point can sit between two of them. The search goes back into that last step, splits it into ten smaller ones and keeps the smallest change that still gets approved with half a percentage point to spare. Every value it tries is rounded to a readable number first, so the model has scored each option exactly as it is shown.

**Which options are shown.** The search often finds a dozen or more options and the app shows up to three. It saves a spot for the closest option and a spot for the easiest, the one with the lowest effort score. The last spot goes to the closest of the rest that offers a different trade-off from both. An option does not count as different when it moves the same dials as one already shown, because that is the same plan with slightly different numbers and not a real alternative, or when it is one already shown with extra steps: more dials moved without asking for at least 20% less on any of them. When one option is both the closest and the easiest it is labelled "Closest and easiest" and two spots are left for alternatives.

The closest option can still be hard to pull off, so it's worth showing it alongside the lowest-effort option. There's room for one genuinely different alternative and the Distance/Effort switch just changes the order. The first version showed the three closest options that differ. `reports/search_summary.md` counts what that rule would do with everything the grid finds: it would leave the easiest option off the list for 118 of 290 applicants with a choice under XGBoost (40.7%) and 62 of 259 under the neural network (23.9%).

The closest and the easiest are both shown even when one is the other with an extra step, because they still give the applicant a real choice. That is the case for 30 of the 500 applicants under XGBoost and 24 under the neural network.

**When nothing is found.** Under the model with rules the search starts with the best case. If that misses the bar, the proof above says nothing else can clear it and the search stops after one prediction. Under the other models "found nothing" means no point on the grid clears the bar. It is not proof that nothing exists.

Feature engineering lives inside each model pipeline. A suggestion changes raw inputs like income. Derived features such as debt to income are recomputed automatically.

**The first version.** The first version generated candidates with DiCE's random search, then cleaned each one up: undo the changes the flip doesn't need, pull it back toward the applicant, round it and keep up to three that differ. That code is still in `src/recourse.py` and its results are in `reports/recourse_summary*.md`, because the audit measures against them.

## The API

**Docs page:** https://loan-recourse-api.onrender.com/docs

I shipped an API that lets you choose one of the app's four models and see its decision for a loan applicant, its estimated risk of default and its approval cutoff. Before implementation, I finalized the API contract defining what you can send and what each endpoint returns.

If the model declines the applicant, the API uses the app's search method to find up to three suggestions. Each suggestion can change one or more fields and the suggested changes must bring the estimated risk more than half a percentage point below the model's approval cutoff.

| Endpoint | What it returns |
|---|---|
| `POST /score` | The decision, the estimated default risk and the model's approval cutoff |
| `POST /recourse` | The same, plus up to three suggestions for a declined applicant. With no suggestion it says whether the search found a change that gets under the cutoff, whether having no suggestion is proven and the lowest risk reached |
| `GET /models` | The four models, their cutoffs and whether each can prove that no suggestion exists |
| `GET /health` | `{"status":"ok"}` once the service is awake. It scores nothing |

A request is one JSON object with the model's name and the ten applicant fields. The docs page lists every field with its range and lets you send a request from the browser. This request is the app's first example:

```bash
curl -X POST https://loan-recourse-api.onrender.com/score \
  -H "Content-Type: application/json" \
  -d '{"model": "gradient_boosting", "revolving_utilization": 95, "monthly_income": 4200, "monthly_debt": 1900, "open_credit_lines": 4, "real_estate_loans": 0, "age": 33, "dependents": 1, "late_30_59": 2, "late_60_89": 0, "late_90": 0}'
```

```json
{
  "model": "gradient_boosting",
  "decision": "declined",
  "estimated_default_risk": 0.25482866168022156,
  "approval_cutoff": 0.1917981505393982
}
```

Sent to `/recourse`, the same applicant gets three suggestions. This is the easiest one:

```json
{
  "label": "Easiest",
  "changes": {"revolving_utilization": {"from": 95, "to": 58}},
  "estimated_default_risk_after": 0.15793657302856445,
  "distance": 2.5212594126876113,
  "effort": 0.3894736842105263
}
```

### What a caller can count on

- The API uses the values the caller sends. It rejects an invalid request with every problem listed at once and never rounds a value, caps it or fills in a missing field.
- It uses applicant values only to answer the request. It never saves them or writes them to logs.
- Every suggestion is scored again on its own before it is returned. Applying its changes and sending them to `/score` with the same model gives the exact risk shown, on the same running service.
- Only XGBoost with monotonic rules can prove that no allowed change clears the safety margin. Under the other three models the search can miss a change between the values it checks.
- The API stops a suggested income at $100,000 a month, the most it accepts as input, so every suggestion is an applicant `/score` accepts. The app has no such ceiling, so for an income above $66,667 a month the two can suggest different changes.

### How fast it is

Seconds for one request from my Mac to the live service on 2026-12-08, condensed from `reports/api_live_51_steps.md`. Each row for a declined applicant pools the answers with suggestions and the answers with none.

| Request | Median | Slowest |
|---|---|---|
| `/health`, which does no work | 0.09 | 0.18 |
| `/score`, any model | 0.10 to 0.11 | 0.35 |
| `/recourse`, approved applicant | 0.10 to 0.11 | 0.20 |
| `/recourse`, declined, logistic regression | 0.97 | 1.30 |
| `/recourse`, declined, neural network | 1.45 | 3.28 |
| `/recourse`, declined, XGBoost with monotonic rules | 3.38 | 4.74 |
| `/recourse`, declined, XGBoost | 3.66 | 6.57 |

A score took about a tenth of a second at the median. So did a recourse request for an approved applicant, because it skips the search. For a declined applicant the median answer took from about 1 second to 3.7 depending on the model. When plain XGBoost found no suggestion the median rose to 5.65 seconds, because the API then scores the grid a second time to find the lowest risk it can report. XGBoost with rules answered the same kind of request in a median of 0.39 seconds, because it can stop after one check.

I tested 24 made up applicants under each model from one Mac on one day, sending one request at a time. Every time includes the network trip to Render and a free service shares its hardware, so the same request can take longer at another hour. The service runs one search at a time, so a search waits its turn when another is already running. No number here includes that wait.

`reports/api_benchmark.md` has the same measurement for the image in a container on my Mac, held to the free tier's limits of a tenth of a CPU and 512 MB. Memory peaked at 333 MB there.

### After a quiet period

Render puts a free service to sleep after 15 minutes without a request. My first `/health` request after 17 quiet minutes waited 37.27 seconds for the service to wake. The request was held and then answered, with no error first. [Render's docs](https://render.com/docs/faq) say waking takes about a minute, so expect the first request after a quiet period to be slow.

All 192 answers matched byte for byte before and after the sleep and `/score` returned the exact risk shown for all 80 suggestions both times. I promise that exact match only on the same running service, because I tested one wake, could not verify which hardware Render used and didn't test a restart from the dashboard.

### The rate limit

The API allows 30 requests in any 60 seconds per client address, counted across `/score` and `/recourse` together. A caller over the limit gets HTTP 429 with a `Retry-After` header that says how many seconds to wait. Callers who share an address share the limit. `/health`, `/models` and the docs page are never counted.

The first deployment counted Render's proxy addresses and not callers, so every caller shared the same counts. I configured the service to use the client address supplied by Cloudflare and then tested it. The first 30 requests from my Mac succeeded, request 31 returned 429 with a wait of 57 seconds and neither made up address header I sent, `CF-Connecting-IP` or `X-Forwarded-For`, let me pass as another caller. That run is in `reports/api_live_51_steps.md`.

In a separate check by hand that morning my phone got a 200 on one request over 5G while my Mac was still getting 429s, confirming separate counts for those two addresses in that test. That check is not in the report.

### Settings

The service reads these from the environment. None is a secret.

| Setting | Default | What it does |
|---|---|---|
| `SEARCH_STEPS` | 51 | The most values the search's grid has per field |
| `RATE_LIMIT` and `RATE_WINDOW` | 30 and 60 | Requests allowed per client address in that many seconds |
| `CLIENT_HEADER` | not set | The header a proxy writes the caller's address into, so the rate limit counts callers and not the proxy. On Render it is `CF-Connecting-IP`. Set it only where a proxy sets that header on every request. Anywhere else a caller can write it and pass as someone new each time |
| `ALLOWED_ORIGINS` | none | Sites whose pages may call the API from a browser |

## Run it yourself

Needs Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# put cs-training.csv in data/ first (see data/README.md)
python -m src.train              # trains the models, writes models/ and reports/
python -m src.check_rules        # which models break the common sense rules
python -m src.search_summary     # the exhaustive search: what each applicant is shown, a few minutes

# the first version's random search and the audit against it
python -m src.recourse --n 500   # generates and scores recourse, about 3 minutes
python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone
python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone_matched --same-approval-rate
python -m src.compare_rankings   # effort ranking against distance ranking
python -m src.effort_sensitivity # the same comparison across 25 different weightings
python -m src.rules_analysis     # is the accuracy gap real, plus the rules under the random search
python -m src.search_audit       # the random search's numbers against the exhaustive search, about 15 minutes

streamlit run app.py

# the web API on http://127.0.0.1:8000, with its docs page at /docs
pip install -r requirements-api.txt
python -m uvicorn api.main:app

# the same API as a container on http://localhost:10000
docker build -t loan-recourse-api .
docker run --rm -p 10000:10000 loan-recourse-api

# how the two API reports were made
python -m src.api_benchmark      # the container held to the free tier's limits, about 20 minutes
python -m src.api_live https://loan-recourse-api.onrender.com   # the live service, about 38 minutes, most of it waiting
```

If `import xgboost` fails on a Mac with a `libomp` error, run `brew install libomp`.

## Tests

939 automated checks run on every push through GitHub Actions. They need no Kaggle data, only the trained models in this repo and a few made up applicants.

They confirm that every suggestion really flips the decision, never touches a locked feature and only moves features the allowed way. They check each step of the exhaustive search against a slow, plain version of the same rule and confirm that the search and the proof never disagree for the model with rules. They confirm that the model with monotonic rules never moves risk the wrong way and that plain XGBoost does, so the check is able to fail. They rebuild the audit's tables on made up applicants where every number can be worked out by hand. They also run the app without a browser and compare what is on the page with what the search returned. They hold the API to its contract as well: what it accepts and refuses, that `/score` gives every suggestion the identical risk and that no applicant value reaches a log.

```bash
pip install -r requirements.txt -r requirements-api.txt pytest httpx2
pytest
```

## Project layout

```
app.py              Streamlit app
api/                the web API: /score, /recourse, /models and /health
Dockerfile          the web API as a container
src/config.py       column names and the recourse rules
src/data.py         loading, cleaning and splitting
src/features.py     feature engineering used inside the pipelines
src/train.py        trains and compares the four models
src/search.py       exhaustive recourse search and the rule for which options are shown
src/shared.py       loading the models and the helpers both searches share
src/best_case.py    the best case check, which is a proof for the model with rules
src/search_summary.py     what the exhaustive search shows each applicant
src/search_audit.py       the first version's numbers against the exhaustive search
src/api_benchmark.py      times the API in a container held to a tenth of a CPU and 512 MB
src/api_live.py           times the API where it is deployed and tries its rate limit
src/recourse.py     the first version's search: DiCE generation and refinement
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
- The exhaustive search is exhaustive to its grid and no further. It tries up to 51 values per feature, so an approved range narrower than one step can slip between two of them. For the models without rules its coverage is a minimum: XGBoost's count rose from 317 of 500 to 320 when the grid was made twice as fine. Only the model with rules has an exact number.
- A suggestion must bring the unrounded estimated risk more than half a percentage point below the model's approval cutoff. If the best change the search finds puts the risk below the cutoff by half a percentage point or less, the model would approve the changed inputs, but the search returns no suggestion.
- The effort weights are my own judgment and they decide which option counts as the easiest. Other weightings were only tested on the first version's suggestions. None of them are fitted to how people actually choose between options.
- Effort is measured against where an applicant starts, so paying off a small debt payment scores the same as paying off a large one.
- What counts as a different option rests on a 20% rule that is a judgment call too.
- Why the random search missed what it missed is a likely explanation, not a tested one.
- The cutoff maximizes F1 on validation data. A real lender would set it from the cost of a default against the profit on a good loan.
- Every suggestion is checked against a model that was trained once. Whether it would still flip the decision after the model is retrained has not been tested and the half a percentage point of margin was not sized for that.
- Every result comes from one dataset. None of the findings has been checked on a second one.
- Whether coverage or effort differs by age has not been checked. The data has age but no sex or race, so even that fairness check would be a narrow one.
- The grid search is practical here because only three features can change. At the default setting, the initial grid has up to 51 values for each of the three adjustable features, giving at most 132,651 combinations. The search can then check additional values between grid points to refine a suggestion. Each additional feature with 51 values would multiply the full grid size by 51. I have not tested this approach on data with many adjustable features.
- The API's times come from one caller on one day sending one request at a time. They include the network and leave out any wait behind another caller's search.
- A suggestion's risk is promised to match `/score` exactly on the same running service only. The match held across one sleep on Render and one restart in a container on my Mac. A restart on Render and other hardware were not tested.
- That the rate limit counts each caller alone rests on one automated run from one address, one request from a phone and Cloudflare standing in front of the service.
- The API accepts some inputs outside the training data, including ages 18 to 20.

## Data

[Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit), a public Kaggle competition dataset. The raw file is not included here. Only trained models and summary statistics are.
