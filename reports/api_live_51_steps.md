# API benchmark on the live service

What a caller on the internet gets from the API where it is deployed: https://loan-recourse-api.onrender.com, a free web service on Render. 24 applicants were sent to `/score` and `/recourse` under each of the four models, one request at a time. Then the service was left alone for 17 minutes, because Render puts a free service to sleep after 15 minutes without a request. A request woke it and every request was sent a second time. The applicants are the app's examples and made up ones. None is a row from the dataset.

Made by `python -m src.api_live https://loan-recourse-api.onrender.com` on 2026-12-08, starting at 10:59 UTC. The service's docs page said its search uses up to 51 values per feature. Its four models and their cutoffs are the ones in this repo.

Read every number here with these limits in mind:
- Every time includes the network between the machine that sent the requests and the service. Each request opened a connection of its own. The first table shows what that costs when the service does no work.
- This is one caller on one day, sending one request at a time. A free service shares its hardware, so the same request can take longer at another hour.
- The applicants are made up. How long a search takes depends on the applicant, so real applicants would give other medians.
- The requests were kept under the service's rate limit, taken to be 30 requests in any 60 seconds. The time spent waiting for that is in none of the tables.
- Memory was not measured, because a free service gives no way to read it. `reports/api_benchmark.md` has it for the same image in a container with the same limits.
- Whether the service woke up on the same hardware it went to sleep on is not known.

## The round trip alone

Seconds for one request to `/health`, which scores nothing: the network, the connection and whatever stands in front of the service. Sent at the start of each run.

| request     |   requests |   median seconds |   slowest |
|:------------|-----------:|-----------------:|----------:|
| GET /health |         40 |             0.09 |      0.18 |

## Time for one /score

Seconds from sending a request to holding the whole answer, over both runs.

| model                        |   requests |   median seconds |   slowest |
|:-----------------------------|-----------:|-----------------:|----------:|
| Logistic regression          |         48 |             0.11 |      0.24 |
| Gradient boosting (XGBoost)  |         48 |             0.10 |      0.35 |
| Neural network (MLP)         |         48 |             0.11 |      0.22 |
| XGBoost with monotonic rules |         48 |             0.10 |      0.20 |

## Time for one /recourse

An approved applicant is not searched for. A declined applicant is. Its answer either holds suggestions or says there are none. Under XGBoost with monotonic rules the search can stop after one check when even the best case misses the safety margin.

| model                        | applicant                  |   requests |   median seconds |   slowest |
|:-----------------------------|:---------------------------|-----------:|-----------------:|----------:|
| Logistic regression          | approved, so no search     |         18 |             0.11 |      0.17 |
| Logistic regression          | declined, with suggestions |         26 |             0.97 |      1.30 |
| Logistic regression          | declined, no suggestion    |          4 |             0.78 |      1.29 |
| Gradient boosting (XGBoost)  | approved, so no search     |         12 |             0.11 |      0.20 |
| Gradient boosting (XGBoost)  | declined, with suggestions |         18 |             3.58 |      4.38 |
| Gradient boosting (XGBoost)  | declined, no suggestion    |         18 |             5.65 |      6.57 |
| Neural network (MLP)         | approved, so no search     |         16 |             0.10 |      0.16 |
| Neural network (MLP)         | declined, with suggestions |         18 |             1.57 |      3.28 |
| Neural network (MLP)         | declined, no suggestion    |         14 |             1.25 |      2.21 |
| XGBoost with monotonic rules | approved, so no search     |         24 |             0.10 |      0.18 |
| XGBoost with monotonic rules | declined, with suggestions |         18 |             3.61 |      4.74 |
| XGBoost with monotonic rules | declined, no suggestion    |          6 |             0.39 |      0.48 |

## How many searches fit in a minute

The service runs one search at a time. The last column is 60 seconds over the median time for a declined applicant, rounded down: what one caller can get answered in a minute when every request is a declined applicant under that model. The rate limit can allow fewer.

| model                        |   requests |   median seconds |   answers a minute at that pace |
|:-----------------------------|-----------:|-----------------:|--------------------------------:|
| Logistic regression          |         30 |             0.97 |                              61 |
| Gradient boosting (XGBoost)  |         36 |             3.66 |                              16 |
| Neural network (MLP)         |         32 |             1.45 |                              41 |
| XGBoost with monotonic rules |         24 |             3.38 |                              17 |

## Waking from sleep

Render starts a sleeping service again when a request arrives. The script asks `/health` until the service itself answers and counts a wait of more than 5 seconds as waking from sleep. At first contact nothing is known about how long the service had been left alone. The last two rows are the first requests after that answer. The tables above leave them out.

| measure                                                            | first contact   | after being left alone   |
|:-------------------------------------------------------------------|:----------------|:-------------------------|
| minutes the service was left alone before it                       | not known       | 17                       |
| seconds until /health answered                                     | 0.20            | 37.27                    |
| counted as waking from sleep (more than 5 seconds)                 | no              | yes                      |
| seconds for the first /score, under Gradient boosting (XGBoost)    | 0.12            | 0.26                     |
| seconds for the first /recourse, under Gradient boosting (XGBoost) | 3.99            | 4.17                     |

The request that woke the service was held until the service could answer it. Nothing else came back first.

## The same answers after the sleep

Every request of the first run was sent again after the service woke and the two answers were compared byte for byte. Each suggestion returned before the sleep was also sent to `/score` with its changes made, once before the sleep and once after it. Each time the risk was compared with the one the suggestion showed.

| model                        |   answers compared |   same after the sleep |   suggestions |   same risk from /score before the sleep |   same risk from /score after it |
|:-----------------------------|-------------------:|-----------------------:|--------------:|-----------------------------------------:|---------------------------------:|
| Logistic regression          |                 48 |                     48 |            14 |                                       14 |                               14 |
| Gradient boosting (XGBoost)  |                 48 |                     48 |            21 |                                       21 |                               21 |
| Neural network (MLP)         |                 48 |                     48 |            21 |                                       21 |                               21 |
| XGBoost with monotonic rules |                 48 |                     48 |            24 |                                       24 |                               24 |

Every answer after the sleep was byte for byte the answer before it.

## The rate limit

During the two runs no request was answered with a 429 and no request was sent again after the connection failed or a proxy answered in place of the service. At the end the script sent nothing for 60 seconds and then sent `/score` requests in a row until one was refused, 40 at most.

30 requests were answered and the next one got a 429 that said to wait 57 seconds. So the limit of 30 requests in 60 seconds held for this caller.

A caller who could pass as another address would get around the limit. So right after a refusal at exactly the limit the script sends two more `/score` requests that each claim to come from 203.0.113.7, an address from a range set aside for examples: one in the `CF-Connecting-IP` header and one in the `X-Forwarded-For` header. Then it sends one more request with neither header.

The request with `CF-Connecting-IP` got a 403 and no score. The request with `X-Forwarded-For` was refused by the service with a 429 of its own. After them the request with neither header was still refused. So neither header let this caller pass as another one.

The automated run tested one address. What a second address gets while this one is refused cannot be seen from one machine and has to be checked separately.
