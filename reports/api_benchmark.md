# API benchmark

What the API costs inside a container held to the limits of Render's free web service: 0.1 CPU and 512 MB of memory with no swap. The container ran the image this repo's `Dockerfile` builds. 24 applicants were sent to `/score` and `/recourse` under each of the four models, one request at a time. Then the container was stopped and started again and every request was sent a second time. The applicants are the app's examples and made up ones. None is a row from the dataset.

Made by `python -m src.api_benchmark` on 2026-12-07 with 51 values per feature in the search. Machine: Apple M3. Docker 29.8.2, running aarch64 containers.

Read every number here with these limits in mind:
- The times come from this one machine. A tenth of one of its processor cores is not a tenth of one of Render's, so the same service will be faster or slower there.
- The requests came from the same machine, one at a time. The times hold no network and no waiting behind another caller.
- The applicants are made up. How long a search takes depends on the applicant, so real applicants would give other medians.
- The start times begin when Docker is told to start the container. The time Render takes to wake a sleeping service comes on top.
- The restart was on the same machine with the same image. Whether the answers stay the same on other hardware was not tested.
- The service's rate limit was lifted for the measurement.

## Time for one /score

Seconds from sending a request to holding the whole answer, over both runs.

| model                        |   requests |   median seconds |   slowest |
|:-----------------------------|-----------:|-----------------:|----------:|
| Logistic regression          |         48 |             0.20 |      0.41 |
| Gradient boosting (XGBoost)  |         48 |             0.20 |      0.50 |
| Neural network (MLP)         |         48 |             0.20 |      0.40 |
| XGBoost with monotonic rules |         48 |             0.20 |      0.49 |

## Time for one /recourse

An approved applicant is not searched for. A declined applicant is. Its answer either holds suggestions or says there are none. Under XGBoost with monotonic rules the search can stop after one check when even the best case misses the safety margin.

| model                        | applicant                  |   requests |   median seconds |   slowest |
|:-----------------------------|:---------------------------|-----------:|-----------------:|----------:|
| Logistic regression          | approved, so no search     |         18 |             0.20 |      0.39 |
| Logistic regression          | declined, with suggestions |         26 |             2.80 |      4.81 |
| Logistic regression          | declined, no suggestion    |          4 |             2.45 |      3.60 |
| Gradient boosting (XGBoost)  | approved, so no search     |         12 |             0.20 |      0.30 |
| Gradient boosting (XGBoost)  | declined, with suggestions |         18 |            11.76 |     16.30 |
| Gradient boosting (XGBoost)  | declined, no suggestion    |         18 |            16.59 |     26.91 |
| Neural network (MLP)         | approved, so no search     |         16 |             0.20 |      0.31 |
| Neural network (MLP)         | declined, with suggestions |         18 |             4.55 |      7.30 |
| Neural network (MLP)         | declined, no suggestion    |         14 |             3.74 |      6.50 |
| XGBoost with monotonic rules | approved, so no search     |         24 |             0.20 |      0.49 |
| XGBoost with monotonic rules | declined, with suggestions |         18 |            11.30 |     15.10 |
| XGBoost with monotonic rules | declined, no suggestion    |          6 |             1.00 |      1.30 |

## How many searches fit in a minute

The service runs one search at a time. The last column is 60 seconds over the median time for a declined applicant, rounded down: what the service can answer in a minute when every request is a declined applicant under that model and nothing else is asked of it.

| model                        |   requests |   median seconds |   answers a minute at that pace |
|:-----------------------------|-----------:|-----------------:|--------------------------------:|
| Logistic regression          |         30 |             2.80 |                              21 |
| Gradient boosting (XGBoost)  |         36 |            12.60 |                               4 |
| Neural network (MLP)         |         32 |             4.25 |                              14 |
| XGBoost with monotonic rules |         24 |            10.95 |                               5 |

## Memory

The limit was 512 MB. The kernel stops a container that cannot stay under it, which did not happen. Each number is the peak since that start. The two rows count differently and the larger one is the one to hold against the limit. The kernel's count leaves out files it still held in its cache from an earlier run. The process's count is the memory the server process had in use, its libraries included.

| peak memory in MB                       |   first start |   after the restart |
|:----------------------------------------|--------------:|--------------------:|
| counted by the kernel against the limit |           333 |                 262 |
| in use by the server process            |           291 |                 288 |

## Starting

The last two rows are the first requests after each start. The tables above leave them out.

| seconds                                                 |   first start |   after the restart |
|:--------------------------------------------------------|--------------:|--------------------:|
| from the start command to the first answer from /health |         43.96 |               38.81 |
| the first /score, under Gradient boosting (XGBoost)     |          0.70 |                0.61 |
| the first /recourse, under Gradient boosting (XGBoost)  |         11.40 |               11.30 |

## The same answers after a restart

Every request of the first run was sent again after the restart and the two answers were compared byte for byte. Each suggestion returned before the restart was also sent to `/score` with its changes made, once before the restart and once after it. Each time the risk was compared with the one the suggestion showed.

| model                        |   answers compared |   same after the restart |   suggestions |   same risk from /score before the restart |   same risk from /score after it |
|:-----------------------------|-------------------:|-------------------------:|--------------:|-------------------------------------------:|---------------------------------:|
| Logistic regression          |                 48 |                       48 |            14 |                                         14 |                               14 |
| Gradient boosting (XGBoost)  |                 48 |                       48 |            21 |                                         21 |                               21 |
| Neural network (MLP)         |                 48 |                       48 |            21 |                                         21 |                               21 |
| XGBoost with monotonic rules |                 48 |                       48 |            24 |                                         24 |                               24 |

Every answer after the restart was byte for byte the answer before it.
