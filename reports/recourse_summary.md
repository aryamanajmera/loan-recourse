| model                       | stage    |   coverage |   validity |   options_per_applicant |   mean_features_changed |   median_distance |   one_feature_fix |
|:----------------------------|:---------|-----------:|-----------:|------------------------:|------------------------:|------------------:|------------------:|
| Logistic regression         | dice_raw |      0.792 |          1 |                   2.372 |                   1.587 |             5.216 |             0.614 |
| Logistic regression         | refined  |      0.792 |          1 |                   0.794 |                   1.01  |             2.625 |             0.786 |
| Gradient boosting (XGBoost) | dice_raw |      0.532 |          1 |                   1.526 |                   1.777 |             5.764 |             0.284 |
| Gradient boosting (XGBoost) | refined  |      0.532 |          1 |                   0.93  |                   1.559 |             3.537 |             0.404 |
| Neural network (MLP)        | dice_raw |      0.542 |          1 |                   1.586 |                   1.668 |             4.908 |             0.362 |
| Neural network (MLP)        | refined  |      0.542 |          1 |                   0.966 |                   1.342 |             2.078 |             0.476 |
