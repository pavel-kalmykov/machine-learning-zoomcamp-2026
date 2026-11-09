## Homework 6

> [!NOTE]
> This homework uses the pinned 2026 car fuel-efficiency release in the course
> repository. The plan and report are available in `cohorts/2026/data/`.


### Dataset

In this homework, we continue using the fuel efficiency dataset.
Download it from <a href='https://raw.githubusercontent.com/DataTalksClub/machine-learning-zoomcamp/main/cohorts/2026/data/car_fuel_efficiency_2026.csv'>here</a>.

You can do it with wget:

```bash
wget https://raw.githubusercontent.com/DataTalksClub/machine-learning-zoomcamp/main/cohorts/2026/data/car_fuel_efficiency_2026.csv
```

The goal of this homework is to create a regression model for predicting the car fuel efficiency (column `'fuel_efficiency_mpg'`).



### Preparing the dataset 

Preparation:

* Fill missing values with zeros.
* Do the split with these exact calls:

```python
df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(
    df_full_train, test_size=0.25, random_state=1
)
```

* Use `DictVectorizer(sparse=True)` to turn the dataframes into matrices.

## Question 1

Let's train a decision tree regressor to predict the `fuel_efficiency_mpg` variable. 

* Train a model with `max_depth=1`.


Which original feature is used for splitting the data? If you use
`DictVectorizer`, map a one-hot feature such as `origin=USA` back to its
original column name.


* `'vehicle_weight'`
* `'model_year'`
* `'origin'`
* `'fuel_type'`

### Solution

```python
feature_names = dv.get_feature_names_out()
print(export_text(dt, feature_names=list(feature_names)))
print(feature_names[dt.tree_.feature[0]])
```

The split is a numeric threshold, so the feature name is the original column
(the tree comes from the Marimo notebook, [hw06.py](hw06.py)):

**Result**:

```text
|--- model_year <= 1997.50
|   |--- value: [28.61]
|--- model_year >  1997.50
|   |--- value: [31.17]
model_year
```

**Answer**: `model_year`

## Question 2

Train a random forest regressor with these parameters:

* `n_estimators=10`
* `random_state=1`
* `n_jobs=-1` (optional - to make training faster)


What's the RMSE of this model on the validation data?

* 0.1837
* 1.837
* 18.37
* 183.7

### Solution

```python
rf = RandomForestRegressor(n_estimators=10, random_state=1, n_jobs=-1)
rf.fit(X_train, y_train)
root_mean_squared_error(y_val, rf.predict(X_val))
```

**Result** (RMSE on validation):

```text
1.8393827905033797
```

Only `1.837` is in range among the options.

**Answer**: `1.837`

## Question 3

Now let's experiment with the `n_estimators` parameter

* Try these values of this parameter: `[10, 50, 100, 150]`.
* Set `random_state` to `1`.
* Evaluate the model on the validation dataset.


Which value gives the lowest validation RMSE? Consider 3 decimal places for
calculating the answer.

- 10
- 50
- 100
- 150

### Solution

```python
for n_estimators in [10, 50, 100, 150]:
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=1, n_jobs=-1)
    rf.fit(X_train, y_train)
    print(n_estimators, root_mean_squared_error(y_val, rf.predict(X_val)))
```

**Result** (RMSE per `n_estimators`, raw before rounding):

| `n_estimators` | RMSE |
| --- | --- |
| 10 | 1.839383 |
| 50 | 1.772863 |
| 100 | 1.767643 |
| 150 | 1.768109 |

At 3 decimal places, 100 and 150 tie at `1.768`; the raw score breaks the tie
in favor of 100.

**Answer**: `100`

## Question 4

Let's select the best `max_depth`:

* Try different values of `max_depth`: `[10, 15, 20, 25]`
* For each of these values,
  * try different values of `n_estimators` from `[10, 50, 100, 150]`
  * calculate the mean RMSE 
* Fix the random seed: `random_state=1`


What's the best `max_depth`, using the mean RMSE?

* 10
* 15
* 20
* 25

### Solution

```python
rmses = {}
for max_depth in [10, 15, 20, 25]:
    rmses[max_depth] = {}
    for n_estimators in [10, 50, 100, 150]:
        rf = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=1, n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        rmses[max_depth][n_estimators] = root_mean_squared_error(y_val, rf.predict(X_val))

pd.DataFrame(rmses).mean(axis=0)
```

**Result** (mean RMSE per `max_depth`, averaged over the four `n_estimators` values):

| `max_depth` | mean RMSE |
| --- | --- |
| 10 | 1.754133 |
| 15 | 1.783670 |
| 20 | 1.787846 |
| 25 | 1.786675 |

**Answer**: `10`


## Question 5

We can extract feature importance information from tree-based models. 

At each step of the decision tree learning algorithm, it finds the best split. 
When doing it, we can calculate "gain" - the reduction in impurity before and after the split. 
This gain is quite useful in understanding what are the important features for tree-based models.

In Scikit-Learn, tree-based models contain this information in the
[`feature_importances_`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor.feature_importances_)
field. 

For this homework question, we'll find the most important feature:

* Train the model with these parameters:
  * `n_estimators=10`,
  * `max_depth=20`,
  * `random_state=1`,
  * `n_jobs=-1` (optional)
* Get the feature importance information from this model


What's the most important feature (among these 4)? 

* `vehicle_weight`
*	`horsepower`
* `acceleration`
* `engine_displacement`	

### Solution

```python
importances = pd.Series(rf.feature_importances_, index=dv.get_feature_names_out())
importances[candidates].sort_values(ascending=False)
```

`feature_importances_` is aligned with `dv.get_feature_names_out()`.

**Result**:

```text
vehicle_weight         0.203067
horsepower             0.078468
engine_displacement    0.061152
acceleration           0.055342
```

**Answer**: `vehicle_weight`

## Question 6

Now let's train an XGBoost model! For this question, we'll tune the `eta` parameter:

* Install XGBoost
* Create DMatrix for train and validation
* Create a watchlist
* Train a model with these parameters for 100 rounds:

```
xgb_params = {
    'eta': 0.3, 
    'max_depth': 6,
    'min_child_weight': 1,
    
    'objective': 'reg:squarederror',
    'nthread': 8,
    
    'seed': 1,
    'verbosity': 1,
}
```

Now change `eta` from `0.3` to `0.1`.

Which eta leads to the best RMSE score on the validation dataset?

* 0.3
* 0.1
* Both give equal value

### Solution

```python
watchlist = [(dtrain, "train"), (dval, "val")]

xgb_params = {
    "eta": 0.3,
    "max_depth": 6,
    "min_child_weight": 1,
    "objective": "reg:squarederror",
    "nthread": 8,
    "seed": 1,
    "verbosity": 1,
}

scores = {}
for eta in [0.3, 0.1]:
    xgb_params["eta"] = eta
    results = {}
    xgb.train(
        xgb_params, dtrain, num_boost_round=100,
        evals=watchlist, evals_result=results, verbose_eval=False,
    )
    scores[eta] = pd.Series(results["val"]["rmse"], name=f"eta={eta}")

curves = pd.concat(scores.values(), axis=1)
pd.DataFrame({"final": curves.iloc[-1], "min": curves.min()})
```

The per-round validation RMSE comes from the `evals_result` argument of
`xgb.train` (the `evals_result()` method is gone in xgboost 3.x).

**Result**:

| eta | RMSE at round 100 | min RMSE |
| --- | --- | --- |
| 0.3 | 1.826458 | 1.732048 |
| 0.1 | 1.724810 | 1.712171 |

eta `0.1` is lower both at the final round and at its best round.

**Answer**: `0.1`

## Submit the results

* Submit your results here: https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw06
* The numerical options are calculated from the pinned 2026 release. Use the value that matches your calculation; do not choose a merely close value.
