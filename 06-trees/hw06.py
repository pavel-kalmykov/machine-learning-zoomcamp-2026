import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import numpy as np

    return (pd,)


@app.cell
def _(pd):
    df = pd.read_csv("data/car_fuel_efficiency_2026.csv")
    df = df.fillna(0)
    df
    return (df,)


@app.cell
def _(df):
    # Preparing the dataset 
    # Preparation:
    # * Fill missing values with zeros.
    # * Do the split with these exact calls:
    from sklearn.model_selection import train_test_split


    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
    df_train, df_val = train_test_split(
        df_full_train, test_size=0.25, random_state=1
    )
    return df_train, df_val


@app.cell
def _(df_train, df_val):
    # * Use `DictVectorizer(sparse=True)` to turn the dataframes into matrices.
    from sklearn.feature_extraction import DictVectorizer

    dv = DictVectorizer(sparse=True)
    target = "fuel_efficiency_mpg"

    df_train_dict = df_train.drop(columns=target).to_dict(orient="records")
    df_val_dict = df_val.drop(columns=target).to_dict(orient="records")
    X_train = dv.fit_transform(df_train_dict)
    X_val = dv.transform(df_val_dict)

    y_train = df_train[target]
    y_val = df_val[target]
    return X_train, X_val, dv, y_train, y_val


@app.cell
def _(X_train, y_train):
    # Question 1
    # Let's train a decision tree regressor to predict the `fuel_efficiency_mpg` variable. 
    # * Train a model with `max_depth=1`.
    from sklearn.tree import DecisionTreeRegressor


    dt = DecisionTreeRegressor(max_depth=1)
    dt.fit(X_train, y_train)
    return (dt,)


@app.cell
def _(dt, dv):
    # Which original feature is used for splitting the data? If you use
    # `DictVectorizer`, map a one-hot feature such as `origin=USA` back to its
    # original column name
    from sklearn.tree import export_text


    feature_names = dv.get_feature_names_out()
    print(export_text(dt, feature_names=list(feature_names)))
    print(feature_names[dt.tree_.feature[0]])
    return


@app.cell
def _(X_train, X_val, y_train, y_val):
    # Question 2
    # Train a random forest regressor with these parameters:
    # * `n_estimators=10`
    # * `random_state=1`
    # * `n_jobs=-1` (optional - to make training faster)
    # What's the RMSE of this model on the validation data?

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import root_mean_squared_error

    rf = RandomForestRegressor(n_estimators=10, random_state=1, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_val)

    rmse = root_mean_squared_error(y_val, y_pred)
    rmse
    return RandomForestRegressor, root_mean_squared_error


@app.cell
def _(
    RandomForestRegressor,
    X_train,
    X_val,
    pd,
    root_mean_squared_error,
    y_train,
    y_val,
):
    def _():
        # Question 3
        # Now let's experiment with the `n_estimators` parameter
        #* Try these values of this parameter: `[10, 50, 100, 150]`.
        #* Set `random_state` to `1`.
        #* Evaluate the model on the validation dataset.
        # Which value gives the lowest validation RMSE? Consider 3 decimal places for
        # calculating the answer.

        rmses_by_n_estimators = pd.Series()

        for n_estimators in [10, 50, 100, 150]:
            rf = RandomForestRegressor(n_estimators=n_estimators, random_state=1, n_jobs=-1)
            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_val)
            rmses_by_n_estimators[n_estimators] = root_mean_squared_error(y_val, y_pred)
        return rmses_by_n_estimators.sort_values().round(4)  # 3 gives a tie


    _()
    return


@app.cell
def _(
    RandomForestRegressor,
    X_train,
    X_val,
    pd,
    root_mean_squared_error,
    y_train,
    y_val,
):
    def _():
        # Question 4
        # Let's select the best `max_depth`:
        # * Try different values of `max_depth`: `[10, 15, 20, 25]`
        # * For each of these values,
        #   * try different values of `n_estimators` from `[10, 50, 100, 150]`
        #   * calculate the mean RMSE 
        #   * Fix the random seed: `random_state=1`
        # What's the best `max_depth`, using the mean RMSE?

        rmses = {}
        for max_depth in [10, 15, 20, 25]:
            rmses[max_depth] = {}
            for n_estimators in [10, 50, 100, 150]:
                rf = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=1,
                    n_jobs=-1,
                )
                rf.fit(X_train, y_train)
                y_pred = rf.predict(X_val)
                rmses[max_depth][n_estimators] = root_mean_squared_error(y_val, y_pred)

        grid = pd.DataFrame(rmses)
        mean_rmses = grid.mean(axis=0)
        return mean_rmses.sort_values().round(3)


    _()
    return


@app.cell
def _(RandomForestRegressor, X_train, dv, pd, y_train):
    def _():
        # Question 5
        # We can extract feature importance information from tree-based models. 
        # At each step of the decision tree learning algorithm, it finds the best split. 
        # When doing it, we can calculate "gain" - the reduction in impurity before and after the split. 
        # This gain is quite useful in understanding what are the important features for tree-based models.
        # In Scikit-Learn, tree-based models contain this information in the
        # [`feature_importances_`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor.feature_importances_)
        # field. 
        # For this homework question, we'll find the most important feature:
        # * Train the model with these parameters:
        #   * `n_estimators=10`,
        #   * `max_depth=20`,
        #   * `random_state=1`,
        #   * `n_jobs=-1` (optional)
        # * Get the feature importance information from this model
        # What's the most important feature (among these 4)?
        rf = RandomForestRegressor(
            n_estimators=10,
            max_depth=20,
            random_state=1,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        importances = pd.Series(
            rf.feature_importances_,
            index=dv.get_feature_names_out(),
        )
        candidates = ["vehicle_weight", "horsepower", "acceleration", "engine_displacement"]
        return importances[candidates].sort_values(ascending=False)


    _()
    return


@app.cell
def _(X_train, X_val, dv, pd, y_train, y_val):
    # Question 6
    # Now let's train an XGBoost model! For this question, we'll tune the `eta` parameter:
    # * Install XGBoost
    # * Create DMatrix for train and validation
    # * Create a watchlist
    # * Train a model with these parameters for 100 rounds: [...]
    # Now change `eta` from `0.3` to `0.1`.
    # Which eta leads to the best RMSE score on the validation dataset?
    import xgboost as xgb


    features = list(dv.get_feature_names_out())
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=features)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=features)

    watchlist = [(dtrain, 'train'), (dval, 'val')]

    xgb_params = {
        # 'eta': 0.3, 
        'max_depth': 6,
        'min_child_weight': 1,
    
        'objective': 'reg:squarederror',
        'nthread': 8,
    
        'seed': 1,
        'verbosity': 1,
    }


    scores = {}
    for eta in [0.3, 0.1]:
        xgb_params["eta"] = eta
        results = {}
        model = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=100,
            evals=watchlist,
            evals_result=results,
            verbose_eval=False
        )
        scores[eta] = pd.Series(results["val"]["rmse"], name=f"eta={eta}")

    curves = pd.concat(scores.values(), axis=1)
    summary = pd.DataFrame({
        "final": curves.iloc[-1],
        "min": curves.min(),
    })
    summary


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
