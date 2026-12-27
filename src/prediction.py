# AI use: written by Claude (Anthropic), 9 Dec 2026.
# My request: leave-one-out prediction models for RQ4.
# Details: docs/AI_USE.txt.
"""Functions I reuse in my prediction notebook (07)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Ridge penalties I try. The penalty is chosen inside each training set
# (RidgeCV), never on the country that is being predicted.
RIDGE_ALPHAS = np.logspace(-3, 3, 13)


def ridge_model():
    """Ridge regression on standardised predictors."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))


def loo_predict(model, X, y):
    """Leave-one-out predictions: each country is predicted by a model
    fitted on the other 35 countries."""
    return cross_val_predict(model, X, y, cv=LeaveOneOut())


def loo_statistic(values, statistic='mean'):
    """For each country, the mean (or median) of the other countries."""
    result = []
    for country in values.index:
        others = values.drop(country)
        if statistic == 'mean':
            result.append(others.mean())
        else:
            result.append(others.median())
    return np.array(result)


def scores(actual, predicted):
    """Error measures, computed on all out-of-sample predictions together."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    error = actual - predicted
    total = ((actual - actual.mean()) ** 2).sum()
    # A constant prediction has no ranking, so Spearman is not defined.
    if np.ptp(predicted) == 0:
        spearman = np.nan
    else:
        rank_actual = pd.Series(actual).rank()
        spearman = rank_actual.corr(pd.Series(predicted).rank())
    return {
        'MAE': np.abs(error).mean(),
        'RMSE': np.sqrt((error ** 2).mean()),
        'R2_out_of_sample': 1 - (error ** 2).sum() / total,
        'median_AE': np.median(np.abs(error)),
        'spearman': spearman,
    }


def vif(X):
    """Variance inflation factor of each predictor."""
    values = {}
    for column in X.columns:
        others = X.drop(columns=column)
        r2 = LinearRegression().fit(others, X[column]).score(others,
                                                             X[column])
        values[column] = 1 / (1 - r2)
    return pd.Series(values, name='VIF')


def influence(X, y):
    """Leverage and Cook's distance of each country in an OLS fit."""
    X1 = np.column_stack([np.ones(len(X)), np.asarray(X)])
    y = np.asarray(y)
    hat = X1 @ np.linalg.pinv(X1.T @ X1) @ X1.T
    leverage = np.diag(hat)
    residual = y - hat @ y
    p = X1.shape[1]
    mse = (residual ** 2).sum() / (len(y) - p)
    cooks = residual ** 2 / (p * mse) * leverage / (1 - leverage) ** 2
    return pd.DataFrame({'leverage': leverage, 'cooks_distance': cooks},
                        index=X.index)
