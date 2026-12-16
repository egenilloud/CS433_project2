"""Logistic regression (04_logistic_regression.ipynb)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_logistic_model(
    num_features,
    cat_features,
    C=1.0,
    class_weight="balanced",
    max_iter=1000,
    num_impute="median",
):
    """sklearn pipeline: imputation + scaling / one-hot -> logistic regression."""
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy=num_impute)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(num_features),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(cat_features),
            ),
        ]
    )
    clf = LogisticRegression(class_weight=class_weight, C=C, max_iter=max_iter)
    return Pipeline([("preprocess", preprocess), ("clf", clf)])
