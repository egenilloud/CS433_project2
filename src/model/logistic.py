"""Logistic regression model (scikit-learn pipeline)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_logistic_model(num_features, cat_features, C=1.0, class_weight="balanced"):
    """Impute + scale numeric features, one-hot encode categorical ones."""
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_features,
            ),
        ]
    )
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=1000)
    return Pipeline([("preprocess", preprocess), ("clf", clf)])
