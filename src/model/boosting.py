"""Gradient boosting model (scikit-learn HistGradientBoostingClassifier)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

DEFAULT_PARAMS = dict(
    learning_rate=0.05, max_iter=200, max_depth=2, min_samples_leaf=50
)


def make_boosting(num_features, cat_features, class_weight="balanced", **params):
    """No imputation or scaling needed: the model handles NaN natively.

    Categorical features are encoded as integers (NaN kept as missing).
    early_stopping is off: its internal split is by day, not by participant.
    """
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", num_features),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                cat_features,
            ),
        ],
        verbose_feature_names_out=False,
    )
    clf = HistGradientBoostingClassifier(
        categorical_features=[False] * len(num_features) + [True] * len(cat_features),
        class_weight=class_weight,
        early_stopping=False,
        random_state=42,
        **{**DEFAULT_PARAMS, **params},
    )
    return Pipeline([("preprocess", preprocess), ("clf", clf)])
