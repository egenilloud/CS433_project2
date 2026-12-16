"""Based on notebook 08_neuralnetwork.ipynb."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, fbeta_score, precision_score, recall_score, roc_auc_score,
)

from src.data.build_features import add_expected, population_mean
from src.model.logistic import make_logistic_model
from src.model.neural_network import NeuralNetwork


CONFIGS = {
    "MLP baseline": dict(hidden_dims=(64, 32), dropout=0.2, learning_rate=0.001),
    "Higher dropout": dict(hidden_dims=(64, 32), dropout=0.5, learning_rate=0.001),
    "Smaller MLP": dict(hidden_dims=(32, 16), dropout=0.2, learning_rate=0.001),
    "Combined model": dict(hidden_dims=(32, 16), dropout=0.5, learning_rate=0.0005),
}


def to_tensor(x):
    if hasattr(x, "toarray"):
        x = x.toarray()
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def prepare_split(df_model, X, y, train, valid, num_features, cat_features):
    """Fit all population and preprocessing statistics on the training rows."""
    mean = population_mean(df_model.iloc[train])
    prep = make_logistic_model(num_features, cat_features).named_steps["preprocess"]
    train_x = prep.fit_transform(add_expected(X.iloc[train].copy(), mean))
    valid_x = prep.transform(add_expected(X.iloc[valid].copy(), mean))
    return (to_tensor(train_x), to_tensor(y.iloc[train]).flatten(),
            to_tensor(valid_x), to_tensor(y.iloc[valid]).flatten(), prep, mean)


@torch.no_grad()
def predict_scores(model, X):
    """Return sigmoid scores for preprocessed features."""
    model.eval()
    device = next(model.parameters()).device
    return model(X.to(device)).flatten().sigmoid().cpu().numpy()


def train_mlp(X, y, *, hidden_dims, dropout, learning_rate, seed,
              validation=None, epochs=50, batch_size=64, weight_decay=0., device=None):
    """Use the best validation AP checkpoint, or the last epoch for a fixed refit."""
    if epochs < 1 or y.unique().numel() != 2:
        raise ValueError("Training requires positive epochs and both binary classes.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = NeuralNetwork(input_dim=X.shape[1], hidden_dims=hidden_dims,
                          dropout=dropout).to(device)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    weight = (len(y) - y.sum()) / y.sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    history = []
    best_ap = -np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb.to(device)).flatten(), yb.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        row = dict(epoch=epoch, train_loss=total / len(y))
        if validation is not None:
            xv, yv = validation
            model.eval()
            with torch.no_grad():
                logits = model(xv.to(device)).flatten()
                row["val_loss"] = loss_fn(logits, yv.to(device)).item()
                scores = logits.sigmoid().cpu().numpy()
            row["val_ap"] = average_precision_score(yv.numpy(), scores)
            if row["val_ap"] > best_ap:
                best_ap = row["val_ap"]
                best_state = deepcopy(model.state_dict())
        history.append(row)
    if validation is not None:
        model.load_state_dict(best_state)
    return model.eval(), pd.DataFrame(history)

