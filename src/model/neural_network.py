import torch
from torch import nn


class NeuralNetwork(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dims=(64, 32),
        dropout=0.2,
    ):
        super().__init__()

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(previous_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])

            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)

    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x))


    