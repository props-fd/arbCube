"""Shared nonlinear readout for pooled action-conditioned graph messages."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

RESULTS = Path(__file__).resolve().parent / "results"
BUDGETS = (32, 256, 1024)
SEEDS = (11, 29, 47)
TITLE = {
    "transfer": "Three-Dimensional Pretrained and Fine-Tuned Graph Neural Network",
    "scratch": "Four-Dimensional Trained-from-Scratch Graph Neural Network",
}


class ActionScorer(nn.Module):
    """The same 24 hidden units score each action, irrespective of puzzle shape."""

    def __init__(self, n_features):
        super().__init__()
        self.first = nn.Linear(n_features, 24)
        self.last = nn.Linear(24, 1, bias=False)

    def forward(self, features):
        return self.last(torch.tanh(self.first(features))).squeeze(-1)


def checkpoint(size, budget, seed, method):
    return RESULTS / f"side{size}_{method}_n{budget}_seed{seed}.npz"


def save(model, path):
    np.savez(path, w1=model.first.weight.detach().numpy().T,
             b1=model.first.bias.detach().numpy(), w2=model.last.weight.detach().numpy()[0])


def load_weights(size, budget, seed, method):
    with np.load(checkpoint(size, budget, seed, method)) as f:
        return {k: f[k] for k in f.files}


def score(features, weights):
    """Return logits for all actions of one state or a batch of states."""
    return np.tanh(features @ weights["w1"] + weights["b1"]) @ weights["w2"]
