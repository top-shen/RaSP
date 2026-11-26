"""Evaluation metrics: AUC and LogLoss of the recommendation probability."""

import torch
from sklearn.metrics import log_loss, roc_auc_score


def predict_probabilities(model, data, index, batch_size=16384):
    """Probabilities of the two classes (not recommended, recommended) for the ratings in index.
    Returns a numpy array of shape (len(index), 2)."""
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(index), batch_size):
            batch = index[start:start + batch_size]
            logits = model(data.users[batch], data.items[batch])
            probabilities.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(probabilities).numpy()


def compute_metrics(labels, probabilities):
    """labels: 0 = not recommended, 1 = recommended."""
    return {
        "auc": roc_auc_score(labels, probabilities[:, 1]),
        "logloss": log_loss(labels, probabilities, labels=[0, 1]),
    }


def evaluate(model, data, index):
    """AUC and LogLoss on part of the data (validation or test set)."""
    probabilities = predict_probabilities(model, data, index)
    labels = data.labels[index].cpu().numpy()
    return compute_metrics(labels, probabilities)
