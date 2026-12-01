"""PyTorch training and inference for the Titanic multilayer perceptron."""

import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from preprocessing import build_preprocessing_steps
from submissions import save_submission


def DL_prepare(version, X_train):
    """Fit the preprocessor on training passengers and return their features."""
    preprocessor = make_pipeline(*build_preprocessing_steps(version, scale=True))
    X_train_prepared = preprocessor.fit_transform(X_train)
    return X_train_prepared, preprocessor


def get_loaders(X, y=None, batch_size=None, shuffle=False):
    """Batch numeric features and optional integer class labels."""
    features = torch.as_tensor(np.asarray(X), dtype=torch.float32)

    if y is None:
        dataset = TensorDataset(features)
        default_batch_size = Config.TEST_BATCH_SIZE
    else:
        labels = torch.as_tensor(np.asarray(y), dtype=torch.long)
        dataset = TensorDataset(features, labels)
        default_batch_size = Config.TRAIN_BATCH_SIZE

    if batch_size is None:
        batch_size = default_batch_size
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(loader, model):
    """Return classification accuracy across all passengers in a labeled loader."""
    model.eval()
    correct_count = passenger_count = 0

    with torch.no_grad():
        for batch in loader:
            if len(batch) != 2:
                raise ValueError("evaluate() requires a DataLoader with features and labels")
            features, labels = batch
            predictions = model(features).argmax(dim=1)
            correct_count += (predictions == labels).sum().item()
            passenger_count += labels.numel()

    if passenger_count == 0:
        raise ValueError("Cannot evaluate an empty DataLoader")

    return correct_count / passenger_count


def predict(loader, model):
    """Return predicted class labels in the order yielded by the loader."""
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in loader:
            if len(batch) != 1:
                raise ValueError("predict() requires a DataLoader with features only")
            (features,) = batch
            predictions.extend(model(features).argmax(dim=1).cpu().numpy())

    return np.asarray(predictions, dtype=int)


def build_model(input_dim):
    """Build the MLP, which outputs one logit per survival class."""
    return nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Dropout(p=0.1),
        nn.Linear(32, 8),
        nn.ReLU(),
        nn.Linear(8, 4),
        nn.Tanh(),
        nn.Linear(4, 2),
    )


def train(X_train, y_train, version="baseline", n_epochs=None, scheduler_t_max=None):
    """Train an MLP and return it with the preprocessor fitted on its training data."""
    seed = Config.RANDOM_STATE
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if n_epochs is None:
        n_epochs = Config.N_EPOCHS
    if scheduler_t_max is None:
        # Keep the default schedule length when running a shorter experiment.
        scheduler_t_max = Config.N_EPOCHS
    if n_epochs < 1 or scheduler_t_max < 1:
        raise ValueError("n_epochs and scheduler_t_max must be positive")

    X_train_prepared, preprocessor = DL_prepare(version=version, X_train=X_train)
    train_loader = get_loaders(
        X_train_prepared,
        y_train,
        batch_size=Config.TRAIN_BATCH_SIZE,
        shuffle=Config.SHUFFLE,
    )

    model = build_model(input_dim=X_train_prepared.shape[1])
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=Config.LR,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=scheduler_t_max,
        eta_min=1e-5,
    )

    for _ in range(n_epochs):
        model.train()
        for features, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

        scheduler.step()

    return model, preprocessor


def make_submission(
    model,
    preprocessor,
    X_test,
    test_ids,
    filename="submission_dl.csv",
):
    """Predict survival in test row order and save a competition submission."""
    test_ids = np.asarray(test_ids)
    if len(X_test) != len(test_ids):
        raise ValueError("X_test and test_ids must have the same number of rows")

    X_test_prepared = preprocessor.transform(X_test)
    test_loader = get_loaders(X_test_prepared)
    predictions = predict(test_loader, model)
    submission, _ = save_submission(test_ids, predictions, filename)
    return submission
