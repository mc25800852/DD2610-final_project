"""Simple MLP model for tabular classification."""

import copy

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Multi-Layer Perceptron for tabular data."""

    def __init__(
        self,
        d_in: int,
        d_out: int = 2,
        n_blocks: int = 3,
        d_block: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_block if i else d_in, d_block),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            for i in range(n_blocks)
        ])
        self.output = nn.Linear(d_block, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.output(x)


def train_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 30,
    lr: float = 0.001,
    batch_size: int = 32,
    patience: int = 5,
    verbose: bool = True
) -> nn.Module:
    """Train model with early stopping on validation loss."""
    from torch.utils.data import DataLoader, TensorDataset

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: val_loss = {val_loss:.4f}")

    model.load_state_dict(best_state)
    return model
