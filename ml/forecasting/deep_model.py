"""PyTorch N-HiTS-inspired residual MLP deep demand forecaster (§6 F-009, §13.1, §14 PRD)."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.forecasting.features import FEATURE_COLUMNS, TARGET_COLUMN


class NHiTSResidualBlock(nn.Module):
    """Residual MLP block producing a backcast update and partial forecast contribution."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.backcast_head = nn.Linear(hidden_dim, in_dim)
        self.forecast_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        backcast = self.backcast_head(h)
        forecast = self.forecast_head(h)
        return x - backcast, forecast


class DeepDemandNet(nn.Module):
    """Stacked residual block network for hourly zone-level demand forecasting."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 64,
        num_blocks: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                NHiTSResidualBlock(num_features, hidden_dim, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.skip_linear = nn.Linear(num_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        total_forecast = self.skip_linear(x)
        for block in self.blocks:
            residual, partial = block(residual)
            total_forecast = total_forecast + partial
        return total_forecast.squeeze(-1)


class PyTorchDemandForecaster:
    """Drop-in PyTorch forecaster implementing the same fit/predict API as DemandForecaster."""

    model_name = "PyTorch Deep Forecaster (N-HiTS Residual MLP)"

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        num_blocks: int = 2,
        epochs: int = 45,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.random_state = random_state

        self.device = torch.device("cpu")
        self.net: DeepDemandNet | None = None
        self._x_mean: np.ndarray | None = None
        self._x_std: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self.is_fitted = False

    def _extract_features(self, df: pl.DataFrame) -> np.ndarray:
        mat = (
            df.select([pl.col(c).cast(pl.Float64).fill_null(0.0) for c in FEATURE_COLUMNS])
            .to_numpy()
            .astype(np.float32)
        )
        return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, train_df: pl.DataFrame) -> PyTorchDemandForecaster:
        """Fit the PyTorch residual network strictly on causal training rows."""
        clean_train = train_df.filter(
            pl.col("lag_168h").is_not_null() & pl.col(TARGET_COLUMN).is_not_null()
        )
        if clean_train.height < 10:
            clean_train = train_df.filter(
                pl.col("lag_24h").is_not_null() & pl.col(TARGET_COLUMN).is_not_null()
            )
        if clean_train.height == 0:
            raise ValueError("No valid training rows available for PyTorchDemandForecaster.")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        x_raw = self._extract_features(clean_train)
        y_raw = clean_train[TARGET_COLUMN].to_numpy().astype(np.float32)

        # Standardize features & target strictly on training fold (zero leakage)
        self._x_mean = x_raw.mean(axis=0)
        self._x_std = np.where(x_raw.std(axis=0) > 1e-6, x_raw.std(axis=0), 1.0)
        x_norm = (x_raw - self._x_mean) / self._x_std

        self._y_mean = float(y_raw.mean())
        self._y_std = float(y_raw.std()) if float(y_raw.std()) > 1e-6 else 1.0
        y_norm = (y_raw - self._y_mean) / self._y_std

        self.net = DeepDemandNet(
            num_features=x_norm.shape[1],
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
        ).to(self.device)

        dataset = TensorDataset(
            torch.from_numpy(x_norm),
            torch.from_numpy(y_norm),
        )
        loader = DataLoader(
            dataset,
            batch_size=min(self.batch_size, len(dataset)),
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        loss_fn = nn.SmoothL1Loss(beta=0.5)

        self.net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                preds = self.net(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        """Predict non-negative hourly pickup counts for each row in df."""
        if not self.is_fitted or self.net is None or self._x_mean is None or self._x_std is None:
            raise RuntimeError("PyTorchDemandForecaster must be fitted before calling predict().")

        x_raw = self._extract_features(df)
        x_norm = (x_raw - self._x_mean) / self._x_std

        self.net.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(x_norm).to(self.device)
            preds_norm = self.net(tensor_x).cpu().numpy()

        preds = preds_norm * self._y_std + self._y_mean
        return np.clip(preds.astype(np.float64), 0.0, None)
