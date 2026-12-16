"""Entrenamiento del autoencoder."""
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED, TrainConfig


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas para que cada corrida dé los mismos resultados."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(X: np.ndarray, batch_size: int, shuffle: bool = True) -> DataLoader:
    """Convierte el arreglo de numpy en lotes que el modelo puede leer."""
    tensor = torch.tensor(X, dtype=torch.float32)
    # El autoencoder se compara contra su propia entrada, por eso no hay etiquetas
    return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)


def train_model(model: nn.Module, train_loader: DataLoader, device: torch.device,
                cfg: TrainConfig = TrainConfig()) -> list:
    """Entrena el modelo y devuelve la pérdida promedio de cada época.

    La pérdida es el error cuadrático medio (MSE) entre la compra original y la
    reconstruida: mientras más baja, mejor reconstruye las compras normales.
    """
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.weight_decay)
    losses = []

    model.train()
    for epoch in range(cfg.epochs):
        total = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()              # borra los gradientes del lote anterior
            loss = criterion(model(batch), batch)
            loss.backward()                    # calcula cómo corregir los pesos
            optimizer.step()                   # aplica la corrección

            total += loss.item() * batch.size(0)

        epoch_loss = total / len(train_loader.dataset)
        losses.append(epoch_loss)
        print(f"Época {epoch + 1}/{cfg.epochs} - pérdida: {epoch_loss:.6f}")

    return losses
