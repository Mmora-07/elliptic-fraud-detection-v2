"""Modelo del proyecto: un autoencoder para detectar compras raras."""
import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """Red que comprime una compra y luego intenta reconstruirla.

    Se entrena solo con compras normales. Así aprende a reconstruirlas bien,
    y cuando le llega un fraude (que se ve distinto) la reconstrucción sale
    peor. Ese error de reconstrucción es lo que usamos para dar la alarma.
    """

    def __init__(self, input_dim: int = 30, bottleneck_dim: int = 14, dropout_rate: float = 0.1):
        super().__init__()

        # Encoder: va achicando la información hasta quedarse con lo esencial
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),   # estabiliza el entrenamiento
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),  # evita que memorice los datos

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),

            nn.Linear(32, bottleneck_dim),
            nn.LeakyReLU(0.2),
        )

        # Decoder: el camino inverso, vuelve a armar la compra original
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),

            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),

            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Comprime y reconstruye; devuelve la compra reconstruida."""
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve solo el resumen comprimido de la compra."""
        return self.encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Reconstruye una compra a partir de su resumen comprimido."""
        return self.decoder(latent)
