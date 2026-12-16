"""Valores centrales del proyecto.

Aquí se juntan las rutas, la semilla y los ajustes del modelo para no tener
números repartidos por los cuadernos. Si queremos probar otra cosa, se cambia aquí.
"""
from dataclasses import dataclass
from pathlib import Path

# Carpeta raíz del proyecto (una arriba de src/)
BASE_DIR = Path(__file__).resolve().parents[1]
# Va comprimido porque el CSV completo es muy grande para GitHub; pandas lo lee igual
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv.gz"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

# Con la misma semilla los resultados se pueden repetir
SEED = 42


@dataclass
class ModelConfig:
    """Forma del autoencoder."""
    input_dim: int = 30        # V1..V28 + Time + Amount
    bottleneck_dim: int = 14   # tamaño del "resumen" comprimido de cada compra
    dropout_rate: float = 0.1  # fracción de neuronas que se apaga al entrenar


@dataclass
class TrainConfig:
    """Ajustes del entrenamiento."""
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 50


@dataclass
class SplitConfig:
    """Cómo se reparten los datos.

    Las compras normales se parten en 60 % entrenamiento, 20 % validación y 20 % prueba.
    Los fraudes no se usan para entrenar: se reparten mitad en validación y mitad en prueba.
    """
    normal_holdout: float = 0.4   # lo que no es entrenamiento (luego se divide en validación y prueba)
    fraud_val_share: float = 0.5  # parte de los fraudes que va a validación
