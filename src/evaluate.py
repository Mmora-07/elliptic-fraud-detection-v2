"""Evaluación del autoencoder: errores de reconstrucción, umbral y métricas."""
import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from src.model import Autoencoder


def load_model(path, device: torch.device) -> Autoencoder:
    """Reconstruye el autoencoder con la configuración y los pesos guardados al entrenar."""
    checkpoint = torch.load(path, map_location=device)
    model = Autoencoder(checkpoint["input_dim"], checkpoint["bottleneck_dim"],
                        checkpoint["dropout_rate"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()  # eval() apaga el dropout y fija BatchNorm


def reconstruction_errors(model: Autoencoder, X: np.ndarray, device: torch.device,
                          batch_size: int = 4096) -> np.ndarray:
    """Calcula el error de reconstrucción (MSE) de cada compra.

    Un error alto significa que el modelo no logró reconstruir la compra, o sea
    que se parece poco a lo que vio al entrenar: es sospechosa.
    """
    errors = []
    with torch.no_grad():  # no se entrena, solo se mide
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start:start + batch_size], dtype=torch.float32).to(device)
            error = ((model(batch) - batch) ** 2).mean(dim=1)  # promedio por compra
            errors.append(error.cpu().numpy())
    return np.concatenate(errors)


def find_best_threshold(y_true: np.ndarray, errors: np.ndarray) -> float:
    """Busca el umbral de error que da el mejor F1.

    Se usa solo con validación; la prueba se reserva para medir el resultado final.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, errors)
    # precision y recall traen un valor extra al final que no tiene umbral
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[np.argmax(f1)])


def compute_metrics(y_true: np.ndarray, errors: np.ndarray, threshold: float) -> dict:
    """Métricas de detección: una compra es fraude si su error supera el umbral."""
    y_pred = (errors > threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, errors),
        "pr_auc": average_precision_score(y_true, errors),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
