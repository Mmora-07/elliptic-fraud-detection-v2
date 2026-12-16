"""Búsqueda de hiperparámetros: entrena varias configuraciones y compara resultados.

Uso (desde la raíz del proyecto):  python scripts/hyperparameter_search.py
Necesita haber corrido antes el cuaderno 01 (datos en data/processed/).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

# Permite importar src/ aunque el script se ejecute desde otra carpeta
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR, PROCESSED_DIR, ModelConfig, TrainConfig
from src.evaluate import compute_metrics, find_best_threshold, reconstruction_errors
from src.model import Autoencoder
from src.train import make_loader, set_seed, train_model

# Cada configuración cambia algo distinto: tamaño del cuello, dropout o velocidad de aprendizaje
CONFIGS = [
    {"name": "cuello8_sin_dropout", "lr": 1e-3, "epochs": 30, "bottleneck_dim": 8, "dropout_rate": 0.0},
    {"name": "cuello14_dropout01", "lr": 1e-3, "epochs": 30, "bottleneck_dim": 14, "dropout_rate": 0.1},
    {"name": "cuello14_lr_bajo", "lr": 5e-4, "epochs": 30, "bottleneck_dim": 14, "dropout_rate": 0.1},
    {"name": "cuello20_sin_dropout", "lr": 1e-3, "epochs": 30, "bottleneck_dim": 20, "dropout_rate": 0.0},
]


def run_config(cfg: dict, data: dict, device: torch.device):
    """Entrena una configuración y la evalúa. Devuelve el resumen y el modelo."""
    set_seed()  # misma semilla para que la comparación sea justa
    model = Autoencoder(data["X_train"].shape[1], cfg["bottleneck_dim"], cfg["dropout_rate"])
    train_cfg = TrainConfig(learning_rate=cfg["lr"], epochs=cfg["epochs"])
    losses = train_model(model, make_loader(data["X_train"], train_cfg.batch_size), device, train_cfg)

    model.eval()
    val_errors = reconstruction_errors(model, data["X_val"], device)
    test_errors = reconstruction_errors(model, data["X_test"], device)

    # El umbral se elige en validación y se aplica a prueba
    threshold = find_best_threshold(data["y_val"], val_errors)
    metrics = compute_metrics(data["y_test"], test_errors, threshold)
    metrics["confusion_matrix"] = metrics["confusion_matrix"].tolist()  # para poder guardarlo en JSON

    summary = {
        "config": cfg,
        "final_train_loss": losses[-1],
        "val_pr_auc": float(average_precision_score(data["y_val"], val_errors)),
        "test_metrics": {k: (float(v) if not isinstance(v, list) else v) for k, v in metrics.items()},
    }
    return summary, model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {
        "X_train": np.load(PROCESSED_DIR / "X_train_licit.npy"),
        "X_val": np.load(PROCESSED_DIR / "X_val.npy"),
        "y_val": np.load(PROCESSED_DIR / "y_val.npy"),
        "X_test": np.load(PROCESSED_DIR / "X_test.npy"),
        "y_test": np.load(PROCESSED_DIR / "y_test.npy"),
    }

    results, best, best_model = [], None, None
    for cfg in CONFIGS:
        print(f"\n=== {cfg['name']} ===")
        summary, model = run_config(cfg, data, device)
        results.append(summary)
        print(f"PR-AUC validación: {summary['val_pr_auc']:.4f} - F1 prueba: {summary['test_metrics']['f1']:.4f}")

        # La mejor configuración se elige con validación, no con prueba
        if best is None or summary["val_pr_auc"] > best["val_pr_auc"]:
            best, best_model = summary, model

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": best_model.state_dict(),
        "input_dim": data["X_train"].shape[1],
        "bottleneck_dim": best["config"]["bottleneck_dim"],
        "dropout_rate": best["config"]["dropout_rate"],
    }, MODELS_DIR / "best_autoencoder_hparam_search.pth")

    with open(MODELS_DIR / "hyperparameter_search_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nMejor configuración: {best['config']['name']} (PR-AUC validación {best['val_pr_auc']:.4f})")


if __name__ == "__main__":
    main()
