"""Compara el autoencoder con otros modelos sobre el mismo conjunto de prueba.

Uso (desde la raíz del proyecto):  python scripts/compare_models.py
Necesita haber corrido antes los cuadernos 01 y 02.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

# Permite importar src/ aunque el script se ejecute desde otra carpeta
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR, PROCESSED_DIR, SEED
from src.evaluate import compute_metrics, find_best_threshold, load_model, reconstruction_errors


def score_predictions(y_true, y_pred, scores) -> dict:
    """Métricas de un modelo a partir de sus predicciones (0/1) y sus puntajes de fraude."""
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


def evaluate_autoencoder(data: dict, device: torch.device) -> dict:
    """Autoencoder ya entrenado: umbral elegido en validación, resultado en prueba."""
    model = load_model(MODELS_DIR / "autoencoder_creditcard.pth", device)
    val_errors = reconstruction_errors(model, data["X_val"], device)
    test_errors = reconstruction_errors(model, data["X_test"], device)
    threshold = find_best_threshold(data["y_val"], val_errors)
    metrics = compute_metrics(data["y_test"], test_errors, threshold)
    return {k: float(metrics[k]) for k in ["precision", "recall", "f1", "roc_auc", "pr_auc"]}


def supervised_training_set(data: dict):
    """Datos para los modelos supervisados, que necesitan ejemplos de fraude.

    Como el entrenamiento del autoencoder no tiene fraudes, se juntan las compras
    normales de entrenamiento con los datos de validación (que sí traen fraudes).
    Es una ventaja que el autoencoder no tiene.
    """
    X = np.vstack([data["X_train"], data["X_val"]])
    y = np.concatenate([np.zeros(len(data["X_train"]), dtype=int), data["y_val"]])
    return X, y


def evaluate_supervised(model, data: dict) -> dict:
    """Entrena un clasificador de sklearn y lo evalúa en prueba (fraude si la probabilidad pasa 0.5)."""
    X, y = supervised_training_set(data)
    model.fit(X, y)
    scores = model.predict_proba(data["X_test"])[:, 1]
    return score_predictions(data["y_test"], (scores > 0.5).astype(int), scores)


def build_random_forest() -> RandomForestClassifier:
    """Random Forest sin entrenar, con los ajustes usados en la comparación."""
    # class_weight compensa que los fraudes son poquísimos
    return RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED)


def evaluate_random_forest(data: dict) -> dict:
    """Random Forest: muchos árboles de decisión que votan."""
    return evaluate_supervised(build_random_forest(), data)


def evaluate_neural_network(data: dict) -> dict:
    """Red neuronal normal (sin estructura de autoencoder): recibe la compra y dice si es fraude."""
    network = MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=256, max_iter=30,
                            early_stopping=True, random_state=SEED)
    return evaluate_supervised(network, data)


def print_table(results: dict) -> None:
    """Muestra los resultados en una tabla de texto."""
    print(f"\n{'Modelo':<22}{'Precisión':>10}{'Recall':>10}{'F1':>10}{'ROC-AUC':>10}{'PR-AUC':>10}")
    for name, m in results.items():
        print(f"{name:<22}{m['precision']:>10.3f}{m['recall']:>10.3f}{m['f1']:>10.3f}"
              f"{m['roc_auc']:>10.3f}{m['pr_auc']:>10.3f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {
        "X_train": np.load(PROCESSED_DIR / "X_train_licit.npy"),
        "X_val": np.load(PROCESSED_DIR / "X_val.npy"),
        "y_val": np.load(PROCESSED_DIR / "y_val.npy"),
        "X_test": np.load(PROCESSED_DIR / "X_test.npy"),
        "y_test": np.load(PROCESSED_DIR / "y_test.npy"),
    }

    results = {
        "Autoencoder": evaluate_autoencoder(data, device),
        "Random Forest": evaluate_random_forest(data),
        "Red neuronal": evaluate_neural_network(data),
    }
    print_table(results)

    # Se guardan para poder citarlos en el README
    with open(MODELS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
