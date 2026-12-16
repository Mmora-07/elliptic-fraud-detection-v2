"""Carga, escalado y partición de los datos de tarjetas de crédito."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import RAW_DATA_PATH, SEED, SplitConfig


def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Lee el CSV original con las 284.807 transacciones."""
    return pd.read_csv(path)


def split_data(df: pd.DataFrame, cfg: SplitConfig = SplitConfig()):
    """Reparte las transacciones en entrenamiento, validación y prueba.

    El autoencoder solo debe ver compras normales al entrenar, por eso el
    conjunto de entrenamiento no tiene ningún fraude. Los fraudes se guardan
    para validar (elegir el umbral) y para probar (medir el resultado final).
    """
    normal = df[df["Class"] == 0]
    fraud = df[df["Class"] == 1]

    # Normales: entrenamiento y un resto que se parte en validación y prueba
    train, holdout = train_test_split(normal, test_size=cfg.normal_holdout, random_state=SEED)
    normal_val, normal_test = train_test_split(holdout, test_size=0.5, random_state=SEED)

    # Fraudes: mitad para validación y mitad para prueba
    fraud_val, fraud_test = train_test_split(fraud, test_size=1 - cfg.fraud_val_share, random_state=SEED)

    # Se mezclan normales y fraudes para que no queden ordenados por clase
    val = pd.concat([normal_val, fraud_val]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    test = pd.concat([normal_test, fraud_test]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    return train.reset_index(drop=True), val, test


def scale_features(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Escala Time y Amount, que son las dos columnas con números muy distintos al resto.

    Se usa RobustScaler porque Amount tiene valores muy grandes y casi no le
    afectan los extremos. El escalador se ajusta solo con entrenamiento para no
    "espiar" validación ni prueba.
    """
    scaler_amount = RobustScaler().fit(train[["Amount"]])
    scaler_time = RobustScaler().fit(train[["Time"]])

    def apply(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["scaled_amount"] = scaler_amount.transform(out[["Amount"]])
        out["scaled_time"] = scaler_time.transform(out[["Time"]])
        return out.drop(columns=["Amount", "Time"])

    return apply(train), apply(val), apply(test), (scaler_amount, scaler_time)


def to_arrays(df: pd.DataFrame):
    """Separa las 30 columnas de entrada (X) de la etiqueta (y: 1 = fraude)."""
    X = df.drop(columns=["Class"]).values.astype("float32")
    y = df["Class"].values
    return X, y


def prepare_data(path=RAW_DATA_PATH):
    """Hace todo el proceso: cargar, partir y escalar. Devuelve los arrays listos."""
    df = load_raw_data(path)
    train, val, test = split_data(df)
    train, val, test, scalers = scale_features(train, val, test)
    X_train, _ = to_arrays(train)  # solo normales, la etiqueta no se necesita
    X_val, y_val = to_arrays(val)
    X_test, y_test = to_arrays(test)
    return X_train, X_val, y_val, X_test, y_test, scalers
