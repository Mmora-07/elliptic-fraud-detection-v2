# Detección de fraude en tarjetas de crédito con autoencoders

Integrantes:
- Juan Andrés Henao Arias
- Mateo Sebastian Mora Restrepo
- Diego Carvajal González
- Yohan Valentin Sanchez Hernandez
  
Proyecto de la materia Aprendizaje Automático. La idea es encontrar compras fraudulentas
aprendiendo primero cómo se ve una compra normal.

## La idea

Los fraudes son muy pocos: 492 de 284.807 transacciones (0,17 %). Con tan pocos ejemplos, a un
modelo le resulta fácil ignorarlos. Por eso usamos un **autoencoder**: una red que comprime cada
compra y luego intenta reconstruirla.

1. Se entrena **solo con compras normales**, así aprende a reconstruirlas bien.
2. Cuando llega un fraude, que se ve distinto, la reconstrucción sale peor.
3. Si el error de reconstrucción supera un **umbral**, la compra se marca como sospechosa.

El error de una compra es el promedio de las diferencias al cuadrado entre la original y la reconstruida:

$$\text{error}(\mathbf{x}) = \frac{1}{d}\sum_{i=1}^{d}(x_i - \hat{x}_i)^2$$

## Los datos

Usamos [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB, en Kaggle).
Trae `Time`, `Amount`, las variables anónimas `V1` a `V28` y `Class` (1 = fraude).
Viene incluido en `data/raw/creditcard.csv.gz` (comprimido por tamaño; pandas lo lee sin descomprimirlo).
Los datos ya partidos y escalados están en `data/processed/`.

| Conjunto | Compras normales | Fraudes | Para qué sirve |
|---|---|---|---|
| Entrenamiento | 170.589 (60 %) | 0 | Entrenar el autoencoder |
| Validación | 56.863 (20 %) | 246 | Elegir el umbral |
| Prueba | 56.863 (20 %) | 246 | Medir el resultado final |

`Time` y `Amount` se escalan con `RobustScaler`, ajustado solo con el entrenamiento.

## El modelo

```
30 entradas -> 64 -> 32 -> 14 -> 32 -> 64 -> 30 salidas
               (encoder)        (decoder)
```

Las capas intermedias usan `BatchNorm1d`, `LeakyReLU(0.2)` y `Dropout(0.1)`. Se entrena 50 épocas
con Adam y la pérdida MSE.

## Resultados

El umbral se elige como el que da el mejor F1 en validación. Estos son los resultados en prueba,
comparados con dos modelos supervisados:

| Modelo | Precisión | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Autoencoder | 0,744 | **0,793** | 0,768 | 0,946 | 0,707 |
| Random Forest | **0,984** | 0,760 | **0,858** | 0,948 | 0,853 |
| Red neuronal | 0,954 | 0,764 | 0,849 | **0,973** | **0,875** |

**Cómo leerlos**

- El Random Forest y la red neuronal ganan en precisión, F1 y PR-AUC, pero **aprenden con ejemplos de fraude**
  (usan además los 246 fraudes de validación).
- Con tan pocos fraudes, la PR-AUC dice más que la ROC-AUC, que se ve alta aunque haya muchas falsas alarmas.

**Lo que el autoencoder hace mejor** (prueba, frente al Random Forest):

| | Autoencoder | Random Forest |
|---|---|---|
| Fraudes detectados (de 246) | **195** | 187 |
| Fraudes que solo detecta ese modelo | **12** | 4 |
| Falsas alarmas (de 56.863 compras normales) | 67 | **3** |
| Fraudes etiquetados usados al entrenar | **0** | 246 |
| Tamaño del modelo guardado | **51 KB** | 2,6 MB |

- **Detecta más fraudes.** En fraude, uno que se escapa suele costar más que una alerta de más, que solo hay que revisar.
- **No necesita fraudes etiquetados.** Solo aprende cómo es una compra normal. Los fraudes etiquetados son
  escasos, llegan tarde y cambian con el tiempo.
- **Puede marcar fraudes de un tipo nuevo**, porque busca compras que no se parecen a las normales, no
  patrones de fraudes ya vistos. Un fraude tiene en mediana un error de reconstrucción unas 100 veces mayor
  que una compra normal.
- **Para ser justos:** detecta más fraudes en parte porque su umbral acepta más falsas alarmas. Con el mismo
  número de falsas alarmas para los dos, el Random Forest detecta más.

### Búsqueda de hiperparámetros

| Configuración | PR-AUC validación | F1 prueba |
|---|---|---|
| Cuello 8, sin dropout | 0,419 | 0,542 |
| **Cuello 14, dropout 0,1** | **0,676** | **0,729** |
| Cuello 14, aprendizaje más lento | 0,660 | 0,713 |
| Cuello 20, sin dropout | 0,588 | 0,597 |

Cada configuración se entrenó 30 épocas, por eso las cifras son un poco menores que las del modelo final.

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/Scripts/activate    # en Linux o Mac: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Los cuadernos se ejecutan en orden:

1. `notebooks/01_eda_and_preprocessing.ipynb`: explora, parte, escala y guarda los datos.
2. `notebooks/02_autoencoder_training.ipynb`: entrena el modelo y lo guarda en `models/`.
3. `notebooks/03_evaluation_and_threshold.ipynb`: elige el umbral y evalúa en prueba.
4. `notebooks/04_inference_and_comparison.ipynb`: clasifica compras concretas con el autoencoder y un
   Random Forest, los compara y deja una celda para probar compras a mano.

Después se pueden correr los scripts:

```bash
python scripts/compare_models.py          # autoencoder frente a Random Forest y red neuronal
python scripts/hyperparameter_search.py   # prueba varias configuraciones
```

## Estructura

```
data/            datos originales (raw) y ya preparados (processed)
models/          pesos (no se suben) y resultados en JSON
notebooks/       los cuatro cuadernos, en orden
scripts/         comparación de modelos y búsqueda de hiperparámetros
src/config.py    rutas, semilla y parámetros
src/data.py      carga, partición y escalado
src/model.py     el autoencoder
src/train.py     entrenamiento
src/evaluate.py  errores, umbral y métricas
```
