# Proyecto Final Parte III - Caterina Varvasini
# -------------------------------------------------
# Dataset: Titanic (Seaborn)
# Objetivo: Clasificar la supervivencia usando métodos de selección de características y modelos de clasificación.

# --- 1. Importación de librerías ---
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import numpy as np

# --- 2. Cargar y preparar el dataset ---
titanic = sns.load_dataset('titanic')

# Eliminar columnas con muchos valores faltantes o irrelevantes
titanic = titanic.drop(['deck', 'embark_town', 'alive'], axis=1)

# Eliminar filas con valores nulos
titanic = titanic.dropna()

# Codificar variables categóricas
label = LabelEncoder()
for col in titanic.select_dtypes(include=['object', 'category']).columns:
    titanic[col] = label.fit_transform(titanic[col])

# Variables predictoras (X) y variable objetivo (y)
X = titanic.drop('survived', axis=1)
y = titanic['survived']

# Estandarización de variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 3. Selección de características ---
selector = SelectKBest(score_func=f_classif, k=5)
X_new = selector.fit_transform(X_scaled, y)
selected_features = X.columns[selector.get_support()]
print('Características seleccionadas:', list(selected_features))

# --- 4. División en entrenamiento y prueba ---
X_train, X_test, y_train, y_test = train_test_split(X_new, y, test_size=0.3, random_state=42)

# --- 5. Entrenamiento del modelo ---
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# --- 6. Predicciones ---
y_pred = model.predict(X_test)

# --- 7. Métricas de evaluación ---
print('\n--- Métricas de Evaluación ---')
print('Accuracy:', accuracy_score(y_test, y_pred))
print('Precision:', precision_score(y_test, y_pred))
print('Recall:', recall_score(y_test, y_pred))
print('F1-score:', f1_score(y_test, y_pred))

print('\n--- Matriz de Confusión ---')
print(confusion_matrix(y_test, y_pred))

print('\n--- Reporte de Clasificación ---')
print(classification_report(y_test, y_pred))

# --- 8. Importancia de características ---
importances = model.feature_importances_
plt.barh(selected_features, importances)
plt.xlabel('Importancia')
plt.title('Importancia de las características seleccionadas')
plt.show()

# --- 9. Conclusiones ---
print('\nConclusiones:')
print('1. Se seleccionaron las variables más relevantes para predecir la supervivencia en el Titanic.')
print('2. El modelo Random Forest muestra un rendimiento equilibrado en precisión y recall.')
print('3. Las variables con mayor importancia suelen estar relacionadas con el sexo, la clase y la edad del pasajero.')
print('4. Se podría mejorar el modelo ajustando hiperparámetros o probando otros algoritmos (como regresión logística o SVM).')
