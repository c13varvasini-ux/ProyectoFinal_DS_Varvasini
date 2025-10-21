# ProyectoFinal_DS_Varvasini
Proyecto final de análisis de datos con el dataset Titanic para CODER HOUSE

Proyecto Final - Análisis de Datos: Titanic
Autora: Caterina Varvasini
📘 Descripción
Este proyecto forma parte de la Parte III del trabajo final de la materia de Ciencia de Datos dictada por CODER HOUSE
El objetivo principal fue aplicar un método de selección de características (feature selection), entrenar un modelo de clasificación, evaluar su desempeño mediante métricas de validación y generar conclusiones a partir de los resultados obtenidos.
El dataset utilizado corresponde al famoso conjunto de datos del Titanic, incluido en la librería seaborn.
🧩 Objetivos
Reducir la dimensionalidad del dataset mediante SelectKBest.
Entrenar un modelo de clasificación con Random Forest.
Evaluar el modelo usando métricas de desempeño.
Visualizar la importancia de las variables seleccionadas.
Formular conclusiones basadas en los resultados.
⚙️ Tecnologías y librerías
Python 3
Pandas
Seaborn
Matplotlib
Scikit-learn (sklearn)
NumPy
📊 Proceso del análisis
1. Preparación de datos
Se cargó el dataset Titanic desde Seaborn.
Se eliminaron columnas con valores faltantes (deck, embark_town, alive).
Se codificaron variables categóricas con LabelEncoder.
Se estandarizaron las variables numéricas con StandardScaler.
2. Selección de características
Se aplicó el método SelectKBest (f_classif) para elegir las 5 variables más relevantes.
3. Modelo
Se entrenó un modelo de Random Forest Classifier.
Se dividieron los datos en 70% entrenamiento y 30% prueba.
4. Evaluación
Se calcularon las métricas:
Accuracy
Precision
Recall
F1-score
Se graficó la importancia de las variables.
📈 Resultados
El modelo alcanzó un rendimiento equilibrado entre precisión y recall, identificando correctamente gran parte de los casos de supervivencia.
Las variables más influyentes resultaron ser: sexo, clase, y edad del pasajero.
💡 Conclusiones
La selección de características ayudó a reducir la complejidad del modelo sin perder rendimiento.
El modelo Random Forest mostró buena capacidad de predicción.
Podría mejorarse ajustando hiperparámetros o probando otros modelos (SVM, Regresión Logística).
🗂️ Archivos del repositorio
ProyectoParteIII_Varvasini.ipynb → Notebook principal con el análisis completo.
README.md → Descripción y guía del proyecto.
👩‍💻 Cómo ejecutar
Cloná el repositorio:
git clone https://github.com/tuusuario/ProyectoFinal_DS_Varvasini.git
Abrí el notebook en Jupyter o Google Colab.
Ejecutá las celdas paso a paso.
