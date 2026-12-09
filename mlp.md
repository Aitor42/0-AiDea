MLP (Multi-Layer Perceptron) — Apuntes para la defensa
1. ¿Qué es el MLP?
El MLP (Multi-Layer Perceptron) es una red neuronal feedforward, es decir, la información avanza desde la capa de entrada hasta la capa de salida.
En nuestro proyecto se utiliza para clasificar pares de frases en tres categorías de NLI:
- Entailment: la hipótesis se deduce de la premisa.
- Neutral: la premisa no permite confirmar ni contradecir la hipótesis.
- Contradiction: la hipótesis contradice la premisa.
El MLP recibe como entrada las representaciones vectoriales de las dos frases y aprende a identificar patrones que ayudan a distinguir estas tres clases.
2. Arquitectura del MLP en nuestro proyecto
En el notebook configuramos el MLP con:
MLP_PARAMS = {
    "hidden_layer_sizes": (256,),
    "alpha": 0.0003,
    "batch_size": 256,
    "max_iter": 200,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 10,
}
La arquitectura tiene tres capas:
1. Capa de entrada: recibe un vector de 3.072 características.
2. Capa oculta: contiene 256 neuronas.
3. Capa de salida: contiene 3 neuronas, una por cada clase de NLI.
Es importante entender que hidden_layer_sizes=(256,) significa que tenemos una única capa oculta con 256 neuronas.
Aunque solo haya una capa oculta, sigue siendo una red neuronal y utiliza backpropagation para aprender.
3. ¿Qué recibe el MLP como entrada?
Antes de llegar al MLP, cada frase se transforma en un embedding de 768 dimensiones utilizando el modelo:
sentence-transformers/nli-mpnet-base-v2
A partir de los embeddings de la premisa y de la hipótesis construimos cuatro bloques de características:
- Embedding de la premisa: 768 dimensiones.
- Embedding de la hipótesis: 768 dimensiones.
- Diferencia absoluta entre ambos embeddings: 768 dimensiones.
- Producto elemento a elemento entre ambos embeddings: 768 dimensiones.
Por tanto:
768 × 4 = 3.072 características de entrada.
El MLP trabaja con estas características para aprender relaciones entre la premisa y la hipótesis.
4. Funciones de activación
Las funciones de activación permiten introducir no linealidad en la red, haciendo posible que aprenda relaciones más complejas que una simple combinación lineal.
En nuestro MLP:
- Capa oculta: ReLU. Es la función de activación predeterminada de MLPClassifier en Scikit-learn.
- Capa de salida: Softmax. En clasificación multiclase, transforma las salidas en probabilidades para las tres categorías.
La función ReLU se define como:
$$
f(x)=\max(0,x)
$$
Esto significa que:
- Si la entrada es negativa o cero, devuelve 0.
- Si la entrada es positiva, devuelve el mismo valor.
Softmax convierte los valores de salida en probabilidades que suman 1. Por ejemplo:
- Entailment: 0.70
- Neutral: 0.20
- Contradiction: 0.10
El modelo elegiría entailment porque tiene la probabilidad más alta.
5. ¿Cómo aprende el MLP? Forward propagation y backpropagation
El entrenamiento se puede dividir en dos procesos principales.
A. Forward propagation (propagación hacia delante)
La información avanza desde la entrada hasta la salida.
Primero, las características de entrada se multiplican por los pesos de la primera capa y se suma el sesgo:
$$
z^{(1)}=W^{(1)}x+b^{(1)}
$$
Después se aplica ReLU:
$$
a^{(1)}=f(z^{(1)})
$$
La activación de la capa oculta pasa a la capa de salida:
$$
z^{(2)}=W^{(2)}a^{(1)}+b^{(2)}
$$
Finalmente, se aplica Softmax para obtener las probabilidades predichas:
$$
\hat{y}=\operatorname{softmax}(z^{(2)})
$$
B. Cálculo de la pérdida (loss)
Una vez obtenidas las predicciones, se comparan con las etiquetas reales.
Para clasificación multiclase se utiliza la entropía cruzada (cross-entropy):
$$
L=-\sum_k y_k\log(\hat{y}_k)
$$
Donde:
- $y_k$ representa la etiqueta real.
- $\hat{y}_k$ representa la probabilidad predicha para la clase $k$.
El objetivo del entrenamiento es minimizar esta pérdida.
C. Backpropagation (propagación hacia atrás)
Aquí está la parte importante: backpropagation sí se utiliza aunque tengamos una sola capa oculta.
La idea es calcular cuánto contribuye cada peso al error de la predicción y utilizar esa información para actualizar los pesos.
Para hacerlo se aplica la regla de la cadena del cálculo diferencial.
En lugar de calcular directamente toda la derivada de la pérdida respecto a cada peso, se descompone en derivadas intermedias y se multiplican.
Por ejemplo, para calcular cómo afecta un peso de la primera capa a la pérdida, seguimos este recorrido:
1. Derivamos la pérdida respecto a la activación de la capa oculta.
2. Derivamos la activación respecto a la entrada de la función ReLU.
3. Derivamos esa entrada respecto al peso de la primera capa.
La regla de la cadena queda expresada así:
$$
\boxed{
\frac{\partial L}{\partial W^{(1)}}=
\frac{\partial L}{\partial a^{(1)}}
\cdot
\frac{\partial a^{(1)}}{\partial z^{(1)}}
\cdot
\frac{\partial z^{(1)}}{\partial W^{(1)}}
}
$$
Esta expresión se puede desarrollar en forma matricial:
$$
\boxed{
\frac{\partial L}{\partial W^{(1)}}=
\left[
(W^{(2)})^T(\hat{y}-y)
\odot f'(z^{(1)})
\right]x^T
}
$$
Donde:
- $W^{(2)}$ son los pesos que conectan la capa oculta con la capa de salida.
- $\hat{y}-y$ representa el error de salida.
- $f'(z^{(1)})$ es la derivada de ReLU.
- $\odot$ representa el producto elemento a elemento.
- $x$ es el vector de entrada.
La derivada de ReLU es:
$$
f'(x)=
\begin{cases}
0 & \text{si }x\leq 0\\
1 & \text{si }x>0
\end{cases}
$$
De esta manera, el error de la salida se propaga hacia atrás y permite calcular cómo deben cambiar los pesos de la capa oculta.
Para los pesos de la capa de salida, el gradiente es:
$$
\frac{\partial L}{\partial W^{(2)}}=
(\hat{y}-y)(a^{(1)})^T
$$
Idea clave: el error se calcula en la salida y se propaga hacia las capas anteriores mediante la regla de la cadena. Así podemos calcular los gradientes de los pesos de toda la red.
6. ¿Cómo se actualizan los pesos?
Una vez calculados los gradientes, el optimizador utiliza esa información para actualizar los pesos y reducir la pérdida.
Una actualización básica mediante gradient descent sería:
$$
W_{\text{nuevo}}=
W_{\text{anterior}}-
\eta\frac{\partial L}{\partial W}
$$
Donde $\eta$ es el learning rate.
Sin embargo, en nuestro proyecto utilizamos MLPClassifier de Scikit-learn sin especificar el parámetro solver. Por defecto, utiliza Adam.
Adam es un optimizador que adapta las actualizaciones de los pesos teniendo en cuenta estimaciones del promedio y del cuadrado de los gradientes.
En términos sencillos, combina información de gradientes anteriores para realizar actualizaciones más estables y eficientes.
7. Otros parámetros importantes
- alpha = 0.0003: controla la regularización L2, que penaliza pesos demasiado grandes y ayuda a reducir el sobreajuste.
- batch_size = 256: el modelo procesa 256 ejemplos antes de realizar una actualización de los pesos.
- max_iter = 200: establece un máximo de 200 iteraciones de entrenamiento.
- early_stopping = True: permite detener el entrenamiento si el rendimiento sobre la validación interna deja de mejorar.
- validation_fraction = 0.1: reserva el 10 % de los datos de entrenamiento para esa validación interna.
- n_iter_no_change = 10: establece cuántas iteraciones sin mejora se permiten antes de activar la parada temprana.
8. ¿Qué significa que tenga una sola capa oculta?
Tener una sola capa oculta no significa que el modelo sea demasiado simple ni que no utilice backpropagation.
La red sigue teniendo:
- Una capa de entrada.
- Una capa oculta con 256 neuronas.
- Una capa de salida con 3 neuronas.
Durante el entrenamiento, los pesos de las conexiones entre estas capas se ajustan mediante backpropagation.
La profundidad de la red se refiere al número de capas, mientras que el número de neuronas determina cuántas unidades de cálculo tiene cada capa.
9. Resumen para explicar oralmente en la defensa
Nuestro MLP recibe un vector de 3.072 características, construido a partir de los embeddings de la premisa y la hipótesis, junto con su diferencia absoluta y su producto elemento a elemento.
La arquitectura tiene una única capa oculta de 256 neuronas, que utiliza ReLU como función de activación, y una capa de salida con tres neuronas para las tres clases de NLI.
Durante el entrenamiento se realiza primero una propagación hacia delante para obtener las predicciones. Después se calcula la pérdida mediante entropía cruzada y se aplica backpropagation para calcular los gradientes de los pesos utilizando la regla de la cadena.
Finalmente, los pesos se actualizan mediante el optimizador Adam, que es el optimizador predeterminado de Scikit-learn para MLPClassifier.
Además, utilizamos regularización L2 y early stopping para ayudar a controlar el sobreajuste.