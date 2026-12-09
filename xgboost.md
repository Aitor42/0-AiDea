# Apuntes de XGBoost

## Filosofía, aprendizaje y aplicación a regresión, clasificación binaria y multiclase

## 1. Filosofía de XGBoost

XGBoost (*Extreme Gradient Boosting*) es un algoritmo supervisado basado en árboles de decisión. Construye árboles secuencialmente: cada árbol nuevo intenta mejorar la predicción acumulada de los anteriores.

La actualización en la iteración $t$ es:

$$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(x_i)$$

**Significado de los símbolos:**
- $i$: índice de una observación.
- $t$: iteración o número del árbol que se está añadiendo.
- $\hat{y}_i^{(t)}$: predicción acumulada para la observación $i$ después de añadir el árbol $t$.
- $\hat{y}_i^{(t-1)}$: predicción acumulada antes de añadir ese árbol.
- $f_t$: función representada por el árbol nuevo.
- $x_i$: vector de características de la observación $i$.
- $f_t(x_i)$: valor que devuelve el árbol para esa observación.
- $\eta$: *learning rate*; escala cuánto aporta el árbol nuevo.

Tras $T$ iteraciones:

$$\hat{y}_i = \hat{y}_i^{(0)} + \eta \sum_{t=1}^{T} f_t(x_i)$$

Aquí $T$ es el número total de árboles y $\hat{y}_i^{(0)}$ la predicción inicial. La predicción final es una suma de contribuciones. La idea de que cada árbol corrige los errores anteriores es intuitiva, pero XGBoost generaliza el ajuste de residuos: construye cada árbol para reducir una función objetivo regularizada mediante gradientes y Hessianos.

## 2. Diferencia con Random Forest

| Random Forest | XGBoost |
| :--- | :--- |
| Bagging: árboles independientes | Boosting: árboles secuenciales |
| Entrena árboles sobre muestras bootstrap | Cada árbol nuevo depende de las predicciones acumuladas |
| En regresión suele promediar | Suma las contribuciones de los árboles |
| Reduce principalmente la varianza | Optimiza progresivamente la pérdida y regulariza |

Random Forest para regresión:

$$\hat{y}(x) = \frac{1}{T} \sum_{t=1}^{T} f_t(x)$$

**Símbolos:** $x$ es la observación a predecir; $T$ es el número de árboles; $f_t(x)$ es la predicción del árbol $t$; y $\hat{y}(x)$ es el promedio de las predicciones.

XGBoost:

$$\hat{y}(x) = \hat{y}^{(0)}(x) + \eta \sum_{t=1}^{T} f_t(x)$$

**Símbolos:** $\hat{y}^{(0)}(x)$ es la predicción inicial; $\eta$ es el *learning rate*; $T$ es el número de árboles; y $f_t(x)$ es la contribución del árbol $t$.

La diferencia esencial está en cómo se construyen y combinan los árboles: Random Forest los construye independientemente y combina sus salidas; XGBoost los construye de forma secuencial y suma correcciones.

## 3. Función objetivo y regularización

XGBoost minimiza una función objetivo que combina error y complejidad:

$$\mathcal{L} = \sum_{i=1}^{n} l(y_i, \hat{y}_i) + \sum_{t=1}^{T} \Omega(f_t)$$

**Símbolos:**
- $\mathcal{L}$: función objetivo total que se quiere minimizar.
- $n$: número de observaciones de entrenamiento.
- $i$: índice de observación.
- $y_i$: valor o clase real de la observación $i$.
- $\hat{y}_i$: predicción del modelo para esa observación.
- $l$: función de pérdida individual.
- $T$: número de árboles.
- $f_t$: árbol $t$.
- $\Omega(f_t)$: penalización por la complejidad del árbol $t$.

Una regularización habitual para un árbol es:

$$\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

**Símbolos:**
- $\Omega(f)$: penalización del árbol.
- $T$: número de hojas del árbol en esta expresión.
- $j$: índice de hoja.
- $w_j$: peso o valor numérico asignado a la hoja $j$.
- $\gamma$: coste por añadir una hoja; penaliza árboles con muchas hojas.
- $\lambda$: coeficiente de regularización L2; penaliza pesos de hoja grandes.

### ¿Qué es el peso de una hoja?

Un árbol divide el espacio de características en regiones. Cada observación sigue las reglas de división hasta llegar a una hoja. **El peso de una hoja es el valor numérico que el árbol devuelve a cualquier observación que termina en esa hoja.** Es decir, todas las observaciones que llegan a la misma hoja reciben la misma contribución de ese árbol.

No es el número de observaciones de la hoja, ni la importancia de la hoja, ni el peso de una variable. Es la contribución del árbol a la predicción.

Ejemplo: si una hoja tiene peso $w_j = 2.5$, el árbol aporta $2.5$ a la predicción interna de cada observación que cae en ella. Si el *learning rate* es $\eta = 0.1$, la contribución efectiva al actualizar el modelo es $\eta w_j = 0.25$.

- En regresión, el peso suele ser una corrección en las unidades de la variable objetivo.
- En clasificación binaria, corrige el logit, no directamente la probabilidad.
- En multiclase, cada árbol corrige el logit de una clase.

## 4. Aprendizaje: aproximación de Taylor de segundo orden

En la iteración $t$, el modelo añade un árbol:

$$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(x_i)$$

En esta fórmula de optimización se omite momentáneamente el factor $\eta$ para simplificar la derivación; el *learning rate* se aplica al actualizar el modelo.

XGBoost aproxima la pérdida mediante Taylor de segundo orden. Define:

$$g_i = \frac{\partial l(y_i, \hat{y}_i^{(t-1)})}{\partial \hat{y}_i^{(t-1)}}, \qquad h_i = \frac{\partial^2 l(y_i, \hat{y}_i^{(t-1)})}{\partial (\hat{y}_i^{(t-1)})^2}$$

**Símbolos:**
- $g_i$: gradiente, primera derivada de la pérdida de la observación $i$ respecto a su predicción actual.
- $h_i$: Hessiano escalar, segunda derivada de esa pérdida respecto a la predicción actual.
- $l$: función de pérdida individual.
- $y_i$: valor real.
- $\hat{y}_i^{(t-1)}$: predicción antes de añadir el nuevo árbol.
- $\partial$: símbolo de derivada parcial.

La aproximación, omitiendo términos constantes que no dependen del árbol nuevo, es:

$$\widetilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2 \right] + \Omega(f_t)$$

**Símbolos:** $\widetilde{\mathcal{L}}^{(t)}$ es la función objetivo aproximada para elegir el árbol $t$; $n$ es el número de observaciones; $g_i$ y $h_i$ son el gradiente y Hessiano; $f_t(x_i)$ es la salida del árbol nuevo; y $\Omega(f_t)$ es su penalización de complejidad.

### Peso óptimo de una hoja

Sea $I_j$ el conjunto de observaciones que llegan a la hoja $j$. Definimos:

$$G_j = \sum_{i \in I_j} g_i, \qquad H_j = \sum_{i \in I_j} h_i$$

**Símbolos:** $I_j$ es el conjunto de índices de observaciones de la hoja $j$; $G_j$ es la suma de sus gradientes; $H_j$ es la suma de sus Hessianos; $i$ identifica una observación y $j$ una hoja.

Como todas las observaciones de esa hoja reciben el mismo valor $w_j$, la parte del objetivo correspondiente a ella es:

$$G_j w_j + \frac{1}{2}(H_j + \lambda)w_j^2$$

Derivando respecto a $w_j$ e igualando a cero:

$$G_j + (H_j + \lambda)w_j = 0$$

Por tanto, el peso óptimo es:

$$\boxed{w_j^* = -\frac{G_j}{H_j + \lambda}}$$

**Símbolos:** $w_j^*$ es el peso óptimo de la hoja $j$; $G_j$ y $H_j$ son las sumas de gradientes y Hessianos de las observaciones de esa hoja; $\lambda$ es la regularización L2. El asterisco indica que es el valor que minimiza la expresión para esa hoja, dada la estructura del árbol.

### Ganancia de una división

Para una división candidata en hijo izquierdo ($L$) y derecho ($R$):

$$\text{Gain} = \frac{1}{2}\left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$

**Símbolos:** $\text{Gain}$ es la mejora del objetivo al dividir; $G_L, H_L$ son las sumas de gradientes y Hessianos del hijo izquierdo; $G_R, H_R$ las del derecho; $\lambda$ regulariza los pesos; y $\gamma$ penaliza añadir la hoja extra. Una división interesa si mejora el objetivo (ganancia positiva en esta formulación). También pueden limitarla la profundidad máxima y el mínimo Hessiano por hijo.

## 5. Por qué no es el descenso de gradiente de una MLP

En una MLP (*Multi-Layer Perceptron*) se actualizan directamente parámetros continuos, como pesos y sesgos:

$$\theta_{\mathrm{nuevo}} = \theta_{\mathrm{anterior}} - \alpha \nabla_\theta \mathcal{L}$$

**Símbolos:**
- $\theta$: vector que contiene los parámetros entrenables de la red (pesos y sesgos).
- $\theta_{\mathrm{nuevo}}$: parámetros después de la actualización.
- $\theta_{\mathrm{anterior}}$: parámetros antes de la actualización.
- $\alpha$: tasa de aprendizaje o tamaño del paso del optimizador.
- $\nabla_\theta \mathcal{L}$: gradiente de la función de pérdida respecto a todos los parámetros $\theta$.
- $\mathcal{L}$: pérdida de la red.

El gradiente se calcula respecto a los parámetros mediante *backpropagation*. En XGBoost, la estructura de los árboles implica decisiones discretas (variable de división, umbral, ramas y hojas), así que no se actualiza toda la estructura mediante derivadas como en una red neuronal.

XGBoost:
1. Calcula gradientes y Hessianos de la pérdida respecto a las predicciones actuales.
2. Usa esos valores para evaluar divisiones y construir un árbol nuevo.
3. Calcula analíticamente el peso óptimo de cada hoja.
4. Añade el árbol al modelo, escalado por $\eta$.

Se llama *Gradient Boosting* porque los gradientes guían las correcciones sucesivas. XGBoost añade información de segundo orden. No es *backpropagation* sobre los parámetros de una MLP.

## 6. XGBoost para regresión

Con pérdida cuadrática:

$$l(y_i, \hat{y}_i) = \frac{1}{2}(y_i - \hat{y}_i)^2$$

**Símbolos:** $y_i$ es el valor real; $\hat{y}_i$ es la predicción; $l$ es la pérdida cuadrática. El factor $1/2$ facilita las derivadas.

Las derivadas respecto a la predicción son:

$$g_i = \hat{y}_i - y_i, \qquad h_i = 1$$

**Símbolos:** $g_i$ es el gradiente de la pérdida respecto a $\hat{y}_i$; $h_i$ es la segunda derivada. El gradiente es el error con signo contrario al residuo $y_i - \hat{y}_i$.

Si $n_j$ observaciones llegan a la hoja $j$:

$$G_j = \sum_{i \in I_j} (\hat{y}_i - y_i), \qquad H_j = n_j$$

**Símbolos:** $n_j$ es el número de observaciones de la hoja; $I_j$ es el conjunto de esas observaciones; $G_j$ y $H_j$ son las sumas de gradientes y Hessianos.

El peso óptimo queda:

$$w_j^* = \frac{\sum_{i \in I_j}(y_i - \hat{y}_i)}{n_j + \lambda}$$

Si $\lambda = 0$, es el promedio de los residuos $y_i - \hat{y}_i$ de esa hoja. Con $\lambda > 0$, la corrección se contrae hacia cero.

**Ejemplo:** tres observaciones llegan a una hoja, con residuos $20$, $20$ y $10$. Si $\lambda = 2$:

$$w_j^* = \frac{20 + 20 + 10}{3 + 2} = 10$$

Con $\eta = 0.1$, el árbol añade $1$ a la predicción de cada observación de esa hoja.

## 7. Clasificación binaria

La etiqueta es $y_i \in \{0, 1\}$. XGBoost produce un margen o logit $z_i$, que se transforma en probabilidad mediante la sigmoide:

$$p_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$$

**Símbolos:** $z_i$ es el logit o puntuación interna; $p_i$ es la probabilidad estimada de la clase $1$; $\sigma$ es la función sigmoide; $e$ es la base de los logaritmos naturales.

La pérdida habitual es la entropía cruzada binaria:

$$l(y_i, p_i) = -y_i \log(p_i) - (1 - y_i)\log(1 - p_i)$$

**Símbolos:** $y_i$ es la etiqueta real ($0$ o $1$); $p_i$ es la probabilidad estimada de la clase $1$; $\log$ es el logaritmo natural; $l$ es la pérdida individual.

Las derivadas se calculan respecto al logit $z_i$, no respecto a $p_i$:

$$g_i = p_i - y_i, \qquad h_i = p_i(1 - p_i)$$

**Símbolos:** $g_i$ es la primera derivada de la pérdida respecto a $z_i$; $h_i$ es la segunda derivada respecto a $z_i$; $p_i$ es la probabilidad estimada; $y_i$ es la etiqueta real.

Peso óptimo de la hoja:

$$w_j^* = -\frac{\sum_{i \in I_j}(p_i - y_i)}{\sum_{i \in I_j} p_i(1 - p_i) + \lambda}$$

**Símbolos:** $w_j^*$ es la corrección óptima del logit para la hoja $j$; $I_j$ son las observaciones de esa hoja; $p_i - y_i$ es el gradiente; $p_i(1 - p_i)$ es el Hessiano; $\lambda$ es la regularización L2.

La actualización se realiza en el espacio de logits:

$$z_i^{(t)} = z_i^{(t-1)} + \eta f_t(x_i)$$

**Símbolos:** $z_i^{(t)}$ es el nuevo logit; $z_i^{(t-1)}$ es el logit anterior; $\eta$ es el *learning rate*; $f_t(x_i)$ es la salida del nuevo árbol. Después se aplica la sigmoide para obtener la probabilidad. No se suman directamente las probabilidades de los árboles.

## 8. Clasificación multiclase con tres clases

Para clases $k \in \{0, 1, 2\}$, el modelo produce tres logits:

$$z_{i,0}, \quad z_{i,1}, \quad z_{i,2}$$

Se convierten en probabilidades mediante Softmax:

$$p_{i,k} = \frac{e^{z_{i,k}}}{\sum_{c=0}^{2} e^{z_{i,c}}}, \qquad \sum_{k=0}^{2} p_{i,k} = 1$$

**Símbolos:** $i$ identifica la observación; $k$ identifica la clase cuya probabilidad se calcula; $c$ recorre todas las clases; $z_{i,k}$ es el logit de la clase $k$; $p_{i,k}$ es su probabilidad; $e$ es la exponencial. Las tres probabilidades suman $1$.

La pérdida categórica es:

$$l(y_i, p_i) = -\sum_{k=0}^{2} y_{i,k}\log(p_{i,k})$$

**Símbolos:** $y_{i,k}$ vale $1$ si la observación $i$ pertenece a la clase $k$, y $0$ en otro caso (*one-hot*); $p_{i,k}$ es la probabilidad predicha de esa clase; $l$ es la pérdida individual.

Gradiente para cada clase:

$$g_{i,k} = p_{i,k} - y_{i,k}$$

**Símbolos:** $g_{i,k}$ es la derivada de la pérdida respecto al logit de la clase $k$; $p_{i,k}$ es la probabilidad predicha; $y_{i,k}$ es el indicador de la clase real.

Diagonal del Hessiano:

$$h_{i,k} = p_{i,k}(1 - p_{i,k})$$

**Símbolos:** $h_{i,k}$ es la segunda derivada respecto al logit de la clase $k$, usando la diagonal de la matriz Hessiana.

La matriz Hessiana completa incluye términos cruzados:

$$H_i = \operatorname{diag}(p_i) - p_i p_i^\top$$

**Símbolos:** $H_i$ es la matriz Hessiana de la pérdida respecto a los tres logits; $\operatorname{diag}(p_i)$ es una matriz diagonal con las probabilidades en la diagonal; $p_i$ es el vector de probabilidades; $p_i^\top$ es su transpuesta. XGBoost utiliza una aproximación diagonal para construir los árboles multiclase.

Peso de la hoja para la clase $k$:

$$w_{j,k}^* = -\frac{\sum_{i \in I_j}(p_{i,k} - y_{i,k})}{\sum_{i \in I_j} p_{i,k}(1 - p_{i,k}) + \lambda}$$

**Símbolos:** $w_{j,k}^*$ es la corrección óptima del logit de la clase $k$ en la hoja $j$; $I_j$ es el conjunto de observaciones de esa hoja; $p_{i,k} - y_{i,k}$ es el gradiente; $p_{i,k}(1 - p_{i,k})$ es el Hessiano diagonal; $\lambda$ es la regularización.

En cada iteración se construye un árbol por clase. Para tres clases son tres árboles por iteración; con $100$ iteraciones, $300$ árboles. Los árboles no son modelos independientes: los gradientes de las clases proceden de una misma pérdida Softmax.

Los logits se actualizan por clase:

$$z_{i,k}^{(t)} = z_{i,k}^{(t-1)} + \eta f_{t,k}(x_i)$$

**Símbolos:** $z_{i,k}^{(t)}$ es el logit actualizado para la observación $i$ y clase $k$; $z_{i,k}^{(t-1)}$ es el logit anterior; $\eta$ es el *learning rate*; $f_{t,k}$ es el árbol de la iteración $t$ asociado a la clase $k$.

Después se aplica Softmax y se predice la clase de mayor probabilidad:

$$\hat{y}_i = \arg\max_{k \in \{0, 1, 2\}} p_{i,k}$$

**Símbolos:** $\hat{y}_i$ es la clase predicha; $\arg\max$ devuelve el índice de la clase con mayor probabilidad; $p_{i,k}$ es la probabilidad estimada para la clase $k$.

## 9. Resumen comparativo

| Elemento | Regresión | Binaria | Multiclase (3 clases) |
| :--- | :--- | :--- | :--- |
| Salida interna | Valor continuo | Un logit | Tres logits |
| Transformación | Ninguna | Sigmoide | Softmax |
| Pérdida | Cuadrática | Binary cross-entropy | Categorical cross-entropy |
| Gradiente | $\hat{y} - y$ | $p - y$ | $p_k - y_k$ |
| Hessiano usado | $1$ | $p(1 - p)$ | Diagonal: $p_k(1 - p_k)$ |
| Árboles por iteración | $1$ | $1$ | $3$ |

## 10. Parámetros habituales

- `n_estimators`: número de iteraciones de boosting.
- `learning_rate`: escala la contribución de cada árbol.
- `max_depth`: profundidad máxima.
- `min_child_weight`: mínimo peso Hessiano requerido en un hijo.
- `gamma`: ganancia mínima exigida para dividir.
- `reg_lambda`: regularización L2 de los pesos de las hojas.
- `reg_alpha`: regularización L1.
- `subsample`: fracción de observaciones usada por árbol.
- `colsample_bytree`: fracción de variables usada por árbol.

Objetivos habituales:

| Problema | `objective` |
| :--- | :--- |
| Regresión | `reg:squarederror` |
| Clasificación binaria | `binary:logistic` |
| Multiclase, probabilidades | `multi:softprob` |
| Multiclase, clase directamente | `multi:softmax` |

Para multiclase se especifica también `num_class=3`.

## 11. Idea final

XGBoost suma árboles secuenciales, calcula gradientes y Hessianos respecto a las predicciones, usa esa información para elegir divisiones y calcula el peso óptimo de cada hoja. La regularización evita que las hojas y los árboles se vuelvan excesivamente complejos.

Regresión, clasificación binaria y multiclase comparten ese mecanismo. Cambian la función de pérdida, la transformación de salida y, por tanto, las expresiones de gradientes y Hessianos.