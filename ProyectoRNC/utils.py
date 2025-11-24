import numpy as np

"""
    funcion de activacion relu transforma las salidas lineales de las convoluciones
    en un espacio no lineal, permitiendo que la red modele relaciones complejas.

    param x {np.ndarray}: Entrada (activación) de la capa.

    return {np.ndarray}: Salida de la activación (max(0, x)).
    
"""
def relu(x):
    return np.maximum(0, x)
"""
    Esta función es la derivada (el gradiente) de la función ReLU y solo se usa durante la fase de Backpropagation, 
    esta le dice a la red cómo cambiar los pesos.
"""
def relu_der(x):
    return (x > 0).astype(x.dtype)
"""
    La función Softmax es una función de activación especializada que se utiliza solo en la capa de salida
    o la cala fully conected
"""
def softmax(x):
    ex = np.exp(x - np.max(x, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)

"""
    Se utiliza para cuantificar el error o la "distancia"
    entre las predicciones de la red neuronal y las etiquetas verdaderas,
    siendo usada como la función de pérdida (o función de coste) para nuestro problema de clasificacion

    params: {probs} son las probabilidades de salida de
            {target} son las etiquedas en este caso las clases
"""
def cross_entropy_loss(probs, targets):
    m = targets.shape[0]
    log_likelihood = -np.log(np.sum(probs * targets, axis=1) + 1e-12) # +1e-12 para evitar log(0)
    return np.sum(log_likelihood) / m