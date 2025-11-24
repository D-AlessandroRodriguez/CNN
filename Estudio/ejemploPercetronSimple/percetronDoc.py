import numpy as np
import matplotlib.pyplot as plt

"""
PROBLEMA OR - TABLA DE VERDAD
x  y  | OR
0  0  | 0
0  1  | 1  
1  0  | 1
1  1  | 1

ESTRUCTURA DE LA RED:
Input (3 neuronas) → Output (1 neurona)
La tercera entrada siempre es 1 (bias)
"""

# CAPA DE ENTRADA - EXPLICACIÓN DETALLADA
inputs = np.array([[0, 0, 1],
                   [0, 1, 1], 
                   [1, 0, 1], 
                   [1, 1, 1]]) 
"""
¿POR QUÉ matriz 4x3?
- 4 filas = 4 patrones de entrenamiento
- 3 columnas = [x, y, bias]
- Bias = 1 siempre (permite ajustar el umbral de activación)
- El bias ayuda a que la función pueda "moverse" en el espacio
"""

# SALIDA ESPERADA - OBJETIVO
y = np.array([[0],
              [1],
              [1],
              [1]]) 
"""
¿POR QUÉ matriz 4x1?
- 4 filas = salidas esperadas para cada patrón
- 1 columna = solo una neurona de salida
- Valores: 0 o 1 (problema binario)
"""

# FUNCIÓN DE ACTIVACIÓN SIGMOIDE - EXPLICACIÓN MATEMÁTICA
def sigmoide(x):
    return 1 / (1 + np.exp(-x))
"""
¿QUÉ HACE LA SIGMOIDE?
- Convierte cualquier número real en rango (0, 1)
- Fórmula: 1 / (1 + e^(-x))
- Propiedades:
  * Si x → +∞, sigmoide → 1
  * Si x → -∞, sigmoide → 0  
  * Si x = 0, sigmoide = 0.5
- Es derivable: sigmoide'(x) = sigmoide(x) * (1 - sigmoide(x))
"""

# FUNCIÓN DE PÉRDIDA - ERROR CUADRÁTICO MEDIO
def mse(output, target):
    return np.mean((output - target)**2) / 2
"""
¿CÓMO CALCULA EL ERROR?
- MSE = Mean Squared Error
- Fórmula: (1/2n) * Σ(output - target)²
- Dividimos entre 2 para simplificar la derivada
- El error mide qué tan lejos están las predicciones de los valores reales
"""

# INICIALIZACIÓN DE PESOS
W = np.random.normal(scale=0.5, size=(inputs.shape[1], y.shape[1]))
"""
¿POR QUÉ matriz 3x1?
- inputs.shape[1] = 3 (x, y, bias)
- y.shape[1] = 1 (una salida)
- Pesos: [w_x, w_y, w_bias]
- Inicialización aleatoria normal (media=0, desviación=0.5)
"""

# CONFIGURACIÓN DEL ENTRENAMIENTO
errors = []  # Para guardar historial de errores
epochs = 100000  # Máximo de iteraciones
lr = 0.6  # Learning rate - tasa de aprendizaje
errormse = 1  # Error inicial

# CORRECCIÓN: AÑADIMOS CONTADOR PARA EVITAR BUCLE INFINITO
iteration = 0
max_iterations = 100000

print("Iniciando entrenamiento...")
print(f"Pesos iniciales: {W.flatten()}")

# BUCLE PRINCIPAL - BACKPROPAGATION
while errormse > 0.001 and iteration < max_iterations:
    iteration += 1
    
    # ========== FORWARD PROPAGATION ==========
    z = np.dot(inputs, W)  
    """
    SUMA PONDERADA (z):
    z = inputs · W = [x, y, bias] · [w_x, w_y, w_bias]^T
    Para cada patrón: z = x*w_x + y*w_y + 1*w_bias
    """
    
    output = sigmoide(z)  
    """
    ACTIVACIÓN:
    output = sigmoide(z) - convierte la suma ponderada en probabilidad (0-1)
    """
    
    # ========== CÁLCULO DEL ERROR ==========
    errormse = mse(output, y)
    errors.append(errormse)
    
    # ========== BACKPROPAGATION ==========
    error = output - y  
    """
    ERROR SIMPLE:
    Diferencia entre predicción y valor real
    """
    
    delta = error * (output * (1 - output))  
    """
    DELTA = GRADIENTE LOCAL:
    error * derivada_sigmoide
    derivada_sigmoide = output * (1 - output)
    ¡CORRECCIÓN: Usamos 'output' en lugar de recalcular sigmoide(z)!
    """
    
    derivada = np.dot(inputs.T, delta)  
    """
    GRADIENTE DE LOS PESOS:
    inputs.T · delta
    Calcula cómo contribuye cada peso al error total
    """
    
    # ========== GRADIENT DESCENT ==========
    W = W - derivada * lr  
    """
    ACTUALIZACIÓN DE PESOS:
    Nuevo_peso = Peso_antiguo - learning_rate * gradiente
    Movemos los pesos en dirección opuesta al gradiente
    """
    
    # Mostrar progreso cada 10000 iteraciones
    if iteration % 10000 == 0:
        print(f"Iteración {iteration}, Error: {errormse:.6f}")

# VERIFICACIÓN FINAL
print(f"\n--- ENTRENAMIENTO COMPLETADO ---")
print(f"Iteraciones totales: {iteration}")
print(f"Error final: {errormse:.6f}")
print(f"Pesos finales: {W.flatten()}")

# PREDICCIÓN FINAL
print(f"\n--- PREDICCIONES FINALES ---")
z_final = np.dot(inputs, W)
output_final = sigmoide(z_final)

for i in range(len(inputs)):
    prediccion = output_final[i, 0]
    esperado = y[i, 0]
    print(f"Input: {inputs[i, :2]} | Esperado: {esperado} | Predicción: {prediccion:.4f} | Redondeado: {round(prediccion)}")

# GRÁFICA DEL ERROR
plt.figure(figsize=(10, 6))
plt.plot(errors)
plt.title('Evolución del Error durante el Entrenamiento')
plt.xlabel('Iteraciones')
plt.ylabel('Error (MSE)')
plt.grid(True)
plt.yscale('log')  # Escala logarítmica para mejor visualización
plt.show()

# GRÁFICA DE LA FUNCIÓN SIGMOIDE (OPCIONAL)
plt.figure(figsize=(10, 4))
x_sigmoid = np.linspace(-10, 10, 100)
plt.plot(x_sigmoid, sigmoide(x_sigmoid))
plt.title('Función de Activación Sigmoide')
plt.xlabel('x')
plt.ylabel('sigmoide(x)')
plt.grid(True)
plt.show()