import numpy as np

class CapaDensa:
    def __init__(self, neuronas_entrada, neuronas_salida, activacion='relu'):
        self.neuronas_entrada = neuronas_entrada
        self.neuronas_salida = neuronas_salida
        self.activacion = activacion
        
        # Inicializar pesos y bias
        # He initialization para ReLU
        self.pesos = np.random.randn(neuronas_entrada, neuronas_salida) * np.sqrt(2.0 / neuronas_entrada)
        self.bias = np.zeros((1, neuronas_salida))
        
    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_derivada(self, x):
        return (x > 0).astype(float)
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    def sigmoid_derivada(self, x):
        sig = self.sigmoid(x)
        return sig * (1 - sig)
    
    def forward(self, entradas):
        """Forward pass para toda la capa"""
        self.entradas = entradas  # Guardar para backprop
        
        # z = W·X + b
        self.z = np.dot(entradas, self.pesos) + self.bias
        
        # Aplicar activación
        if self.activacion == 'relu':
            self.salida = self.relu(self.z)
        elif self.activacion == 'sigmoid':
            self.salida = self.sigmoid(self.z)
        else:
            self.salida = self.z  # Lineal
            
        return self.salida
    
    def backward(self, gradiente_salida, tasa_aprendizaje=0.01):
        """Backward pass para toda la capa"""
        batch_size = self.entradas.shape[0]
        
        # Calcular gradiente según activación
        if self.activacion == 'relu':
            grad_activacion = self.relu_derivada(self.z)
        elif self.activacion == 'sigmoid':
            grad_activacion = self.sigmoid_derivada(self.z)
        else:
            grad_activacion = 1
            
        # Gradiente respecto a z
        dL_dz = gradiente_salida * grad_activacion
        
        # Gradientes para pesos y bias
        dL_dW = np.dot(self.entradas.T, dL_dz) / batch_size
        dL_db = np.sum(dL_dz, axis=0, keepdims=True) / batch_size
        
        # Gradiente para capa anterior
        dL_dentrada_anterior = np.dot(dL_dz, self.pesos.T)
        
        # Actualizar parámetros
        self.pesos -= tasa_aprendizaje * dL_dW
        self.bias -= tasa_aprendizaje * dL_db
        
        return dL_dentrada_anterior

# PROBEMOS LA CAPA DENSA
print("\n=== PRUEBA CAPA DENSA ===")
capa = CapaDensa(neuronas_entrada=4, neuronas_salida=3, activacion='relu')

# Lote de 2 ejemplos, cada uno con 4 características
entradas = np.array([
    [0.1, 0.5, 0.8, 0.2],
    [0.3, 0.7, 0.4, 0.9]
])

salida = capa.forward(entradas)
print(f"Entradas shape: {entradas.shape}")
print(f"Salida capa shape: {salida.shape}")
print(f"Salida:\n{salida}")

# Simular backpropagation
gradiente_salida = np.array([
    [0.1, -0.2, 0.05],
    [-0.1, 0.3, -0.15]
])

gradiente_entrada = capa.backward(gradiente_salida)
print(f"Gradiente propagado hacia atrás shape: {gradiente_entrada.shape}")