import numpy as np

class Neurona:
    def __init__(self, num_entradas, funcion_activacion='sigmoid'):
        # Inicializar pesos aleatoriamente
        self.pesos = np.random.randn(num_entradas) * 0.1
        self.bias = np.random.randn() * 0.1
        self.funcion_activacion = funcion_activacion
    
    """Propagación hacia adelante""" 
    def forward(self, entradas):
        self.entradas = entradas  # Guardar para backprop
        # 1. Suma ponderada: z = w·x + b
        self.z = np.dot(entradas, self.pesos) + self.bias
        
        # 2. Aplicar función de activación
        if self.funcion_activacion == 'relu':
            self.salida = max(0, self.z)  # ReLU simple
        elif self.funcion_activacion == 'sigmoid':
            self.salida = 1 / (1 + np.exp(-self.z))
        else:
            self.salida = self.z  # Lineal
        return self.salida
    
    """Backpropagation para una sola neurona"""
    def backward(self, error, tasa_aprendizaje=0.01):
        # Calcular gradientes
        if self.funcion_activacion == 'relu':
            derivada = 1 if self.z > 0 else 0
        elif self.funcion_activacion == 'sigmoid':
            sig = 1 / (1 + np.exp(-self.z))
            derivada = sig * (1 - sig)
        else:   
            derivada = 1
            
        # Gradiente respecto a z
        dL_dz = error * derivada
        
        # Gradientes para pesos y bias
        dL_dpesos = dL_dz * self.entradas
        dL_dbias = dL_dz
        
        # Actualizar parámetros
        self.pesos -= tasa_aprendizaje * dL_dpesos
        self.bias -= tasa_aprendizaje * dL_dbias
        
        # Gradiente para propagar hacia atrás
        dL_dentradas = dL_dz * self.pesos
        
        return dL_dentradas
    
    
# PROBEMOS LA NEURONA
print("=== PRUEBA NEURONA INDIVIDUAL ===")
neurona = Neurona(num_entradas=3)

# Entrada de ejemplo
entradas = np.array([0.1, 0.2, 0.5])  
salida = neurona.forward(entradas)
print(f"Entradas: {entradas}")
print(f"Salida neurona: {salida:.4f}")

# Simular error y backprop
error = 0.1  # Supongamos que el error es 0.1
gradiente = neurona.backward(error)
print(f"Pesos después de backprop: {neurona.pesos}")