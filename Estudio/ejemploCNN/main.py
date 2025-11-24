import numpy as np
import matplotlib.pyplot as plt

class ConvLayer:
    def __init__(self, num_filters, filter_size):
        self.num_filters = num_filters
        self.filter_size = filter_size
        # Inicializar filtros - como los pesos en MLP pero en 2D
        self.filters = np.random.randn(num_filters, filter_size, filter_size) * 0.1
        
    def forward(self, input):
        self.input = input
        input_height, input_width = input.shape
        
        # Calcular dimensiones de salida
        output_height = input_height - self.filter_size + 1
        output_width = input_width - self.filter_size + 1
        
        # Inicializar output
        self.output = np.zeros((self.num_filters, output_height, output_width))
        
        # Aplicar cada filtro (CONVOLUCIÓN)
        for f in range(self.num_filters):
            for i in range(output_height):
                for j in range(output_width):
                    # Región de interés
                    region = input[i:i+self.filter_size, j:j+self.filter_size]
                    # Producto elemento a elemento y suma (como np.dot pero en 2D)
                    self.output[f, i, j] = np.sum(region * self.filters[f])
        
        return self.output
    
    def backward(self, dvalues, learning_rate):
        d_filters = np.zeros_like(self.filters)
        
        # Calcular gradientes para cada filtro
        for f in range(self.num_filters):
            for i in range(self.filter_size):
                for j in range(self.filter_size):
                    # Gradiente del filtro = convolución entre input y dvalues
                    region = self.input[i:i+dvalues.shape[1], j:j+dvalues.shape[2]]
                    d_filters[f, i, j] = np.sum(region * dvalues[f])
        
        # Actualizar filtros (como gradient descent en MLP)
        self.filters -= learning_rate * d_filters
        
        return d_filters

class MaxPooling:
    def __init__(self, pool_size=2):
        self.pool_size = pool_size
    
    def forward(self, input):
        self.input = input
        num_filters, input_height, input_width = input.shape
        
        # Calcular dimensiones de salida
        output_height = input_height // self.pool_size
        output_width = input_width // self.pool_size
        
        self.output = np.zeros((num_filters, output_height, output_width))
        self.max_indices = np.zeros((num_filters, output_height, output_width, 2), dtype=int)
        
        # Aplicar max pooling
        for f in range(num_filters):
            for i in range(output_height):
                for j in range(output_width):
                    start_i = i * self.pool_size
                    start_j = j * self.pool_size
                    region = input[f, start_i:start_i+self.pool_size, 
                                  start_j:start_j+self.pool_size]
                    
                    self.output[f, i, j] = np.max(region)
                    # Guardar posición del máximo para backprop
                    max_pos = np.unravel_index(np.argmax(region), region.shape)
                    self.max_indices[f, i, j] = [start_i + max_pos[0], start_j + max_pos[1]]
        
        return self.output
    
    def backward(self, dvalues):
        d_input = np.zeros_like(self.input)
        
        # Propagación: solo las posiciones máximas reciben el gradiente
        for f in range(dvalues.shape[0]):
            for i in range(dvalues.shape[1]):
                for j in range(dvalues.shape[2]):
                    max_i, max_j = self.max_indices[f, i, j]
                    d_input[f, max_i, max_j] = dvalues[f, i, j]
        
        return d_input

class Flatten:
    def forward(self, input):
        self.input_shape = input.shape
        return input.flatten().reshape(1, -1)
    
    def backward(self, dvalues):
        return dvalues.reshape(self.input_shape)

class CNN:
    def __init__(self):
        self.layers = [
            ConvLayer(num_filters=4, filter_size=3),  # 4 filtros 3x3
            MaxPooling(pool_size=2),                  # Reducción 2x2
            ConvLayer(num_filters=8, filter_size=3),  # 8 filtros 3x3  
            MaxPooling(pool_size=2),                  # Reducción 2x2
            Flatten(),
            # Capa densa final (como en tu MLP)
        ]
        
        # Pesos para capa densa final
        self.output_weights = np.random.randn(32, 10) * 0.1  # Ejemplo: 32→10 clases
        self.output_bias = np.zeros((1, 10))
    
    def forward(self, X):
        # Propagación a través de capas convolucionales
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        
        # Capa densa final (igual que en MLP)
        self.dense_input = output
        z = np.dot(output, self.output_weights) + self.output_bias
        return self.softmax(z)
    
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def backward(self, error, learning_rate):
        # Backprop capa densa (igual que MLP)
        d_weights = np.dot(self.dense_input.T, error)
        d_bias = np.sum(error, axis=0, keepdims=True)
        
        self.output_weights -= learning_rate * d_weights
        self.output_bias -= learning_rate * d_bias
        
        # Error para capas anteriores
        dvalues = np.dot(error, self.output_weights.T)
        
        # Backprop a través de capas convolucionales (en orden inverso)
        for layer in reversed(self.layers):
            if hasattr(layer, 'backward'):
                dvalues = layer.backward(dvalues, learning_rate)
    
    def train(self, X, y, learning_rate=0.01, epochs=10):
        losses = []
        for epoch in range(epochs):
            total_loss = 0
            for i in range(len(X)):
                # Forward
                output = self.forward(X[i])
                
                # Calcular error (cross-entropy)
                loss = -np.log(output[0, y[i]])
                total_loss += loss
                
                # One-hot encoding del error
                error = output.copy()
                error[0, y[i]] -= 1
                
                # Backward
                self.backward(error, learning_rate)
            
            losses.append(total_loss / len(X))
            if epoch % 1 == 0:
                print(f"Época {epoch}, Loss: {losses[-1]:.4f}")
        
        plt.plot(losses)
        plt.title('Entrenamiento CNN')
        plt.show()
        
cnn = 