class EntrenadorCNN:
    def __init__(self, model, learning_rate=0.001):
        self.model = model
        self.learning_rate = learning_rate
    
    def calcular_coste(self, y_pred, y_real):
        """Cross-Entropy para clasificación múltiple"""
        # Evitar log(0)
        y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
        
        # One-hot encoding
        if y_real.ndim == 1:
            y_real_onehot = np.eye(6)[y_real]  # 6 clases (5 + "ninguna")
        else:
            y_real_onehot = y_real
            
        # Cross-entropy
        coste = -np.mean(np.sum(y_real_onehot * np.log(y_pred), axis=1))
        return coste
    
    def gradiente_coste(self, y_pred, y_real):
        """Gradiente de cross-entropy con softmax"""
        if y_real.ndim == 1:
            y_real_onehot = np.eye(6)[y_real]
        else:
            y_real_onehot = y_real
            
        return (y_pred - y_real_onehot) / y_real.shape[0]
    
    def backward(self, gradiente):
        """Backpropagation a través de todas las capas"""
        grad_actual = gradiente
        
        for capa in reversed(self.model.capas):
            if hasattr(capa, 'backward'):
                grad_actual = capa.backward(grad_actual, self.learning_rate)
    
    def entrenar_epoca(self, X_batch, y_batch):
        # Forward pass
        y_pred = self.model.forward(X_batch)
        
        # Calcular coste
        coste = self.calcular_coste(y_pred, y_batch)
        
        # Backward pass
        gradiente = self.gradiente_coste(y_pred, y_batch)
        self.backward(gradiente)
        
        return coste
    
    def entrenar(self, X_train, y_train, epochs=100, batch_size=32):
        historial_costes = []
        
        for epoch in range(epochs):
            coste_epoca = 0
            num_batches = 0
            
            # Mini-batch gradient descent
            for i in range(0, len(X_train), batch_size):
                X_batch = X_train[i:i+batch_size]
                y_batch = y_train[i:i+batch_size]
                
                coste_batch = self.entrenar_epoca(X_batch, y_batch)
                coste_epoca += coste_batch
                num_batches += 1
            
            coste_promedio = coste_epoca / num_batches
            historial_costes.append(coste_promedio)
            
            if epoch % 10 == 0:
                print(f"Época {epoch}: Coste = {coste_promedio:.4f}")
        
        return historial_costes