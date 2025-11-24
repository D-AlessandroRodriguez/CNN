class MaxPooling2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
    
    def forward(self, X):
        self.X = X
        batch_size, h_in, w_in, c_in = X.shape
        
        # Calcular dimensiones de salida
        h_out = (h_in - self.pool_size) // self.stride + 1
        w_out = (w_in - self.pool_size) // self.stride + 1
        
        self.output = np.zeros((batch_size, h_out, w_out, c_in))
        self.max_indices = np.zeros((batch_size, h_out, w_out, c_in, 2), dtype=int)
        
        # Aplicar max pooling
        for i in range(h_out):
            for j in range(w_out):
                h_start = i * self.stride
                h_end = h_start + self.pool_size
                w_start = j * self.stride
                w_end = w_start + self.pool_size
                
                region = X[:, h_start:h_end, w_start:w_end, :]
                
                # Encontrar máximos y guardar índices
                self.output[:, i, j, :] = np.max(region, axis=(1, 2))
                
                # Guardar posiciones de los máximos para backprop
                for b in range(batch_size):
                    for c in range(c_in):
                        max_idx = np.unravel_index(
                            np.argmax(region[b, :, :, c]), 
                            (self.pool_size, self.pool_size)
                        )
                        self.max_indices[b, i, j, c] = [max_idx[0] + h_start, max_idx[1] + w_start]
        
        return self.output
    
    def backward(self, dL_doutput):
        dL_dinput = np.zeros_like(self.X)
        batch_size, h_out, w_out, c_out = dL_doutput.shape
        
        # Pasar gradiente solo a las posiciones de los máximos
        for i in range(h_out):
            for j in range(w_out):
                for b in range(batch_size):
                    for c in range(c_out):
                        h_idx, w_idx = self.max_indices[b, i, j, c]
                        dL_dinput[b, h_idx, w_idx, c] += dL_doutput[b, i, j, c]
        
        return dL_dinput