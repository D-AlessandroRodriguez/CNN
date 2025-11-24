import numpy as np

# ==========================================================
# UTILIDADES DE VECTORIZACIÓN (IM2COL / COL2IM)
# Estas funciones permiten a NumPy hacer las operaciones 100x más rápido
# ==========================================================
LAMBDA = 0.001

"""Convierte un array 4D (N, C, H, W) en una matriz 2D (columna)"""
def im2col(X, filter_h, filter_w, stride=1, pad=0):
    N, C, H, W = X.shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    
    # 1. Aplicar padding (si existe)
    if pad > 0:
        X_padded = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad)), 
                          mode='constant', constant_values=0)
    else:
        X_padded = X
    
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))
    
    # 2. Reestructurar las regiones de la imagen en filas de la matriz
    for r in range(filter_h):
        r_max = r + stride * out_h
        for c in range(filter_w):
            c_max = c + stride * out_w
            # Slice de la región
            col[:, :, r, c, :, :] = X_padded[:, :, r:r_max:stride, c:c_max:stride]
            
    # 3. Reordenar para que sea (N*out_h*out_w, C*filter_h*filter_w)
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1)
    return col

"""Convierte una matriz 2D (columna) de vuelta a un array 4D (N, C, H, W)"""
def col2im(cols, X_shape, filter_h, filter_w, stride=1, pad=0):
    N, C, H, W = X_shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    
    cols = cols.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)
    
    img = np.zeros(X_shape)
    if pad > 0:
        img = np.pad(img, ((0, 0), (0, 0), (pad, pad), (pad, pad)), 
                     mode='constant', constant_values=0)

    # Reconstrucción, sumando los gradientes de las regiones superpuestas
    for r in range(filter_h):
        r_max = r + stride * out_h
        for c in range(filter_w):
            c_max = c + stride * out_w
            img[:, :, r:r_max:stride, c:c_max:stride] += cols[:, :, r, c, :, :]
            
    if pad > 0:
        return img[:, :, pad:H+pad, pad:W+pad]
    return img

# ==========================================================
# CLASES DE CAPAS OPTIMIZADAS
# ==========================================================

class Conv2D:
    def __init__(self, in_c, out_c, kernel_size, stride=1, padding=0):
        self.in_c = in_c
        self.out_c = out_c
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Inicialización de pesos y bias (He-initialization simple)
        fan_in = in_c * kernel_size * kernel_size
        self.weights = np.random.randn(out_c, in_c, kernel_size, kernel_size) * np.sqrt(2.0 / fan_in)
        self.bias = np.zeros(out_c)
        
        # Variables de cache para Backward Pass
        self.cache = {}

    def forward(self, X):
        self.X = X
        N, C, H, W = X.shape
        F, C, FH, FW = self.weights.shape
        S, P = self.stride, self.padding
        
        # 1. Convertir la entrada en matriz 2D (vectorización)
        cols = im2col(X, FH, FW, S, P)
        
        # 2. Aplanar los filtros a matriz 2D
        W_flat = self.weights.reshape(F, -1)
        
        # 3. ¡Multiplicación matricial rápida! (El corazón del rendimiento)
        out = np.dot(cols, W_flat.T) + self.bias
        
        # Calcular dimensiones de salida
        out_h = (H + 2 * P - FH) // S + 1
        out_w = (W + 2 * P - FW) // S + 1
        
        # 4. Reordenar y devolver a 4D (N, F, H_out, W_out)
        out = out.reshape(N, out_h, out_w, F).transpose(0, 3, 1, 2)
        
        self.cache['cols'] = cols
        self.cache['W_flat'] = W_flat
        self.cache['out_h'] = out_h
        self.cache['out_w'] = out_w
        
        return out

    def backward(self, d_out, lr):
        N, F, OH, OW = d_out.shape
        F, C, FH, FW = self.weights.shape
        
        # 1. Reorganizar d_out para que coincida con la forma de la matriz de salida (N*OH*OW, F)
        d_out_flat = d_out.transpose(0, 2, 3, 1).reshape(-1, F)
        
        # 2. Calcular el gradiente de los pesos (dW) y el bias (dB)
        dW = np.dot(self.cache['cols'].T, d_out_flat).T.reshape(self.weights.shape)
        dB = np.sum(d_out_flat, axis=0)
        
        # 3. Calcular el gradiente de la entrada (dX)
        # Esto requiere multiplicar d_out por el filtro (W_flat) y luego usar col2im
        d_cols = np.dot(d_out_flat, self.cache['W_flat'])
        
        # 4. Convertir d_cols de vuelta a la forma 4D (dX)
        dX = col2im(d_cols, self.X.shape, FH, FW, self.stride, self.padding)
        dW += self.weights * LAMBDA
        
        # 5. Actualizar Pesos y Bias
        self.weights -= lr * dW
        self.bias -= lr * dB
        
        return dX

class Pool2D:
    def __init__(self, pool_size, stride=1):
        self.pool_size = pool_size
        self.stride = stride
        self.cache = {}

    def forward(self, X):
        N, C, H, W = X.shape
        pool_h, pool_w = self.pool_size
        S = self.stride

        # Dimensiones de salida
        out_h = (H - pool_h) // S + 1
        out_w = (W - pool_w) // S + 1

        # Vectorización con im2col
        cols = im2col(X, pool_h, pool_w, S)
        
        # Reorganizar la matriz para agrupar las regiones del pool
        cols = cols.reshape(-1, pool_h * pool_w)
        
        # 1. MAX POOLING: Encontrar el máximo de cada fila (región de pool)
        out = np.max(cols, axis=1)
        
        # 2. Guardar el índice del máximo para el Backward Pass
        max_idx = np.argmax(cols, axis=1)
        
        # Reordenar y devolver a 4D
        out = out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)
        
        self.cache['X_shape'] = X.shape
        self.cache['max_idx'] = max_idx
        self.cache['cols_shape'] = cols.shape
        
        return out

    def backward(self, d_out, lr=None): 
        # El Pool2D no tiene parámetro de LR, solo propaga el error (dX)
        N, C, H, W = self.cache['X_shape']
        pool_h, pool_w = self.pool_size
        S = self.stride
        
        # 1. Inicializar la matriz de gradientes (d_cols) con ceros
        d_cols = np.zeros(self.cache['cols_shape'])
        
        # 2. Reordenar el gradiente de salida para que sea 1D
        d_out_flat = d_out.transpose(0, 2, 3, 1).ravel()
        
        # 3. Propagar el gradiente SOLAMENTE al índice donde estaba el valor máximo
        d_cols[np.arange(d_cols.shape[0]), self.cache['max_idx']] = d_out_flat
        
        # 4. Convertir d_cols de vuelta a la forma 4D (dX)
        dX = col2im(d_cols, self.cache['X_shape'], pool_h, pool_w, S)
        
        return dX

# La capa ReLU y Affine no requieren cambios de vectorización tan drásticos
# Las mantendremos sin cambios si ya funcionan bien.
class ReLU:
    def forward(self, X):
        self.mask = (X <= 0)
        out = X.copy()
        out[self.mask] = 0
        return out
    
    def backward(self, d_out, lr=None):
        d_out[self.mask] = 0
        return d_out

class Affine:
    def __init__(self, input_size, output_size):
        self.W = np.random.randn(input_size, output_size) / np.sqrt(input_size)
        self.b = np.zeros(output_size)
        self.cache = {}
        
    def forward(self, X):
        X_flat = X.reshape(X.shape[0], -1)
        out = np.dot(X_flat, self.W) + self.b
        self.cache['X'] = X
        self.cache['X_flat'] = X_flat
        return out

    def backward(self, d_out, lr):
        X_flat = self.cache['X_flat']
        
        # Gradientes de los pesos y bias
        dW = np.dot(X_flat.T, d_out)
        dB = np.sum(d_out, axis=0)
        
        # Gradiente de la entrada (se usa para propagar hacia atrás)
        dX_flat = np.dot(d_out, self.W.T)
        
        # Reestructurar dX_flat a la forma original (4D)
        dX = dX_flat.reshape(self.cache['X'].shape)
        
        dW += self.W * LAMBDA
        
        # Actualizar Pesos y Bias
        self.W -= lr * dW
        self.b -= lr * dB
        
        return dX