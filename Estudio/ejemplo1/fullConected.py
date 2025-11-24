class Flatten:
    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)
    
    def backward(self, dL_doutput):
        return dL_doutput.reshape(self.input_shape)

class Dense:
    def __init__(self, units, activation=None):
        self.units = units
        self.activation_name = activation
        
    def initialize(self, input_dim):
        # Xavier initialization
        self.W = np.random.randn(input_dim, self.units) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros((1, self.units))
        
    def forward(self, X):
        self.X = X
        self.z = np.dot(X, self.W) + self.b
        
        # Aplicar activación
        if self.activation_name == 'relu':
            self.output = np.maximum(0, self.z)
        elif self.activation_name == 'softmax':
            # Estabilidad numérica
            exp_z = np.exp(self.z - np.max(self.z, axis=1, keepdims=True))
            self.output = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        else:
            self.output = self.z
            
        return self.output
    
    def backward(self, dL_doutput, learning_rate):
        batch_size = self.X.shape[0]
        
        # Gradiente según función de activación
        if self.activation_name == 'relu':
            dL_dz = dL_doutput * (self.z > 0)
        elif self.activation_name == 'softmax':
            dL_dz = dL_doutput  # Asumiendo cross-entropy con softmax
        else:
            dL_dz = dL_doutput
            
        # Gradientes
        dL_dW = np.dot(self.X.T, dL_dz) / batch_size
        dL_db = np.sum(dL_dz, axis=0, keepdims=True) / batch_size
        dL_dX_prev = np.dot(dL_dz, self.W.T)
        
        # Actualizar pesos
        self.W -= learning_rate * dL_dW
        self.b -= learning_rate * dL_db
        
        return dL_dX_prev