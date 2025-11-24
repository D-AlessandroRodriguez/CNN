import numpy as np
import matplotlib.pyplot as plt 


#capa de entrada
"""
x y  and  or  XOR
0 0  |0  |0  |0
0 1  |0  |1  |1
1 0  |0  |1  |1
1 1  |1  |1  |0
"""
#capa de entrada
inputs = np.array([[0,0,1],
                   [0,1,1], 
                   [1,0,1], 
                   [1,1,1]]) #matriz de 4x3 nuestra entrada

y = np.array([[0],
              [1],
              [1],
              [0]]) #matriz de 4x1 nuestro objetivo
"""
Clase que simula mi red neuronal individual
    author: Luigi Code
    date: 21/11/25
    since: 21/11/25
"""
#capa oculta
class NeuraNel():
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
         
        self.W1 = np.random.randn(self.input_size, self.hidden_size)
        self.W2 = np.random.randn(self.hidden_size, self.output_size)
    """
        funcion de activacion sigmoide retorna un valor binario probabilistco    
    """
    def sigmoide(self, x):
        return 1 / (1 + np.exp(-x)) #np.exp = e
    """
       metodo que sirve para derivar la funcion de activacion para dar el valor en el cual se activo 
    """
    def derivada (self, x):
        return x * (1-x) #(sigmoide(z) * (1-sigmoide(z)))
    """
        metodo que sirve para avanzar a la siguiente neurona
        
        Returns: X 
        {X}: parametros de entrada
    """
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) #voy de desde capa de entrada primera neurona a la neurona oculta
        self.a1 = self.sigmoide(self.z1) #funcion de activacion, primer output que se convierte en input para mi neurona de la capa oculta
        
        self.z2 = np.dot(self.a1, self.W2) #voy de mi neurona de la capa oculta a la neurona inputs
        self.output = self.sigmoide(self.z2) #output final
        return self.output
    
    """
        return X,y,lr 
        {X}: parametros de entrada
        {y}: objetivo o valor real
        {lr}: learning rate o taza de aprendizaje
    """
    def backPro(self, X, y, lr):
        output = self.forward(X) #calculo mi primer output con los w aleatorios
        error_out = output - y   #veo que error tiene mi out que tan cerca estuvo de mi valor a predecir
                                 # resta de matrices
        delta_out = error_out * self.derivada(output) #el delta es para distribuir la culpa, sirve para calcular el gradiente
                                                      #self.derivada(output) para calcular que tan sensible es es el output en cambio
        derivative_w2 = np.dot(self.a1.T, delta_out)
        
        error_hidden =  np.dot(delta_out, self.W2.T)
        delta_hidden = error_hidden * self.derivada(self.a1)        
        derivative_w1 =  np.dot(inputs.T, delta_hidden)
        #calculamos el gradiente
        self.W2 = self.W2 - derivative_w2 * lr
        self.W1 = self.W1 - derivative_w1 * lr
        
        return self.mse(output, y)
    
    def mse(self, output, target):
     return np.mean((output - target)**2) / 2

#capa de salida
nn = NeuraNel(3,3,1)
print(f'antes:\n {nn.forward(inputs)}')

errors = []
error = 1
while error > 0.001:
   error = nn.backPro(inputs, y, 0.9)
   errors.append(error)
 
print(f'despues:\n {nn.forward(inputs)}')

x_axis = range(0, len(errors))
plt.plot(x_axis, errors)
plt.show()



"""
formula de error: 1/2 (output - y)**2
                  1/2 (sigm(z2) - y)**2
                  1/2 (sigm(a1*w2) - y)**2)
                  1/2 (sigm(sigm(z1)*w2) - y)**2)
                  1/2 (sigm(sigm(inputs*w1)*w2) - y)**2) //se debe derivar para ambos pesos en es caso tenemos una capa oculta y la capa de netrada
                  
                  derivada w2
                  dw2 = (output - y) * sigm'(z2) * a1 
                  
                  derivada w1
                  dw1 = (output - y) * sigm'(z2) * (w2*sigm'(z1)) *  inputs
"""
