import numpy as np
import matplotlib.pyplot as plt

"""
x y and or
0 0  0  0
0 1  0  1
1 0  0  1
1 1  1  1
"""
#capa de entrada
inputs = np.array([[0,0,1],
                   [0,1,1], 
                   [1,0,1], 
                   [1,1,1]]) #matriz de 4x3 nuestra entrada

y = np.array([[0],
              [1],
              [1],
              [1]]) #matriz de 4x1 nuestro objetivo

#capa de salida
#definimos la funcion de activacion
def sigmoide(x):
    return 1 / (1 + np.exp(-x)) #np.exp = e

def mse(output, target):
    return np.mean((output - target)**2) / 2

W = np.random.normal(scale = 0.5, size=(inputs.shape[1], y.shape[1])) #por lo tanto los pesos serian una matriz de columnas entradas -> 3x1 <- columnas salida
errors = [] #arreglo para guardar los errores para luego graficar y representarlo
epochs = 100000 #numero de repeticiones del bucle

lr = 0.6 #taza de aprendizaje
errormse = 1

#bucle para hacer backPropagation
while errormse > 0.001:
    #forward
    z = np.dot(inputs, W) #suma ponderada de cada producto de la forma xw + x1w1
    output = sigmoide(z) #funcion de activacion la usamos print(output)
    errormse = mse(output, y)
    errors.append(errormse)
    #backPropagation
    error = output - y
    delta = error * (sigmoide(z) * (1-sigmoide(z))) #distruibuir la culpa
    derivada = np.dot(inputs.T, delta)
    #gradient Descent
    W = W - derivada * lr


z = np.dot(inputs, W) #W ya ajustado por backPropagation
output = sigmoide(z) #sigmoide de z ya ajustado  suma ponderada por w ajustado 
for j in range(len(output)):
    print(round(output[j,0], 4)) 

x_axis = range(len(errors))
plt.plot(x_axis, errors)
plt.show() #hacemos el error



"""
z = np.dot(inputs, W) #suma ponderada de cada producto de la forma xw + x1w1
ejemplo para ver el error
output = sigmoide(z) #funcion de activacion la usamos print(output)
error = output - y
delta = error*(sigmoide(z)* (1-sigmoide(z)))

derivada = np.dot(inputs.T, delta)
print(derivada)
"""

""" calculo del error ejemplo
error = 1/2 * (output-y)**2 #error calculado en funcion
error = 1/2 * (sigmoide(z) - y)**2
error = 1/2 * (sigmoide(np.dot(inputs, W)) - y)**2

errorD = (output - y) (sigmoide(z) * (1-sigmoide(z))) * inputs
"""


#capa de salida

#grafica de sigmoide
#x = np.linspace(-10, 10, 50) #me genera un arrego para ver el comportamiento la funcion sigmoide
#plt.plot(x, sigmoide(x))
#plt.grid(True)
#plt.show()