import numpy as np
import matplotlib.pyplot as plt

def myFunc(x):
    return x**2 - 2*x + 2

def derivada(x):
    return 2*x  - 2

x = np.linspace(-20,20,100) #me da los puntos de mi funcion cuadratica
y = myFunc(x) #es mi f(x)

#nuestro puntos iniciales
lr = 0.1 #taza de aprendizaje elring
int_x = -15 #el punto x de nuestro gradiente
int_y = myFunc(int_x) #f(x)

#calculamos la derivada en el punto int_x
dx = derivada(int_x)
px = int_x - dx * lr 
py = myFunc(px)

plt.plot(x,y)
plt.plot(int_x, int_y, 'bo')
plt.plot(px, py, 'bo')

#aproximamos un punto con la derivada derivada
for i in range(40):
    px = px - derivada(px) * lr
    py = myFunc(px)
    plt.plot(px, py, 'bo')
plt.show()
    

