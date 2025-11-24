import numpy as np
from PIL import Image
import os
import random

class CNN_DesdeCero:
    def __init__(self, input_shape, num_classes=5):
        self.input_shape = input_shape  # (alto, ancho, canales)
        self.num_classes = num_classes
        
        # Inicializar capas
        self.capas = []
        self._construir_arquitectura()
    
    def _construir_arquitectura(self):
        """Construye la arquitectura mínima requerida"""
        # Capa Convolucional 1
        self.capas.append(Conv2D(32, 3, input_shape=self.input_shape))
        self.capas.append(ReLU())
        self.capas.append(MaxPooling2D(2))
        
        # Capa Convolucional 2  
        self.capas.append(Conv2D(64, 3))
        self.capas.append(ReLU())
        self.capas.append(MaxPooling2D(2))
        
        # Capa Fully Connected
        self.capas.append(Flatten())
        self.capas.append(Dense(128, activation='relu'))
        
        # Capa Salida (5 clases + 1 para "ninguna" = 6)
        self.capas.append(Dense(self.num_classes + 1, activation='softmax'))