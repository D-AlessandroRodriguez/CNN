import numpy as np
import matplotlib.pyplot as plt
import os

# Importaciones de tus módulos
from model import VisualCNN
from train import train_model

MODE = 'TRAIN'  # <--- opciones'TRAIN' o 'PREDICT'

# Rutas
DATA_PATH = r'../objetos/Animal/train'
MODEL_PATH = 'modelo_animales_final.pkl'

# Parámetros necesarios para instanciar el modelo
IMG_SIZE = (120, 120) 
N_CLASSES = 6


# Instanciar el modelo para poder cargar los pesos
cnn = VisualCNN(input_shape=(1, IMG_SIZE[0], IMG_SIZE[1]), n_classes=N_CLASSES)
img_test = '../objetos/Animal/val/caballo/01_015.png'

if MODE == 'TRAIN':
    cnn = train_model(DATA_PATH, MODEL_PATH, IMG_SIZE, N_CLASSES)
    cnn.predict_single_image(img_test)
        
elif MODE == 'PREDICT':
    if os.path.exists(MODEL_PATH):
        cnn.load_model(MODEL_PATH)
        cnn.predict_single_image(img_test)
    else:
        print(f'Error: No se encontró el archivo de modelo en {MODEL_PATH}.')
        print(f'Por favor, cambia MODE a  para entrenar primero.')