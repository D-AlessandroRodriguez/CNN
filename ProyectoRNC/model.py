import numpy as np
import pickle
from PIL import Image
import os
import matplotlib.pyplot as plt

# ==========================================================
# IMPORTACIONES CORREGIDAS PARA EL NUEVO LAYERS.PY
# ==========================================================
from layers import Conv2D, Pool2D, ReLU, Affine 

# Nota: El módulo data_loader no está siendo usado directamente aquí,
# pero se mantiene si lo necesitas para otras utilidades.
from data_loader import load_dataset 

class VisualCNN:
    def __init__(self, input_shape, n_classes=6): # <-- Usamos 100x100 como default
        self.in_c, self.in_h, self.in_w = input_shape
        self.n_classes = n_classes
        
        # --- CÁLCULO DINÁMICO DE LA DIMENSIÓN DE ENTRADA DEL FC (CRÍTICO) ---
        final_h = int(self.in_h / 4)
        final_w = int(self.in_w / 4)
        final_channels = 32 ############ el valor anterior era de 32
        fc_input_size = final_channels * final_h * final_w
        
        # --- ARQUITECTURA CNN ---
        self.layers = [
            # CAPA 1: Conv(1, 16) -> ReLU -> Pool(2x2)
            Conv2D(self.in_c, 16, kernel_size=3, padding=1),
            ReLU(),
            Pool2D(pool_size=(2,2), stride=2), 
            
            # CAPA 2: Conv(16, 32) -> ReLU -> Pool(2x2)
            Conv2D(16, 32, kernel_size=3, padding=1), 
            ReLU(),
            Pool2D(pool_size=(2,2), stride=2), 
            
            # CAPA 3: CAPA COMPLETAMENTE CONECTADA (Affine)
            # ¡SOLO UNA INSTANCIA!
            Affine(input_size=fc_input_size, output_size=self.n_classes) 
        ]
        
    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        
        # Último paso: Función Softmax para obtener probabilidades
        exp_scores = np.exp(X - np.max(X, axis=1, keepdims=True))
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        return X, probs

    """Propaga el gradiente hacia atrás y actualiza los pesos."""
    def backward(self, probs, y_oh, lr):
        # Cálculo del gradiente inicial (d_scores)
        d_out = probs - y_oh
        
        # Propagación a través de las capas en orden inverso
        for layer in reversed(self.layers):
            # Solo las capas con parámetros (Conv2D y Affine) usan el LR para actualizar.
            # Pool2D y ReLU lo ignoran.
            if hasattr(layer, 'W') or hasattr(layer, 'weights'):
                 d_out = layer.backward(d_out, lr)
            else:
                 d_out = layer.backward(d_out)
        
        return d_out

    """Guarda los pesos del modelo en un archivo pickle."""
    def save_model(self, filename):
        params = {}
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights'):
                params[f'conv_w_{i}'] = layer.weights
                params[f'conv_b_{i}'] = layer.bias
            elif hasattr(layer, 'W'):
                params[f'fc_w_{i}'] = layer.W
                params[f'fc_b_{i}'] = layer.b
        
        with open(filename, 'wb') as f:
            pickle.dump(params, f)
        print(f'Modelo guardado en: {filename}')

    """Carga los pesos del modelo desde un archivo pickle."""
    def load_model(self, filename):
        with open(filename, 'rb') as f:
            params = pickle.load(f)
        
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'weights'):
                layer.weights = params[f'conv_w_{i}']
                layer.bias = params[f'conv_b_{i}']
            elif hasattr(layer, 'W'):
                layer.W = params[f'fc_w_{i}']
                layer.b = params[f'fc_b_{i}']
        print(f'Modelo cargado desde: {filename}')
        
    def visualize_prediction(self, image_arr_normalized, probs, class_names):
        """Muestra la imagen, la predicción y las probabilidades de clase."""
        
        # 1. Preparación de Datos
        # Imagen: Aseguramos que sea 2D (Alto, Ancho)
        img_display = image_arr_normalized.squeeze() 
        
        # Probabilidades: Aseguramos que sea 1D
        probs_1d = probs.flatten() # <--- Usar flatten() para seguridad
        
        # Obtener la predicción y la confianza
        pred_idx = np.argmax(probs_1d)
        max_conf = probs_1d[pred_idx]
        pred_class = class_names[pred_idx]
        
        # 2. Configurar el gráfico
        fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(10, 5))
        
        # --- GRÁFICO DE IMAGEN (Eje Izquierdo) ---
        # Usar img_display (formato H, W)
        ax_img.imshow(img_display, cmap='gray') 
        ax_img.set_title("Imagen a Clasificar")
        ax_img.axis('off')
        
        # --- GRÁFICO DE BARRAS (Eje Derecho) ---
        y_pos = np.arange(len(class_names))
        
        colors = ['gray'] * len(class_names)
        colors[pred_idx] = 'red' # Resaltar la clase predicha

        # Usar las probabilidades 1D
        ax_bar.barh(y_pos, probs_1d, color=colors) 
        ax_bar.set_yticks(y_pos, labels=class_names)
        ax_bar.set_xlabel('Probabilidad')
        ax_bar.set_xlim(0, 1.0)
        ax_bar.set_title('Distribución de Probabilidades')

        final_title = f'Predicción Final: {pred_class} | probabilidad que sea: {max_conf:.2%}'
        fig.suptitle(final_title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        return pred_class # Retornar la clase para el método principal
    '''
        Carga, preprocesa y predice una sola imagen.
        Requiere que el modelo haya sido entrenado o cargado.
    '''
    def predict_single_image(self, img_path):
        class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo', 'OTROS']
        umbral = 0.6
        
        if not os.path.exists(img_path):
            print(f'Error: Archivo no encontrado en la ruta: {img_path}')
            return
            
        try:
            img_size = (self.in_h, self.in_w)
            img = Image.open(img_path).convert('L').resize(img_size)
            arr = (np.array(img)/255.0 - 0.5) / 0.5
            X = arr[np.newaxis, np.newaxis, :, :] # Añadir dimensiones (N, C, H, W)
            
            # 2. Forward Pass
            _, probs = self.forward(X)
            
            # 3. Obtener la predicción
            pred_index = np.argmax(probs) #obtenemos el mayor valor de las clases predichas
            confidence = probs[0,pred_index]
            
            if confidence >= umbral:
                final_prediction = class_names[pred_index]
            else:
                final_prediction = 'Ninguno'
                
            self.visualize_prediction(X, probs, class_names)
            
            # Predicción Principal y Final
            print(f'Predicción Final: **{final_prediction}**')
            print(f'Confianza Máxima: {confidence:.2%}')
            
            print('Porcentajes de acierto')
            for i in range(5):
                print(f'   - {class_names[i]}: {probs[0,i]:.2%}')
        except Exception as e:
            print(f'sError durante la predicción: {e}')

    