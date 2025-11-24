#import clases
import CNN_DesdeCero


#import librerias
import numpy as pd

# 1. Cargar y preprocesar datos
def cargar_imagen(ruta, tamaño=(64, 64)):
    img = Image.open(ruta).convert('RGB')
    img = img.resize(tamaño)
    return np.array(img) / 255.0  # Normalizar a [0,1]

# 2. Crear y entrenar modelo
cnn = CNN_DesdeCero(input_shape=(64, 64, 3), num_classes=5)
clasificador = ClasificadorCNN(umbral_confianza=0.7)
entrenador = EntrenadorCNN(cnn, learning_rate=0.001)

# 3. Entrenar (con datos de ejemplo)
# X_train, y_train = cargar_tus_datos()
# historial = entrenador.entrenar(X_train, y_train, epochs=100)

# 4. Evaluar con nueva imagen
def clasificar_imagen(ruta_imagen):
    imagen = cargar_imagen(ruta_imagen)
    imagen = np.expand_dims(imagen, axis=0)  # Añadir dimensión batch
    
    resultado = clasificador.predecir(imagen)[0]
    
    if resultado['es_nueva']:
        return f"❌ NINGUNA DE LAS ANTERIORES (confianza: {resultado['confianza']:.2f})"
    else:
        return f"✅ Clase {resultado['clase']} (confianza: {resultado['confianza']:.2f})"

# Ejemplo de uso
# print(clasificar_imagen("nueva_imagen.jpg"))