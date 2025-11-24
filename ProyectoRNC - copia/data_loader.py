import os
import numpy as np
from PIL import Image

"""
    Carga imágenes pero con un LÍMITE por clase para ahorrar memoria y tiempo.
    max_images: Cantidad de fotos a cargar por cada animal (ej. 30).
"""
def load_dataset(base_path, img_size, max_images=30):

    X, y = [], []
    class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo']
    
    if not os.path.exists(base_path):
        print('Error: La ruta no existe.')
        return np.array([]), np.array([])

    for idx, name in enumerate(class_names):
        folder = os.path.join(base_path, name)
        if not os.path.exists(folder): continue
        
        files = [f for f in os.listdir(folder) if f.lower().endswith(('jpg','png','jpeg'))]
        
        # Solo tomamos las primeras 'max_images'
        files = files[:max_images] 
        
        count = 0
        for f in files: 
            try:
                img_path = os.path.join(folder, f)
                img = Image.open(img_path).convert('L').resize(img_size)
                # Normalización (-1 a 1)
                arr = (np.array(img)/255.0 - 0.5) / 0.5
                X.append(arr)
                y.append(idx)
                count += 1
            except Exception as e:
                pass
        print(f"   -> {name}: {count} cargadas.")
            
    X = np.array(X)
    if len(X) > 0 and X.ndim == 3: 
        X = X[:, np.newaxis, :, :]
        
    return X, np.array(y)