from PIL import Image
import os
import numpy as np

class Imagen:
    def __init__(self):
        pass
        self.IMG_HEIGHT = 600
        self.IMG_WIDTH = 700
        self.NUM_CLASSES = 5  # 5 personas
        self.BATCH_SIZE = 32
    
    def redimensionar_imagenes_pil(self, input_folder, output_folder):
        """
        Redimensiona imágenes usando PIL
        """
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        
        for filename in os.listdir(input_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                # Leer imagen
                img_path = os.path.join(input_folder, filename)
                img = Image.open(img_path)
                
                # Redimensionar
                img_resized = img.resize((self.IMG_WIDTH, self.IMG_HEIGHT), Image.Resampling.LANCZOS)
                
                # Guardar
                output_path = os.path.join(output_folder, filename)
                img_resized.save(output_path)
                print(f"Imagen redimensionada: {filename}")
        return filename;

    # Uso
img = Imagen()
img.redimensionar_imagenes_pil('..\objetos\cesar\origin', '..\objetos\cesar\imagenes_700x600')