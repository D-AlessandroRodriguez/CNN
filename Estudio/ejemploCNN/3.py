import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os 
import time
import pickle
import json

# ==================== 1. UTILIDADES MATEMÁTICAS ====================
def relu(x):
    return np.maximum(0, x)

def relu_der(x):
    return (x > 0).astype(x.dtype)

def softmax(x):
    ex = np.exp(x - np.max(x, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)

def cross_entropy_loss(probs, targets):
    m = targets.shape[0]
    log_likelihood = -np.log(np.sum(probs * targets, axis=1) + 1e-12)
    return np.sum(log_likelihood) / m

# ==================== 2. CAPAS (CON MATEMÁTICA CORREGIDA) ====================
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding='same'):
        self.in_c = in_channels
        self.out_c = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        # Inicialización He
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.b = np.zeros((out_channels,))
        self.x_padded = None
        self.x = None

    def pad(self, x):
        if self.padding == 'same':
            pad_h = (self.k - 1) // 2
            pad_w = (self.k - 1) // 2
            return np.pad(x, ((0,0),(0,0),(pad_h,pad_h),(pad_w,pad_w)), mode='constant')
        return x

    def forward(self, x):
        self.x = x
        batch, c, h, w = x.shape
        x_p = self.pad(x)
        self.x_padded = x_p
        kh, kw, sh, sw = self.k, self.k, self.stride, self.stride
        
        if self.padding == 'same':
            out_h = (h + 2*((kh-1)//2) - kh) // sh + 1
            out_w = (w + 2*((kw-1)//2) - kw) // sw + 1
        else:
            out_h = (h - kh) // sh + 1
            out_w = (w - kw) // sw + 1
            
        out = np.zeros((batch, self.out_c, out_h, out_w))
        
        # Convolución manual
        for n in range(batch):
            for f in range(self.out_c):
                for i in range(out_h):
                    for j in range(out_w):
                        i0, j0 = i * sh, j * sw
                        region = x_p[n, :, i0:i0+kh, j0:j0+kw]
                        out[n, f, i, j] = np.sum(region * self.W[f]) + self.b[f]
        return out

    def backward(self, d_out, lr):
        x_p = self.x_padded
        batch, _, _, _ = x_p.shape
        kh, kw, sh, sw = self.k, self.k, self.stride, self.stride
        _, _, out_h, out_w = d_out.shape

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dx_p = np.zeros_like(x_p)

        for n in range(batch):
            for f in range(self.out_c):
                db[f] += np.sum(d_out[n, f])
                for i in range(out_h):
                    for j in range(out_w):
                        i0, j0 = i * sh, j * sw
                        region = x_p[n, :, i0:i0+kh, j0:j0+kw]
                        grad = d_out[n, f, i, j]
                        dW[f] += grad * region
                        dx_p[n, :, i0:i0+kh, j0:j0+kw] += grad * self.W[f]

        if self.padding == 'same':
            pad_h = (self.k - 1) // 2
            pad_w = (self.k - 1) // 2
            dx = dx_p[:, :, pad_h:pad_h + self.x.shape[2], pad_w:pad_w + self.x.shape[3]]
        else:
            dx = dx_p

        self.W -= lr * dW
        self.b -= lr * db
        return dx

class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride
        self.mask = None
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape
        b, c, h, w = x.shape
        ph, pw, sh, sw = self.size, self.size, self.stride, self.stride
        out_h = (h - ph) // sh + 1
        out_w = (w - pw) // sw + 1
        
        out = np.zeros((b, c, out_h, out_w))
        self.mask = np.zeros_like(x)
        
        for n in range(b):
            for ch in range(c):
                for i in range(out_h):
                    for j in range(out_w):
                        i0, j0 = i * sh, j * sw
                        patch = x[n, ch, i0:i0+ph, j0:j0+pw]
                        max_val = np.max(patch)
                        out[n, ch, i, j] = max_val
                        self.mask[n, ch, i0:i0+ph, j0:j0+pw] = (patch == max_val)
        return out

    def backward(self, d_out):
        b, c, out_h, out_w = d_out.shape
        dx = np.zeros(self.input_shape)
        for n in range(b):
            for ch in range(c):
                for i in range(out_h):
                    for j in range(out_w):
                        i0, j0 = i * self.stride, j * self.stride
                        dx[n, ch, i0:i0+self.size, j0:j0+self.size] += (
                            d_out[n, ch, i, j] * self.mask[n, ch, i0:i0+self.size, j0:j0+self.size]
                        )
        return dx

class Flatten:
    def __init__(self): self.input_shape = None
    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)
    def backward(self, dout): return dout.reshape(self.input_shape)

class FCLayer:
    def __init__(self, in_dim, out_dim, activation='relu'):
        self.W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros((1, out_dim))
        self.activation = activation
        self.x = None
        self.z = None

    def forward(self, x):
        self.x = x
        self.z = np.dot(x, self.W) + self.b
        return relu(self.z) if self.activation == 'relu' else self.z

    def backward(self, dout, lr):
        dz = dout * relu_der(self.z) if self.activation == 'relu' else dout
        dW = np.dot(self.x.T, dz)
        db = np.sum(dz, axis=0, keepdims=True)
        dx = np.dot(dz, self.W.T)
        self.W -= lr * dW
        self.b -= lr * db
        return dx

# ==================== 3. CNN COMPLETA (SIN VISUALES) ====================
class SimpleCNN:
    def __init__(self, input_shape=(1, 100, 100), n_classes=6):
        self.in_c, self.H, self.W = input_shape
        
        # Arquitectura
        self.conv1 = Conv2D(self.in_c, 8, kernel_size=3, stride=1, padding='same')
        self.pool1 = MaxPool2D(2, 2)
        self.conv2 = Conv2D(8, 16, kernel_size=3, stride=1, padding='same')
        self.pool2 = MaxPool2D(2, 2)
        self.flatten = Flatten()
        
        # Calcular tamaño flatten automáticamente
        self.flatten_size = self._calculate_flatten_size()
        
        self.fc1 = FCLayer(self.flatten_size, 64, activation='relu')
        self.fc2 = FCLayer(64, n_classes, activation='linear')
        
        self.activations = {}
        self.class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo', 'ninguna']

    def _calculate_flatten_size(self):
        dummy = np.zeros((1, self.in_c, self.H, self.W))
        x = self.pool1.forward(self.conv1.forward(dummy))
        x = self.pool2.forward(self.conv2.forward(x))
        return x.size

    def forward(self, x):
        if x.ndim == 3: x = x[np.newaxis, :, :, :]
        elif x.ndim == 2: x = x[np.newaxis, np.newaxis, :, :]
            
        conv1 = self.conv1.forward(x)
        pool1 = self.pool1.forward(relu(conv1))
        conv2 = self.conv2.forward(pool1)
        pool2 = self.pool2.forward(relu(conv2))
        
        flat = self.flatten.forward(pool2)
        fc1 = self.fc1.forward(flat)
        logits = self.fc2.forward(fc1)
        probs = softmax(logits)
        
        self.activations = {'conv1': conv1, 'conv2': conv2}
        return logits, probs

    def backward(self, probs, targets, lr):
        batch = targets.shape[0]
        d_logits = (probs - targets) / batch
        
        d_fc1 = self.fc2.backward(d_logits, lr)
        d_flat = self.fc1.backward(d_fc1, lr)
        d_pool2 = self.flatten.backward(d_flat)
        d_relu2 = self.pool2.backward(d_pool2)
        d_conv2 = d_relu2 * relu_der(self.activations['conv2'])
        d_pool1 = self.conv2.backward(d_conv2, lr)
        d_relu1 = self.pool1.backward(d_pool1)
        d_conv1 = d_relu1 * relu_der(self.activations['conv1'])
        _ = self.conv1.backward(d_conv1, lr)

    def predict(self, x, confidence_threshold=0.3):
        _, probs = self.forward(x)
        preds = np.argmax(probs, axis=1)
        max_conf = np.max(probs, axis=1)
        return np.where(max_conf < confidence_threshold, 5, preds), probs

    # ========== MÉTODOS PARA GUARDAR Y CARGAR ==========
    def save_model(self, filepath):
        model_data = {
            'conv1_W': self.conv1.W,
            'conv1_b': self.conv1.b,
            'conv2_W': self.conv2.W,
            'conv2_b': self.conv2.b,
            'fc1_W': self.fc1.W,
            'fc1_b': self.fc1.b,
            'fc2_W': self.fc2.W,
            'fc2_b': self.fc2.b,
            'input_shape': (self.in_c, self.H, self.W),
            'n_classes': len(self.class_names),
            'class_names': self.class_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"✅ Modelo guardado en: {filepath}")

    def load_model(self, filepath):
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            if model_data['input_shape'] != (self.in_c, self.H, self.W):
                print("⚠️  Advertencia: El shape de entrada no coincide")
            
            self.conv1.W = model_data['conv1_W']
            self.conv1.b = model_data['conv1_b']
            self.conv2.W = model_data['conv2_W']
            self.conv2.b = model_data['conv2_b']
            self.fc1.W = model_data['fc1_W']
            self.fc1.b = model_data['fc1_b']
            self.fc2.W = model_data['fc2_W']
            self.fc2.b = model_data['fc2_b']
            
            self.class_names = model_data['class_names']
            print(f"✅ Modelo cargado desde: {filepath}")
            
        except Exception as e:
            print(f"❌ Error cargando modelo: {e}")

    # ========== MÉTODO DE PREDICCIÓN SOLO CONSOLA ==========
    def predict_console(self, image_path, confidence_threshold=0.3, real_class=None):
        """Predice una imagen y muestra resultados solo en consola"""
        try:
            # 1. Cargar y preprocesar imagen
            img = Image.open(image_path).convert('L')
            img = img.resize((self.W, self.H))
            img_arr = np.array(img, dtype=np.float32)
            img_arr = (img_arr / 255.0 - 0.5) / 0.5
            
            # 2. Predecir
            _, probs = self.forward(img_arr)
            probs = probs[0]
            
            pred_idx = np.argmax(probs)
            confidence = probs[pred_idx]
            
            final_label = self.class_names[pred_idx]
            if confidence < confidence_threshold:
                final_label = "ninguna"
                
            # 3. Mostrar resultados en consola
            print("\n" + "="*60)
            print(f"📊 RESULTADOS DE PREDICCIÓN")
            print("="*60)
            print(f"🖼️  Imagen: {os.path.basename(image_path)}")
            
            # Mostrar valor real si está disponible
            if real_class is not None:
                real_label = self.class_names[real_class] if isinstance(real_class, int) else real_class
                print(f"✅ Valor real: {real_label}")
            
            print(f"🎯 Clase predicha: {final_label.upper()}")
            print(f"📈 Confianza: {confidence:.2%}")
            print(f"🔍 Umbral usado: {confidence_threshold}")
            
            # 4. Mostrar array completo de predicciones
            print(f"\n🔢 ARRAY COMPLETO DE PREDICCIONES:")
            print("-" * 40)
            print("Clase        | Probabilidad | Valor")
            print("-" * 40)
            for i, (class_name, prob) in enumerate(zip(self.class_names, probs)):
                pred_marker = "← PRED" if i == pred_idx else ""
                real_marker = "← REAL" if real_class is not None and (
                    (isinstance(real_class, int) and i == real_class) or 
                    (isinstance(real_class, str) and class_name == real_class)
                ) else ""
                markers = f"{pred_marker} {real_marker}".strip()
                print(f"{class_name:10} | {prob:11.4f} | {prob:6.2%} {markers}")
            
            # 5. Mostrar probabilidades formateadas
            print(f"\n📋 PROBABILIDADES POR CLASE:")
            print("-" * 35)
            for i, (class_name, prob) in enumerate(zip(self.class_names, probs)):
                indicator = ""
                if i == pred_idx:
                    indicator = " ← PREDICCIÓN"
                if real_class is not None:
                    if (isinstance(real_class, int) and i == real_class) or (isinstance(real_class, str) and class_name == real_class):
                        indicator += " ← REAL"
                print(f"  {class_name:10}: {prob:6.2%}{indicator}")
            
            # 6. Resumen de evaluación
            if real_class is not None:
                real_label = self.class_names[real_class] if isinstance(real_class, int) else real_class
                es_correcto = (final_label == real_label)
                print(f"\n🎯 EVALUACIÓN: {'✅ CORRECTO' if es_correcto else '❌ INCORRECTO'}")
                if not es_correcto:
                    print(f"   Se esperaba: {real_label}")
                    print(f"   Se obtuvo: {final_label}")
            
            print("="*60)
            return final_label
            
        except Exception as e:
            print(f"❌ Error procesando imagen: {e}")
            return None

# ==================== 4. CARGA DE DATOS ====================
def load_dataset(base_path, img_size):
    X, y = [], []
    class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo']
    
    print(f"📂 Buscando imágenes en: {base_path}")
    
    for idx, name in enumerate(class_names):
        folder = os.path.join(base_path, name)
        if not os.path.exists(folder): continue
        
        files = [f for f in os.listdir(folder) if f.lower().endswith(('jpg','png','jpeg'))]
        for f in files[:10]: 
            try:
                img = Image.open(os.path.join(folder, f)).convert('L').resize(img_size)
                arr = (np.array(img)/255.0 - 0.5) / 0.5
                X.append(arr)
                y.append(idx)
            except: pass
            
    X = np.array(X)
    if len(X) > 0 and X.ndim == 3: X = X[:, np.newaxis, :, :]
    return X, np.array(y)

# ==================== 5. PROGRAMA PRINCIPAL ====================
if __name__ == "__main__":
    # ==================== CONFIGURACIÓN ACTUALIZADA ====================
    IMG_SIZE = (100, 100)
    BATCH_SIZE = 8      # ✅ BATCH SIZE = 8
    LR = 0.01           # ✅ LEARNING RATE = 0.01
    EPOCHS = 10         # ✅ ÉPOCAS = 10
    MODEL_PATH = "mi_modelo_cnn.pkl"
    
    print("⚙️  CONFIGURACIÓN DE ENTRENAMIENTO:")
    print(f"   📐 Tamaño imagen: {IMG_SIZE[0]}x{IMG_SIZE[1]}")
    print(f"   🔢 Batch size: {BATCH_SIZE}")
    print(f"   📈 Learning rate: {LR}")
    print(f"   🔁 Épocas: {EPOCHS}")
    print("="*50)
    
    # Instanciar Red
    cnn = SimpleCNN(input_shape=(1, IMG_SIZE[0], IMG_SIZE[1]), n_classes=6)
    
    # Verificar si existe modelo guardado
    if os.path.exists(MODEL_PATH):
        respuesta = input("¿Quieres cargar el modelo existente? (s/n): ")
        if respuesta.lower() == 's':
            cnn.load_model(MODEL_PATH)
            print("✅ Modelo cargado. Saltando entrenamiento.")
        else:
            # Entrenar nuevo modelo
            print("🚀 Iniciando nuevo entrenamiento...")
            path_train = "../../objetos/Animal/train"
            X, y = load_dataset(path_train, IMG_SIZE)
            
            if len(X) == 0:
                print("⚠️ No se encontraron imágenes. Generando datos falsos...")
                X = np.random.randn(40, 1, 64, 64)
                y = np.random.randint(0, 5, 40)
            else:
                print(f"✅ Se cargaron {len(X)} imágenes reales.")

            # Entrenamiento con nueva configuración
            loss_history = []
            start_time = time.time()
            
            for ep in range(EPOCHS):
                indices = np.random.permutation(len(X))
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                
                ep_loss = 0
                batches = 0
                
                for i in range(0, len(X_shuffled), BATCH_SIZE):
                    xb = X_shuffled[i:i+BATCH_SIZE]
                    yb = y_shuffled[i:i+BATCH_SIZE]
                    if len(xb) == 0: continue
                    
                    y_oh = np.zeros((len(yb), 6))
                    y_oh[np.arange(len(yb)), yb] = 1
                    
                    logits, probs = cnn.forward(xb)
                    loss = cross_entropy_loss(probs, y_oh)
                    cnn.backward(probs, y_oh, LR)
                    
                    ep_loss += loss
                    batches += 1
                    
                avg_loss = ep_loss/batches if batches > 0 else 0
                loss_history.append(avg_loss)
                print(f"   Epoch {ep+1}/{EPOCHS}: Loss = {avg_loss:.4f}")
            
            training_time = time.time() - start_time
            print(f"⏱️  Tiempo de entrenamiento: {training_time:.2f} segundos")

            # Gráfica de entrenamiento
            plt.figure(figsize=(8, 4))
            plt.plot(loss_history, marker='o', color='purple', linewidth=2)
            plt.title(f'Evolución del Loss (LR={LR}, Batch={BATCH_SIZE})')
            plt.xlabel('Época')
            plt.ylabel('Loss')
            plt.grid(True, alpha=0.3)
            plt.show()

            # Guardar modelo después del entrenamiento
            cnn.save_model(MODEL_PATH)
    else:
        # Entrenar desde cero
        print("🚀 Iniciando entrenamiento desde cero...")
        path_train = "../../objetos/Animal/train"
        X, y = load_dataset(path_train, IMG_SIZE)
        
        if len(X) == 0:
            print("⚠️ No se encontraron imágenes. Generando datos falsos...")
            X = np.random.randn(40, 1, 64, 64)
            y = np.random.randint(0, 5, 40)
        else:
            print(f"✅ Se cargaron {len(X)} imágenes reales.")

        # Entrenamiento con nueva configuración
        loss_history = []
        start_time = time.time()
        
        for ep in range(EPOCHS):
            indices = np.random.permutation(len(X))
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            ep_loss = 0
            batches = 0
            
            for i in range(0, len(X_shuffled), BATCH_SIZE):
                xb = X_shuffled[i:i+BATCH_SIZE]
                yb = y_shuffled[i:i+BATCH_SIZE]
                if len(xb) == 0: continue
                
                y_oh = np.zeros((len(yb), 6))
                y_oh[np.arange(len(yb)), yb] = 1
                
                logits, probs = cnn.forward(xb)
                loss = cross_entropy_loss(probs, y_oh)
                cnn.backward(probs, y_oh, LR)
                
                ep_loss += loss
                batches += 1
                
            avg_loss = ep_loss/batches if batches > 0 else 0
            loss_history.append(avg_loss)
            print(f"   Epoch {ep+1}/{EPOCHS}: Loss = {avg_loss:.4f}")
        
        training_time = time.time() - start_time
        print(f"⏱️  Tiempo de entrenamiento: {training_time:.2f} segundos")

        # Gráfica de entrenamiento
        plt.figure(figsize=(8, 4))
        plt.plot(loss_history, marker='o', color='purple', linewidth=2)
        plt.title(f'Evolución del Loss (LR={LR}, Batch={BATCH_SIZE})')
        plt.xlabel('Época')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.show()

        # Guardar modelo
        cnn.save_model(MODEL_PATH)

    print("\n✅ Modelo listo para usar.")
    print("="*60)
    
    # PREDECIR IMÁGENES DEL ENTRENAMIENTO (SOLO CONSOLA)
    if 'X' in locals() and len(X) > 0:
        print("🔍 PREDICIENDO IMÁGENES DEL ENTRENAMIENTO")
        print("="*60)
        
        # Predecir las primeras 3 imágenes del entrenamiento
        for i in range(min(3, len(X))):
            # Guardar temporalmente la imagen para predecirla
            img_array = X[i, 0]
            img_array = ((img_array * 0.5) + 0.5) * 255
            img_array = img_array.astype(np.uint8)
            temp_path = f"temp_entrenamiento_{i}.jpg"
            Image.fromarray(img_array).save(temp_path)
            
            # Predecir usando el método de consola (pasando la clase real)
            real_class = y[i]  # Esta es la clase real (0-4)
            real_class_name = cnn.class_names[real_class]
            print(f"\n📸 Imagen {i+1} del entrenamiento")
            cnn.predict_console(temp_path, confidence_threshold=0.3, real_class=real_class)
            
            # Limpiar archivo temporal
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    # PREDECIR IMAGEN ESPECÍFICA
    imagen_especifica = "../../objetos/Animal/val/leon/leon1.jpg"
    if os.path.exists(imagen_especifica):
        print("\n🎯 PREDICIENDO IMAGEN ESPECÍFICA")
        print("="*60)
        # Para imágenes específicas, podemos pasar la clase real si la conocemos
        # En este caso, sabemos que es un león (clase 3)
        cnn.predict_console(imagen_especifica, confidence_threshold=0.3, real_class="leon")