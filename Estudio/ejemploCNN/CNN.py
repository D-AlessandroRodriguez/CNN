import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os 
import time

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
        # NOTA: Aquí está la corrección. NO dividimos por batch_inv.
        # Solo usamos lr porque d_out ya viene promediado.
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
        # NOTA: Corrección aplicada aquí también. No dividimos por batch.
        dW = np.dot(self.x.T, dz)
        db = np.sum(dz, axis=0, keepdims=True)
        dx = np.dot(dz, self.W.T)
        self.W -= lr * dW
        self.b -= lr * db
        return dx

# ==================== 3. CNN COMPLETA (CON VISUALES) ====================
class VisualCNN:
    def __init__(self, input_shape=(1, 64, 64), n_classes=6):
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
        # ÚNICA división por batch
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

    # ========== MÉTODOS VISUALES RESTAURADOS ==========
    def predict_single_image(self, image_path, confidence_threshold=0.3):
        """Predice una imagen y muestra gráficos"""
        try:
            # 1. Cargar
            img = Image.open(image_path).convert('L')
            original_img = img.copy()
            
            # 2. Preprocesar (Resize al tamaño de la red)
            img = img.resize((self.W, self.H))
            img_arr = np.array(img, dtype=np.float32)
            # Normalizar igual que en el entrenamiento (-1 a 1)
            img_arr = (img_arr / 255.0 - 0.5) / 0.5
            
            # 3. Predecir
            _, probs = self.forward(img_arr)
            probs = probs[0] # Sacar del batch
            
            pred_idx = np.argmax(probs)
            confidence = probs[pred_idx]
            
            final_label = self.class_names[pred_idx]
            if confidence < confidence_threshold:
                final_label = "ninguna"
                
            # 4. Mostrar Resultados (Visualización)
            print("\n" + "="*50)
            print(f"🖼️  Imagen: {os.path.basename(image_path)}")
            print(f"🤖 Predicción: {final_label.upper()}")
            print(f"📊 Confianza: {confidence:.2%}")
            print("="*50)
            
            self._plot_prediction(original_img, probs, final_label, confidence, confidence_threshold)
            return final_label
            
        except Exception as e:
            print(f"❌ Error leyendo imagen: {e}")
            return None

    def _plot_prediction(self, img, probs, label, conf, threshold):
        """Genera la gráfica Matplotlib con la imagen y las barras"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Imagen
        ax1.imshow(img, cmap='gray')
        ax1.set_title(f"Resultado: {label}\n({conf:.1%})", fontsize=14, color='blue')
        ax1.axis('off')
        
        # Barras
        colors = ['lightgray'] * 6
        max_idx = np.argmax(probs)
        colors[max_idx] = 'green' if probs[max_idx] >= threshold else 'red'
        
        bars = ax2.bar(self.class_names, probs, color=colors)
        ax2.axhline(y=threshold, color='orange', linestyle='--', label=f'Umbral ({threshold})')
        ax2.set_ylim(0, 1)
        ax2.set_title("Probabilidades por Clase")
        ax2.legend()
        
        # Etiquetas en barras
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()

# ==================== 4. CARGA DE DATOS ====================
def load_dataset(base_path, img_size):
    X, y = [], []
    class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo']
    
    print(f"📂 Buscando imágenes en: {base_path}")
    
    for idx, name in enumerate(class_names):
        folder = os.path.join(base_path, name)
        if not os.path.exists(folder): continue
        
        files = [f for f in os.listdir(folder) if f.lower().endswith(('jpg','png','jpeg'))]
        # Cargamos solo 15 por clase para que sea rápido (ajustable)
        for f in files[:5]: 
            try:
                img = Image.open(os.path.join(folder, f)).convert('L').resize(img_size)
                # Normalización (-1 a 1)
                arr = (np.array(img)/255.0 - 0.5) / 0.5
                X.append(arr)
                y.append(idx)
            except: pass
            
    X = np.array(X)
    if len(X) > 0 and X.ndim == 3: X = X[:, np.newaxis, :, :]
    return X, np.array(y)

# ==================== 5. PROGRAMA PRINCIPAL ====================
if __name__ == "__main__":
    # Configuración Global
    IMG_SIZE = (64, 64)  # Tamaño unificado para evitar errores
    BATCH_SIZE = 8
    LR = 0.01 
    
    # Cargar Datos
    path_train = "../../objetos/Animal/train"
    X, y = load_dataset(path_train, IMG_SIZE)
    
    if len(X) == 0:
        print("⚠️ No se encontraron imágenes. Generando datos falsos para demostración...")
        X = np.random.randn(40, 1, 64, 64)
        y = np.random.randint(0, 5, 40)
    else:
        print(f"✅ Se cargaron {len(X)} imágenes reales.")

    # Instanciar Red
    cnn = VisualCNN(input_shape=(1, IMG_SIZE[0], IMG_SIZE[1]), n_classes=6)
    
    # Entrenamiento Visual
    print("\n🚀 Iniciando Entrenamiento...")
    loss_history = []
    
    for ep in range(15): # 8 Épocas
        indices = np.random.permutation(len(X))
        X, y = X[indices], y[indices]
        
        ep_loss = 0
        batches = 0
        
        for i in range(0, len(X), BATCH_SIZE):
            xb = X[i:i+BATCH_SIZE]
            yb = y[i:i+BATCH_SIZE]
            if len(xb) == 0: continue
            
            # One Hot
            y_oh = np.zeros((len(yb), 6))
            y_oh[np.arange(len(yb)), yb] = 1
            
            # Train step
            logits, probs = cnn.forward(xb)
            loss = cross_entropy_loss(probs, y_oh)
            cnn.backward(probs, y_oh, LR)
            
            ep_loss += loss
            batches += 1
            
        avg_loss = ep_loss/batches
        loss_history.append(avg_loss)
        print(f"   Epoca {ep+1}: Loss = {avg_loss:.4f}")

    # Gráfica de entrenamiento
    plt.figure(figsize=(8, 3))
    plt.plot(loss_history, marker='o', color='purple')
    plt.title("Evolución del Error (Loss)")
    plt.grid(True)
    plt.show()

    print("\n✅ Modelo entrenado y listo.")
    print("="*60)
    print("🧪 MODO PRUEBA VISUAL")
    print("="*60)
    
    # PRUEBA AUTOMÁTICA: Tomamos una imagen del set de entrenamiento para probar
    # (En la vida real usarías una imagen nueva)
    if len(X) > 0:
        # Guardamos temporalmente una imagen para simular cargarla de disco
        sample_img = X[0, 0] # Primera imagen
        # Deshacemos la normalización para guardarla bien
        sample_img_save = ((sample_img * 0.5) + 0.5) * 255
        sample_img_pil = Image.fromarray(sample_img_save.astype(np.uint8))
        sample_img_pil.save("temp_test_image.jpg")
        
        print("Probando con una imagen de ejemplo...")
        cnn.predict_single_image("temp_test_image.jpg", confidence_threshold=0.5)
        
        # Limpieza
        if os.path.exists("temp_test_image.jpg"):
            os.remove("temp_test_image.jpg")
            
    # SI TIENES UNA IMAGEN PROPIA, DESCOMENTA ESTO:
    ruta = "mi_foto_de_perro.jpg"
    if os.path.exists(ruta):
        cnn.predict_single_image(ruta)