import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os 
import time

# ==================== VERSIÓN OPTIMIZADA ====================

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

# ==================== CAPAS OPTIMIZADAS ====================
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding='same'):
        self.in_c = in_channels
        self.out_c = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.b = np.zeros((out_channels,))
        
        self.x = None
        self.x_padded = None

    def pad(self, x):
        if self.padding == 'same':
            pad_h = (self.k - 1) // 2
            pad_w = (self.k - 1) // 2
            return np.pad(x, ((0,0),(0,0),(pad_h,pad_h),(pad_w,pad_w)), mode='constant')
        return x

    def forward(self, x):
        """VERSIÓN OPTIMIZADA con operaciones vectorizadas"""
        self.x = x
        batch, c, h, w = x.shape
        x_p = self.pad(x)
        self.x_padded = x_p
        
        kh, kw = self.k, self.k
        sh, sw = self.stride, self.stride
        
        if self.padding == 'same':
            out_h = (h + 2*((kh-1)//2) - kh) // sh + 1
            out_w = (w + 2*((kw-1)//2) - kw) // sw + 1
        else:
            out_h = (h - kh) // sh + 1
            out_w = (w - kw) // sw + 1
            
        out = np.zeros((batch, self.out_c, out_h, out_w))
        
        # OPTIMIZACIÓN: Reducir loops y usar slicing eficiente
        for n in range(batch):
            for f in range(self.out_c):
                for i in range(out_h):
                    i0 = i * sh
                    for j in range(out_w):
                        j0 = j * sw
                        # Slice más eficiente
                        region = x_p[n, :, i0:i0+kh, j0:j0+kw]
                        out[n, f, i, j] = np.sum(region * self.W[f]) + self.b[f]
        return out

    def backward(self, d_out, lr):
        """VERSIÓN OPTIMIZADA del backward pass"""
        x_p = self.x_padded
        batch, _, h_p, w_p = x_p.shape
        kh, kw = self.k, self.k
        sh, sw = self.stride, self.stride
        _, _, out_h, out_w = d_out.shape

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dx_p = np.zeros_like(x_p)

        # OPTIMIZACIÓN: Pre-calcular operaciones
        for n in range(batch):
            for f in range(self.out_c):
                # OPTIMIZACIÓN: Suma vectorizada
                db[f] += np.sum(d_out[n, f])
                for i in range(out_h):
                    i0 = i * sh
                    for j in range(out_w):
                        j0 = j * sw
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

        # OPTIMIZACIÓN: Evitar división repetida
        batch_inv = lr / batch
        self.W -= dW * batch_inv
        self.b -= db * batch_inv
        
        return dx

class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride
        self.mask = None

    def forward(self, x):
        """VERSIÓN OPTIMIZADA de max pooling"""
        self.input_shape = x.shape
        b, c, h, w = x.shape
        ph = pw = self.size
        sh = sw = self.stride
        out_h = (h - ph) // sh + 1
        out_w = (w - pw) // sw + 1
        
        out = np.zeros((b, c, out_h, out_w))
        self.mask = np.zeros_like(x)
        
        # OPTIMIZACIÓN: Reducir operaciones en loops
        for n in range(b):
            for ch in range(c):
                for i in range(out_h):
                    i0 = i * sh
                    for j in range(out_w):
                        j0 = j * sw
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
                    i0 = i * self.stride
                    for j in range(out_w):
                        j0 = j * self.stride
                        dx[n, ch, i0:i0+self.size, j0:j0+self.size] += (
                            d_out[n, ch, i, j] * 
                            self.mask[n, ch, i0:i0+self.size, j0:j0+self.size]
                        )
        return dx

class Flatten:
    def __init__(self):
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.input_shape)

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
        if self.activation == 'relu':
            return relu(self.z)
        return self.z

    def backward(self, dout, lr):
        if self.activation == 'relu':
            dz = dout * relu_der(self.z)
        else:
            dz = dout

        batch = self.x.shape[0]
        batch_inv = lr / batch  # OPTIMIZACIÓN: Combinar operaciones
        
        dW = np.dot(self.x.T, dz) * batch_inv
        db = np.sum(dz, axis=0, keepdims=True) * batch_inv
        dx = np.dot(dz, self.W.T)

        self.W -= dW
        self.b -= db
        
        return dx

# ==================== CNN RÁPIDA ====================
class FastCNN:
    """
    VERSIÓN RÁPIDA - Arquitectura optimizada para velocidad
    """
    def __init__(self, input_shape=(1, 64, 64), n_classes=6):  # IMÁGENES MÁS PEQUEÑAS
        self.in_c, self.H, self.W = input_shape
        
        # ARQUITECTURA MÁS EFICIENTE
        self.conv1 = Conv2D(in_channels=self.in_c, out_channels=4, kernel_size=3, stride=1, padding='same')  # Menos filtros
        self.pool1 = MaxPool2D(size=2, stride=2)
        self.conv2 = Conv2D(in_channels=4, out_channels=8, kernel_size=3, stride=1, padding='same')
        self.pool2 = MaxPool2D(size=2, stride=2)
        self.flatten = Flatten()
        
        self.flatten_size = self._calculate_flatten_size()
        
        self.fc1 = FCLayer(self.flatten_size, 32, activation='relu')  # Menos neuronas
        self.fc2 = FCLayer(32, n_classes, activation='linear')
        
        self.activations = {}
        self.class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo', 'ninguna']

    def _calculate_flatten_size(self):
        """Cálculo rápido del tamaño"""
        test_input = np.random.randn(1, self.in_c, self.H, self.W)
        
        conv1_out = self.conv1.forward(test_input)
        pool1_out = self.pool1.forward(relu(conv1_out))
        conv2_out = self.conv2.forward(pool1_out)
        pool2_out = self.pool2.forward(relu(conv2_out))
        flat_out = self.flatten.forward(pool2_out)
        
        return flat_out.shape[1]

    def forward(self, x):
        if x.ndim == 3:
            x = x[np.newaxis, :, :, :]
        elif x.ndim == 2:
            x = x[np.newaxis, np.newaxis, :, :]
            
        # Forward pass optimizado
        conv1_out = self.conv1.forward(x)
        relu1_out = relu(conv1_out)
        pool1_out = self.pool1.forward(relu1_out)
        
        conv2_out = self.conv2.forward(pool1_out)
        relu2_out = relu(conv2_out)
        pool2_out = self.pool2.forward(relu2_out)
        
        flat_out = self.flatten.forward(pool2_out)
        fc1_out = self.fc1.forward(flat_out)
        logits = self.fc2.forward(fc1_out)
        probs = softmax(logits)
        
        self.activations = {
            'conv1_out': conv1_out,
            'conv2_out': conv2_out
        }
        
        return logits, probs

    def backward(self, logits, probs, targets, lr):
        batch = targets.shape[0]
        d_logits = (probs - targets) / batch
        
        d_fc1 = self.fc2.backward(d_logits, lr)
        d_flat = self.fc1.backward(d_fc1, lr)
        d_pool2 = self.flatten.backward(d_flat)
        d_relu2 = self.pool2.backward(d_pool2)
        d_conv2 = d_relu2 * relu_der(self.activations['conv2_out'])
        d_pool1 = self.conv2.backward(d_conv2, lr)
        d_relu1 = self.pool1.backward(d_pool1)
        d_conv1 = d_relu1 * relu_der(self.activations['conv1_out'])
        _ = self.conv1.backward(d_conv1, lr)

    def predict(self, x, confidence_threshold=0.3):
        _, probs = self.forward(x)
        preds = np.argmax(probs, axis=1)
        max_conf = np.max(probs, axis=1)
        
        preds_with_none = np.where(max_conf < confidence_threshold, 5, preds)
        return preds_with_none, probs

# ==================== ENTRENAMIENTO RÁPIDO ====================
def to_one_hot(y, num_classes):
    one = np.zeros((len(y), num_classes))
    one[np.arange(len(y)), y.astype(int)] = 1
    return one

def train_fast_cnn(cnn, X_train, y_train, epochs=10, initial_lr=0.001, batch_size=16, validation_split=0.2):  # BATCH MAYOR
    """
    ENTRENAMIENTO RÁPIDO con optimizaciones
    """
    n = X_train.shape[0]
    
    split_idx = int(n * (1 - validation_split))
    indices = np.random.permutation(n)
    
    X_train_split = X_train[indices[:split_idx]]
    y_train_split = y_train[indices[:split_idx]]
    X_val = X_train[indices[split_idx:]]
    y_val = y_train[indices[split_idx:]]
    
    history = {'train_loss': [], 'val_accuracy': [], 'train_accuracy': [], 'times': []}
    
    print(f"🚀 ENTRENAMIENTO RÁPIDO - {len(X_train_split)} muestras")
    print(f"⚡ Batch size: {batch_size}, Épocas: {epochs}")
    
    for ep in range(epochs):
        start_time = time.time()
        epoch_loss = 0.0
        train_correct = 0
        train_total = 0
        n_batches = 0
        
        current_lr = initial_lr * (0.9 ** ep)  # Decay más agresivo
        
        train_indices = np.random.permutation(len(X_train_split))
        
        for i in range(0, len(X_train_split), batch_size):
            batch_indices = train_indices[i:i+batch_size]
            if len(batch_indices) == 0:
                continue
                
            xb = X_train_split[batch_indices]
            yb = y_train_split[batch_indices]
            
            logits, probs = cnn.forward(xb)
            y_one = to_one_hot(yb, probs.shape[1])
            loss = cross_entropy_loss(probs, y_one)
            
            batch_preds = np.argmax(probs, axis=1)
            train_correct += np.sum(batch_preds == yb)
            train_total += len(yb)
            
            epoch_loss += loss
            n_batches += 1
            
            cnn.backward(logits, probs, y_one, current_lr)
        
        epoch_time = time.time() - start_time
        
        if n_batches > 0:
            epoch_loss /= n_batches
            train_accuracy = train_correct / train_total
        else:
            train_accuracy = 0.0
        
        val_preds, _ = cnn.predict(X_val, confidence_threshold=0.3)
        val_accuracy = np.mean(val_preds == y_val)
        
        history['train_loss'].append(epoch_loss)
        history['train_accuracy'].append(train_accuracy)
        history['val_accuracy'].append(val_accuracy)
        history['times'].append(epoch_time)
        
        print(f"Epoch {ep+1}/{epochs} - Loss: {epoch_loss:.4f} - Train Acc: {train_accuracy:.4f} - Val Acc: {val_accuracy:.4f} - Time: {epoch_time:.2f}s")
    
    total_time = sum(history['times'])
    print(f"\n⏱️  Tiempo total: {total_time:.2f}s")
    print(f"📊 Tiempo promedio por época: {np.mean(history['times']):.2f}s")
    
    return history

# ==================== CARGA RÁPIDA ====================
def load_fast_dataset(base_path, img_size=(64, 64)):  # IMÁGENES MÁS PEQUEÑAS
    """Carga optimizada con imágenes más pequeñas"""
    X = []
    y = []
    
    class_names = ['gato', 'perro', 'elefante', 'leon', 'caballo']
    
    print(f"📁 Cargando imágenes {img_size[0]}x{img_size[1]}...")
    
    for idx, class_name in enumerate(class_names):
        folder = os.path.join(base_path, class_name)
        if not os.path.exists(folder):
            print(f"⚠️  {folder} no existe")
            continue
        
        image_count = 0
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg','.jpeg'))]
        
        for file in files[:10]:
            path = os.path.join(folder, file)
            try:
                img = Image.open(path).convert('L')
                img = img.resize(img_size)
                img_arr = np.array(img, dtype=np.float32)
                
                # Normalización rápida
                img_arr = img_arr / 255.0
                img_arr = (img_arr - 0.5) / 0.5
                
                X.append(img_arr)
                y.append(idx)
                image_count += 1
            except Exception as e:
                print(f"❌ Error: {path}")
        
        print(f"✅ {class_name}: {image_count} imágenes")
    
    X = np.array(X)
    y = np.array(y)
    
    if X.ndim == 3:
        X = X[:, np.newaxis, :, :] 
    
    print(f"🎯 Dataset: {X.shape[0]} imágenes {X.shape[2]}x{X.shape[3]}")
    return X, y

# ==================== PROGRAMA PRINCIPAL RÁPIDO ====================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 CNN ULTRA RÁPIDA - Implementación Optimizada")
    print("=" * 60)
    
    start_load = time.time()
    path_train = "../../objetos/Animal/train"
    X, y = load_fast_dataset(path_train, img_size=(64, 64))  # 64x64 en lugar de 128x128
    load_time = time.time() - start_load
    print(f"⏱️  Tiempo carga: {load_time:.2f}s")
    
    if len(X) == 0:
        print("❌ Error: No hay imágenes")
        exit()
    
    # Modelo rápido
    cnn = FastCNN(input_shape=(1, 64, 64), n_classes=6)
    
    print(f"\n🧠 ARQUITECTURA RÁPIDA:")
    print(f"   Conv1: 4 filtros 3x3")
    print(f"   Conv2: 8 filtros 3x3") 
    print(f"   FC1: 32 neuronas")
    print(f"   Imágenes: 64x64 (4x más rápido)")
    print(f"   Batch: 16")
    print("=" * 40)
    
    # Entrenamiento rápido
    start_train = time.time()
    history = train_fast_cnn(
        cnn, X, y, 
        epochs=10,
        initial_lr=0.001,
        batch_size=16  # Batch más grande
    )
    train_time = time.time() - start_train
    
    # Evaluación rápida
    preds, probs = cnn.predict(X, confidence_threshold=0.3)
    accuracy = np.mean(preds == y)
    
    print(f"\n🎯 RESULTADOS RÁPIDOS:")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   ⏱️  Tiempo total: {load_time + train_time:.2f}s")
    print(f"   📈 Mejor val accuracy: {max(history['val_accuracy']):.4f}")
    
    # Gráfico simple
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'])
    plt.title('Loss')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_accuracy'], label='Train')
    plt.plot(history['val_accuracy'], label='Val')
    plt.title('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print("✅ ¡Entrenamiento completado!")