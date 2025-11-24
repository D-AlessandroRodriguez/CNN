import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os 

# ------------------------
# Utilidades de activación
# ------------------------
def relu(x):
    return np.maximum(0, x)

def relu_der(x):
    return (x > 0).astype(x.dtype)

def softmax(x):
    # x: (batch, classes)
    ex = np.exp(x - np.max(x, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)

def cross_entropy_loss(probs, targets):
    # probs: (batch, C) | targets: (batch, C) one-hot
    m = targets.shape[0]
    # avoid log(0)
    log_likelihood = -np.log(np.sum(probs * targets, axis=1) + 1e-12)
    loss = np.sum(log_likelihood) / m
    return loss

# ------------------------
# Capas
# ------------------------
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding='same'):
        self.in_c = in_channels
        self.out_c = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding
        
        # He-ish initialization
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.b = np.zeros((out_channels,))
        # cache
        self.x = None
        self.x_padded = None
        self.output = None

    def pad(self, x):
        if self.padding == 'same':
            pad_h = (self.k - 1) // 2
            pad_w = (self.k - 1) // 2
            return np.pad(x, ((0,0),(0,0),(pad_h,pad_h),(pad_w,pad_w)), mode='constant')
        return x

    def forward(self, x):
        # x: (batch, channels, H, W)
        self.x = x
        batch, c, h, w = x.shape
        x_p = self.pad(x)
        self.x_padded = x_p
        kh = kw = self.k
        sh = sw = self.stride
        
        if self.padding == 'same':
            out_h = (h + 2*((kh-1)//2) - kh) // sh + 1
            out_w = (w + 2*((kw-1)//2) - kw) // sw + 1
        else:
            out_h = (h - kh) // sh + 1
            out_w = (w - kw) // sw + 1
            
        out = np.zeros((batch, self.out_c, out_h, out_w))
        
        # naive conv
        for n in range(batch):
            for f in range(self.out_c):
                for i in range(out_h):
                    for j in range(out_w):
                        i0 = i*sh
                        j0 = j*sw
                        region = x_p[n, :, i0:i0+kh, j0:j0+kw]
                        out[n,f,i,j] = np.sum(region * self.W[f]) + self.b[f]
        self.output = out
        return out

    def backward(self, d_out, lr):
        # d_out: (batch, out_c, out_h, out_w)
        x_p = self.x_padded
        batch, _, h_p, w_p = x_p.shape
        kh = kw = self.k
        sh = sw = self.stride
        _, _, out_h, out_w = d_out.shape

        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        dx_p = np.zeros_like(x_p)

        for n in range(batch):
            for f in range(self.out_c):
                db[f] += np.sum(d_out[n, f])
                for i in range(out_h):
                    for j in range(out_w):
                        i0 = i*sh
                        j0 = j*sw
                        region = x_p[n, :, i0:i0+kh, j0:j0+kw]
                        grad = d_out[n, f, i, j]
                        dW[f] += grad * region
                        dx_p[n, :, i0:i0+kh, j0:j0+kw] += grad * self.W[f]

        # remove padding
        if self.padding == 'same':
            pad_h = (self.k - 1) // 2
            pad_w = (self.k - 1) // 2
            dx = dx_p[:, :, pad_h:pad_h + self.x.shape[2], pad_w:pad_w + self.x.shape[3]]
        else:
            dx = dx_p

        # update
        self.W -= lr * (dW / batch)
        self.b -= lr * (db / batch)
        
        return dx

class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride
        self.mask = None

    def forward(self, x):
        # x: (batch, c, h, w)
        self.input_shape = x.shape
        b, c, h, w = x.shape
        ph = pw = self.size
        sh = sw = self.stride
        out_h = (h - ph) // sh + 1
        out_w = (w - pw) // sw + 1
        
        out = np.zeros((b, c, out_h, out_w))
        self.mask = np.zeros_like(x)
        
        for n in range(b):
            for ch in range(c):
                for i in range(out_h):
                    for j in range(out_w):
                        i0 = i * sh
                        j0 = j * sw
                        patch = x[n, ch, i0:i0+ph, j0:j0+pw]
                        max_val = np.max(patch)
                        out[n, ch, i, j] = max_val
                        # Create mask
                        mask_patch = (patch == max_val)
                        self.mask[n, ch, i0:i0+ph, j0:j0+pw] = mask_patch
        return out

    def backward(self, d_out):
        b, c, out_h, out_w = d_out.shape
        dx = np.zeros(self.input_shape)
        
        for n in range(b):
            for ch in range(c):
                for i in range(out_h):
                    for j in range(out_w):
                        i0 = i * self.stride
                        j0 = j * self.stride
                        # Distribute gradient to max position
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
        elif self.activation == 'linear':
            return self.z
        return self.z

    def backward(self, dout, lr):
        if self.activation == 'relu':
            dz = dout * relu_der(self.z)
        else:
            dz = dout

        batch = self.x.shape[0]
        dW = np.dot(self.x.T, dz) / batch
        db = np.sum(dz, axis=0, keepdims=True) / batch
        dx = np.dot(dz, self.W.T)

        self.W -= lr * dW
        self.b -= lr * db
        
        return dx

# ------------------------
# CNN ensamblada
# ------------------------
class SimpleCNN:
    def __init__(self, input_shape=(1,128,128), n_classes=6):
        self.in_c, self.H, self.W = input_shape
        
        # Layers
        self.conv1 = Conv2D(in_channels=self.in_c, out_channels=4, kernel_size=5, stride=1, padding='same')
        self.pool1 = MaxPool2D(size=2, stride=2)
        self.conv2 = Conv2D(in_channels=4, out_channels=8, kernel_size=3, stride=1, padding='same')
        self.pool2 = MaxPool2D(size=2, stride=2)
        self.flatten = Flatten()
        
        # Calculate flattened size correctly
        # After pool1: (128//2) = 64
        # After pool2: (64//2) = 32
        self.flatten_size = 8 * 32 * 32  # 8 channels * 32 height * 32 width
        
        self.fc1 = FCLayer(self.flatten_size, 64, activation='relu')
        self.fc2 = FCLayer(64, n_classes, activation='linear')
        
        # Cache for activations
        self.activations = {}

    def forward(self, x):
        if x.ndim == 3:
            x = x[:, np.newaxis, :, :]
            
        # Conv1 -> ReLU -> Pool1
        conv1_out = self.conv1.forward(x)
        relu1_out = relu(conv1_out)
        pool1_out = self.pool1.forward(relu1_out)
        
        # Conv2 -> ReLU -> Pool2
        conv2_out = self.conv2.forward(pool1_out)
        relu2_out = relu(conv2_out)
        pool2_out = self.pool2.forward(relu2_out)
        
        # Flatten -> FC1 -> ReLU -> FC2
        flat_out = self.flatten.forward(pool2_out)
        fc1_out = self.fc1.forward(flat_out)
        logits = self.fc2.forward(fc1_out)
        probs = softmax(logits)
        
        # Store activations for backward pass
        self.activations = {
            'conv1_out': conv1_out,
            'relu1_out': relu1_out,
            'pool1_out': pool1_out,
            'conv2_out': conv2_out,
            'relu2_out': relu2_out,
            'pool2_out': pool2_out,
            'flat_out': flat_out,
            'fc1_out': fc1_out
        }
        
        return logits, probs

    def backward(self, logits, probs, targets, lr):
        batch = targets.shape[0]
        
        # Gradient of cross-entropy loss w.r.t. logits
        d_logits = (probs - targets) / batch
        
        # Backprop through fully connected layers
        d_fc1 = self.fc2.backward(d_logits, lr)
        d_flat = self.fc1.backward(d_fc1, lr)
        
        # Backprop through convolutional layers
        d_pool2 = self.flatten.backward(d_flat)
        d_relu2 = self.pool2.backward(d_pool2)
        d_conv2 = d_relu2 * relu_der(self.activations['conv2_out'])
        d_pool1 = self.conv2.backward(d_conv2, lr)
        
        d_relu1 = self.pool1.backward(d_pool1)
        d_conv1 = d_relu1 * relu_der(self.activations['conv1_out'])
        _ = self.conv1.backward(d_conv1, lr)

    def predict(self, x, none_threshold=0.6):
        _, probs = self.forward(x)
        preds = np.argmax(probs, axis=1)
        max_conf = np.max(probs, axis=1)
        
        preds_with_none = []
        for p, conf in zip(preds, max_conf):
            if conf < none_threshold:
                preds_with_none.append(5)  # class index 5 -> none
            else:
                preds_with_none.append(p)
        return np.array(preds_with_none), probs

# ------------------------
# Entrenamiento
# ------------------------
def to_one_hot(y, num_classes):
    one = np.zeros((y.shape[0], num_classes))
    for i, val in enumerate(y):
        one[i, int(val)] = 1
    return one

def train_example(cnn, X_train, y_train, epochs=5, lr=1e-3, batch_size=8):
    n = X_train.shape[0]
    history = []
    
    for ep in range(epochs):
        # Shuffle data
        indices = np.random.permutation(n)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        
        epoch_loss = 0.0
        n_batches = 0
        
        for i in range(0, n, batch_size):
            xb = X_shuffled[i:i+batch_size]
            yb = y_shuffled[i:i+batch_size]
            
            if len(xb) == 0:
                continue
                
            logits, probs = cnn.forward(xb)
            y_one = to_one_hot(yb, probs.shape[1])
            loss = cross_entropy_loss(probs, y_one)
            
            epoch_loss += loss
            n_batches += 1
            
            # Backward pass
            cnn.backward(logits, probs, y_one, lr)
        
        if n_batches > 0:
            epoch_loss /= n_batches
        history.append(epoch_loss)
        print(f"Epoch {ep+1}/{epochs} loss: {epoch_loss:.4f}")
    
    return history

def evaluate(cnn, X_test, y_test):
    preds, probs = cnn.predict(X_test)
    accuracy = np.mean(preds == y_test)
    print(f"Accuracy: {accuracy:.4f}")
    return accuracy, preds, probs

# ------------------------
# Cargar datos y entrenar
# ------------------------
class_names = ['gato','perro','elefante','leon','caballo']
num_classes = len(class_names)

def load_images(base_path, img_size=(128,128)):
    X = []
    y = []
    for idx, class_name in enumerate(class_names):
        folder = os.path.join(base_path, class_name)
        if not os.path.exists(folder):
            print(f"Advertencia: {folder} no existe")
            continue
        
        # Contador para limitar a 20 imágenes por clase
        image_count = 0
        for file in os.listdir(folder):
            # Si ya tenemos 20 imágenes de esta clase, salir del loop
            if image_count >= 10:
                break
                
            if file.lower().endswith(('.png','.jpg','.jpeg')):
                path = os.path.join(folder, file)
                try:
                    img = Image.open(path).convert('L')
                    img = img.resize((img_size[1], img_size[0]))
                    img_arr = np.array(img, dtype=np.float32)/255.0
                    X.append(img_arr)
                    y.append(idx)
                    image_count += 1  # Incrementar contador
                except Exception as e:
                    print(f"Error cargando {path}: {e}")
        
        print(f"Cargadas {image_count} imágenes de la clase {class_name}")
    
    X = np.array(X)
    y = np.array(y)
    print(f"Cargadas {len(X)} imágenes (20 por clase).")
    return X, y

# Cargar datos
path_train = "../../objetos/Animal/train"
X, y = load_images(path_train, img_size=(128,128))

# Añadir dimensión del canal si es necesario
if X.ndim == 3:
    X = X[:, np.newaxis, :, :] 

print(f"Shape de X: {X.shape}, Shape de y: {y.shape}")

# Verificar que tenemos datos
if len(X) == 0:
    print("Error: No se cargaron imágenes")
    exit()

# Crear y entrenar modelo
cnn = SimpleCNN(input_shape=(1,128,128), n_classes=6)

print("Comenzando entrenamiento...")
history = train_example(cnn, X, y, epochs=3, lr=0.001, batch_size=4)

# Evaluar
print("Evaluando modelo...")
accuracy, preds, probs = evaluate(cnn, X, y)

# Graficar resultados
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history)
plt.title('Pérdida durante entrenamiento')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.grid(True)

plt.subplot(1, 2, 2)
# Mostrar matriz de confusión simple
conf_matrix = np.zeros((6, 6))
for true, pred in zip(y, preds):
    conf_matrix[true, pred] += 1

plt.imshow(conf_matrix, cmap='Blues', interpolation='nearest')
plt.colorbar()
plt.title('Matriz de Confusión')
plt.xlabel('Predicción')
plt.ylabel('Verdadero')
plt.tight_layout()
plt.show()

# Versión visual con gráficas de barras
print("\n" + "="*70)
print("VISUALIZACIÓN DE PROBABILIDADES")
print("="*70)

# Mostrar primeras 5 imágenes con sus probabilidades
n_to_show = min(5, len(X))
fig, axes = plt.subplots(n_to_show, 2, figsize=(15, 3*n_to_show))

if n_to_show == 1:
    axes = [axes]  # Para que funcione con 1 sola imagen

for i in range(n_to_show):
    # Imagen
    axes[i][0].imshow(X[i, 0], cmap='gray')
    true_label = class_names[y[i]]
    pred_label = class_names[preds[i]] if preds[i] < 5 else 'none'
    confidence = np.max(probs[i])
    axes[i][0].set_title(f'Imagen {i+1}\nTrue: {true_label} | Pred: {pred_label}\nConf: {confidence:.2%}')
    axes[i][0].axis('off')
    
    # Probabilidades
    colors = ['skyblue' if j != np.argmax(probs[i]) else 'lightcoral' for j in range(6)]
    bars = axes[i][1].bar(range(6), probs[i], color=colors)
    axes[i][1].set_title('Probabilidades por Clase')
    axes[i][1].set_xticks(range(6))
    axes[i][1].set_xticklabels(class_names + ['none'], rotation=45)
    axes[i][1].set_ylabel('Probabilidad')
    axes[i][1].set_ylim(0, 1)
    
    # Añadir valores en las barras
    for bar_idx, bar in enumerate(bars):
        height = bar.get_height()
        axes[i][1].text(bar_idx, height + 0.01, f'{height:.3f}', 
                       ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.show()