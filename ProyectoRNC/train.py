import time
import numpy as np
import matplotlib.pyplot as plt

from data_loader import load_dataset
from utils import cross_entropy_loss
from model import VisualCNN


def train_model(DATA_PATH, MODEL_PATH, IMG_SIZE, N_CLASSES):
    LR = 0.001
    BATCH_SIZE = 32 ####8 valor anterior
    EPOCHS = 15
    MAX_IMGS_PER_CLASS = 1300

    print('='*60)
    print('INICIANDO ENTRENAMIENTO FINAL - PROYECTO CNN')
    print('='*60)
    
    # 1. Cargar Datos y Dividir (El mismo proceso que antes)
    # ... (Mantener todo el código de carga y división de datos) ...
    # ---------------------------------------------------------------
    print('Cargando imágenes...')
    start_load = time.time()
    X_full, y_full = load_dataset(DATA_PATH, IMG_SIZE, max_images=MAX_IMGS_PER_CLASS)
    print(f'Carga completa en {time.time()-start_load:.2f}s')
    
    if len(X_full) == 0:
        print('Error: No se cargaron imágenes. Revisa la ruta DATA_PATH.')
        return
        
    indices = np.random.permutation(len(X_full))
    split = int(len(X_full) * 0.8)
    
    idx_train, idx_val = indices[:split], indices[split:]
    X_train, y_train = X_full[idx_train], y_full[idx_train]
    X_val, y_val = X_full[idx_val], y_full[idx_val]
    
    print(f'Datos Entrenamiento: {len(X_train)}')
    print(f'Datos Validación:   {len(X_val)}')
    
    # 2. Instanciar Modelo
    cnn = VisualCNN(input_shape=(1, IMG_SIZE[0], IMG_SIZE[1]), n_classes=N_CLASSES)
    
    # 3. Bucle de Entrenamiento
    # ... (Mantener todo el bucle 'for ep in range(EPOCHS):' intacto) ...
    # ---------------------------------------------------------------
    train_loss_history = []
    val_acc_history = []
    print(f'\nEntrenando por {EPOCHS} épocas...')
    
    start_train = time.time()
    for ep in range(EPOCHS):
        # --- ENTRENAMIENTO descenso del gradiente estocastico---
        perm = np.random.permutation(len(X_train))
        X_train = X_train[perm]
        y_train = y_train[perm]
        
        ep_loss = 0
        batches = 0
        for i in range(0, len(X_train), BATCH_SIZE):
            xb = X_train[i:i+BATCH_SIZE]
            yb = y_train[i:i+BATCH_SIZE]
            if len(xb) == 0: continue
            
            y_oh = np.zeros((len(yb), N_CLASSES))
            y_oh[np.arange(len(yb)), yb] = 1
            
            _, probs = cnn.forward(xb)
            loss = cross_entropy_loss(probs, y_oh)
            cnn.backward(probs, y_oh, LR)
            
            ep_loss += loss
            batches += 1
            
            if batches % 10 == 0:
                print('.', end='', flush=True)
        
        avg_loss = ep_loss/batches
        train_loss_history.append(avg_loss)
        
        # --- VALIDACIÓN ---
        _, probs_val = cnn.forward(X_val)
        preds_val = np.argmax(probs_val, axis=1)
        accuracy = np.mean(preds_val == y_val)
        val_acc_history.append(accuracy)
        
        print(f'\nEpoca {ep+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Val Acc: {accuracy:.2%}')

    total_time = time.time() - start_train
    print(f'Entrenamiento finalizado en {total_time/60:.1f} minutos.')
    
    # 4. Guardar Modelo
    cnn.save_model(MODEL_PATH)
    
    # 5. Gráficas
    # ... (Mantener el código de las gráficas intacto) ...
    # ---------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(train_loss_history, 'r-o')
    ax1.set_title('Error de Entrenamiento (Loss)')
    ax1.set_xlabel('Épocas')
    ax1.grid(True)
    ax2.plot(val_acc_history, 'g-o')
    ax2.set_title('Precisión en Validación (Accuracy)')
    ax2.set_xlabel('Error')
    ax2.set_ylim(0, 1)
    ax2.grid(True)
    plt.show()
    
    
    return cnn