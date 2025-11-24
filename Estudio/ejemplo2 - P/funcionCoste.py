import numpy as np

class FuncionesCosto:
    @staticmethod
    def mse(ypred, yreal):
        """Mean Squared Error - Para regresión"""
        return np.mean((ypred - yreal) ** 2)
    
    @staticmethod
    def mse_gradiente(ypred, yreal):
        """Gradiente de MSE"""
        return 2 * (ypred - yreal) / yreal.size
    
    @staticmethod
    def cross_entropy(ypred, yreal):
        """Cross-Entropy - Para clasificación"""
        # Evitar log(0)
        ypred = np.clip(ypred, 1e-12, 1 - 1e-12)
        return -np.mean(yreal * np.log(ypred) + (1 - yreal) * np.log(1 - ypred))
    
    @staticmethod
    def cross_entropy_gradiente(ypred, yreal):
        """Gradiente de Cross-Entropy (con sigmoid)"""
        return (ypred - yreal) / yreal.shape[0]

# PROBEMOS LAS FUNCIONES DE COSTE
print("\n=== PRUEBA FUNCIONES COSTE ===")
y_real = np.array([1, 0, 1, 1, 0])
y_pred = np.array([0.9, 0.2, 0.8, 0.6, 0.1])

mse = FuncionesCosto.mse(y_pred, y_real)
ce = FuncionesCosto.cross_entropy(y_pred, y_real)

print(f"MSE: {mse:.4f}")
print(f"Cross-Entropy: {ce:.4f}")