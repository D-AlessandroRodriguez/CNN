import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_der(x):
    return (x > 0).astype(x.dtype)

def softmax(x):
    ex = np.exp(x - np.max(x, axis=1, keepdims=True))
    return ex / np.sum(ex, axis=1, keepdims=True)

def cross_entropy_loss(probs, targets):
    m = targets.shape[0]
    # +1e-12 para evitar log(0)
    log_likelihood = -np.log(np.sum(probs * targets, axis=1) + 1e-12)
    return np.sum(log_likelihood) / m