import numpy as np
import torch

_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
_GELU_COEFF = 0.044715


def LayerNorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    return diff / np.sqrt(var + eps)


def softmax(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = scores - np.max(scores, axis=axis, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    x2 = x * x
    inner = _SQRT_2_OVER_PI * (x + _GELU_COEFF * x2 * x)
    return 0.5 * x * (1.0 + np.tanh(inner))


def vit_encoder_block(x: np.ndarray, num_heads: int,
                      Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray,
                      Wo: np.ndarray, W1: np.ndarray, W2: np.ndarray):
    """
    Returns the torch.Tensor output of one pre-normalized ViT encoder block matching x's dtype.
    """
    out_dtype = x.dtype if isinstance(x, np.ndarray) else np.asarray(x).dtype

    x = np.asarray(x, dtype=np.float64)
    Wq = np.asarray(Wq, dtype=np.float64)
    Wk = np.asarray(Wk, dtype=np.float64)
    Wv = np.asarray(Wv, dtype=np.float64)
    Wo = np.asarray(Wo, dtype=np.float64)
    W1 = np.asarray(W1, dtype=np.float64)
    W2 = np.asarray(W2, dtype=np.float64)

    B, N, D = x.shape
    H = num_heads
    dh = D // H
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    # Normalize x and Project to Q, K, V
    x_norm = LayerNorm(x)
    Q, K, V = x_norm @ Wq, x_norm @ Wk, x_norm @ Wv  # (B, N, D)

    # Split D into H Heads of Size dh
    Q = Q.reshape(B, N, H, dh).transpose(0, 2, 1, 3)  # (B, H, N, dh)
    K = K.reshape(B, N, H, dh).transpose(0, 2, 1, 3)
    V = V.reshape(B, N, H, dh).transpose(0, 2, 1, 3)

    # Scaled Dot-Product Attention (Unmasked)
    scores = (Q @ K.transpose(0, 1, 3, 2)) * inv_sqrt_dh  # (B, H, N, N)
    A = softmax(scores) @ V  # (B, H, N, dh)

    # Merge Heads, Output Projection, and First Residual
    merged = A.transpose(0, 2, 1, 3).reshape(B, N, D)  # (B, N, D)
    y = x + merged @ Wo

    # Second LayerNorm, Two-Layer GELU MLP, and Second Residual
    y_norm = LayerNorm(y)
    h1_act = gelu(y_norm @ W1)
    z = y + h1_act @ W2
    return torch.from_numpy(z.astype(out_dtype, copy=False))