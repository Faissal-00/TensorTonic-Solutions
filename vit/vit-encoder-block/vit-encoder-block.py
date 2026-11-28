import numpy as np
import torch

_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
_GELU_COEFF = 0.044715


def LayerNorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    return diff / np.sqrt(var + eps)


def softmax(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = scores - scores.max(axis=axis, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    x2 = x * x
    return 0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + _GELU_COEFF * x2 * x)))


def vit_encoder_block(x: np.ndarray, num_heads: int,
                      Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray,
                      Wo: np.ndarray, W1: np.ndarray, W2: np.ndarray):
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

    x_norm = LayerNorm(x)
    qkv = x_norm @ np.hstack((Wq, Wk, Wv))
    qkv = qkv.reshape(B, N, 3, H, dh).transpose(2, 0, 3, 1, 4)
    Q, K, V = qkv[0], qkv[1], qkv[2]

    scores = (Q @ K.transpose(0, 1, 3, 2)) * inv_sqrt_dh
    merged = (softmax(scores) @ V).transpose(0, 2, 1, 3).reshape(B, N, D)
    y = x + merged @ Wo

    z = y + gelu(LayerNorm(y) @ W1) @ W2
    return torch.from_numpy(z.astype(out_dtype, copy=False))