import numpy as np
import torch


def LayerNorm(x: np.ndarray, eps=1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    x_norm = (x - mean) / (np.sqrt(var + eps))
    return x_norm


def softmax(scores: np.ndarray, axis=-1) -> np.ndarray:  # scores is B, H, N, N
    scores = np.asarray(scores, dtype=np.float64)
    shifted = scores - np.max(scores, axis=axis, keepdims=True)  # get max from rows not columns thats why axis=-1
    exp_scores = np.exp(shifted)
    denom = np.sum(exp_scores, axis=axis, keepdims=True)
    return exp_scores / denom


def gelu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    inner = np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))
    return 0.5 * x * (1.0 + np.tanh(inner))


def vit_encoder_block(x: np.ndarray, num_heads: int,
                      Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray,
                      Wo: np.ndarray, W1: np.ndarray, W2: np.ndarray):
    """
    Returns the torch.Tensor output of one pre-normalized ViT encoder block matching x's dtype.
    """
    out_dtype = np.asarray(x).dtype

    x = np.asarray(x, dtype=np.float64)
    Wq = np.asarray(Wq, dtype=np.float64)
    Wk = np.asarray(Wk, dtype=np.float64)
    Wv = np.asarray(Wv, dtype=np.float64)
    Wo = np.asarray(Wo, dtype=np.float64)
    W1 = np.asarray(W1, dtype=np.float64)
    W2 = np.asarray(W2, dtype=np.float64)

    # Normalize x and Project to Q, K, V
    x_norm = LayerNorm(x)
    Q, K, V = x_norm @ Wq, x_norm @ Wk, x_norm @ Wv  # (B, N, D)

    # Split D into H Heads of Size dh
    B, N, D = x.shape
    H = num_heads
    dh = D // H
    Q = Q.reshape(B, N, H, dh).transpose(0, 2, 1, 3)  # BND to B,N,H,dh to B,H,N,dh
    K = K.reshape(B, N, H, dh).transpose(0, 2, 1, 3)
    V = V.reshape(B, N, H, dh).transpose(0, 2, 1, 3)

    # Scaled Dot-Product Attention (Unmasked)
    K_T = K.transpose(0, 1, 3, 2)  # B,H,N,dh to B,H,dh,N
    scores = (Q @ K_T) / np.sqrt(dh)  # (B, H, N, dh) @ (B, H, dh, N) = (B, H, N, N)
    A = softmax(scores) @ V  # (B, H, N, N) @ (B, H, N, dh)   --->   (B, H, N, dh)

    # Merge Heads, Output Projection, and First Residual
    merged = A.transpose(0, 2, 1, 3).reshape(B, N, D)  # (B, H, N, dh) to B,N,D
    atten = merged @ Wo
    y = x + atten  # Add first residual (using the original x, not x_norm)

    # Second LayerNorm, Two-Layer GELU MLP, and Second Residual
    y_norm = LayerNorm(y)
    hidden = y_norm @ W1
    h1_act = gelu(hidden)
    z = y + h1_act @ W2
    return torch.from_numpy(z.astype(out_dtype))