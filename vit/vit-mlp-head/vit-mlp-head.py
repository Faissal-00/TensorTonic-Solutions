import torch

def classification_head(encoder_output: torch.Tensor,
                        W_head: torch.Tensor) -> torch.Tensor:
    """
    Returns class logits with shape (B, C) and the dtype of encoder_output.
    """

    h = encoder_output[:,0,:] #B,N,D we get just first token which is CLS so we get B,D
    mean_cls = torch.mean(h, keepdims=True, axis=-1)
    var_cls = torch.var(h, keepdims=True, axis=-1, correction=0) #correction=0 means divide on D population variancen not D-1 sample variance
    h_norm = (h-mean_cls)/torch.sqrt(var_cls+1e-6)
    logits = h_norm @ W_head #B,D @ D,C = B,C
    return logits