import torch


def classification_head(encoder_output: torch.Tensor,
                        W_head: torch.Tensor) -> torch.Tensor:
    """
    Returns class logits with shape (B, C) and the dtype of encoder_output.
    """
    h = encoder_output[:, 0, :]  # (B, N, D) -> select [CLS] token at index 0 -> (B, D)
    # mean_cls = torch.mean(h, keepdims=True, axis=-1)
    # var_cls = torch.var(h, keepdims=True, axis=-1, correction=0)  #corrcetion=0 means population variance (divide by D). sample variance par deafult or do 1.
    # you can do in one line : 
    var_cls, mean_cls = torch.var_mean(h, dim=-1, correction=0, keepdim=True)
    h_norm = (h - mean_cls) / torch.sqrt(var_cls + 1e-6)
    logits = h_norm @ W_head  # (B, D) @ (D, C) -> (B, C)
    return logits