import torch


def nt_xent_loss(x1, x2, temperature=0.07, labels=None):
    # SimCLR style loss function
    x1 = torch.nn.functional.normalize(x1, dim=1, p=2)
    x2 = torch.nn.functional.normalize(x2, dim=1, p=2)

    logits = torch.matmul(x1, x2.T) / temperature  # (B, B)
    if labels is None:
        assert x1.size(0) == x2.size(0), "x1 and x2 must have the same batch size"
        labels = torch.arange(x1.size(0), device=x1.device)

    return torch.nn.CrossEntropyLoss()(logits, labels)
