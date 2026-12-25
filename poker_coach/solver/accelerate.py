"""Optional CUDA implementation of the exact matrix. Standard builds use Rust."""


def tensor_edges(left, right, torch, device):
    import numpy as np

    # Avoid a ranges x ranges x runouts allocation on wide ranges.
    a, b = [torch.as_tensor(np.asarray(x, dtype=np.int32), device=device) for x in (left, right)]
    result = torch.empty((a.size(0), b.size(0)), dtype=torch.int32, device=device)
    for i in range(0, a.size(0), 32):
        x = a[i : i + 32, None, :]
        for j in range(0, b.size(0), 128):
            y = b[None, j : j + 128, :]
            result[i : i + 32, j : j + 128] = torch.where((x > 0) & (y > 0), torch.sign(x - y), 0).sum(
                -1, dtype=torch.int32
            )
    return (result.flatten().cpu().double() / 1980.0).tolist()


def cuda_edges(left, right):
    try:
        import torch

        if torch.cuda.is_available():
            return tensor_edges(left, right, torch, "cuda")
    except (ImportError, RuntimeError, OSError):
        pass
    return None
