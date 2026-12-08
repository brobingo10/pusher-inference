import math
import torch


def group_mean(values, index, count):
    sums = values.new_zeros((count, values.shape[1])).index_add_(0, index, values)
    sizes = torch.bincount(index, minlength=count).clamp_min(1).to(values.dtype)
    return sums / sizes[:, None]


def cell_frame(lattice):
    """A = Q B. Q rotates with the parent, B is upper triangular with positive diagonal."""
    q, b = torch.linalg.qr(lattice.double())
    sign = torch.sign(b.diagonal(dim1=-2, dim2=-1))
    return q * sign[:, None, :], b * sign[:, :, None]


def symmetric_components(matrix):
    """Orthonormal six-vector. The Euclidean norm equals the Frobenius norm."""
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    off = torch.stack((matrix[:, 0, 1], matrix[:, 0, 2], matrix[:, 1, 2]), dim=1)
    return torch.cat((diag, math.sqrt(2) * off), dim=1)
