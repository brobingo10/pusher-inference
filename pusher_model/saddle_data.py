import numpy as np


def _mapping(sites, images, matrix):
    """A translation and any periodic representative in the generation cell share a key."""
    sites, images, matrix = np.asarray(sites), np.asarray(images), np.asarray(matrix)
    if (sites.ndim != 1 or images.shape != (len(sites), 3) or
            not all(np.issubdtype(a.dtype, np.integer) for a in (sites, images, matrix))):
        raise ValueError("Expected integer base-site and three-component image keys for every daughter site")
    index = round(np.linalg.det(matrix))
    adj = np.rint(np.linalg.inv(matrix) * index).astype(np.int64)
    if index <= 0 or not np.array_equal(adj @ matrix, np.eye(3, dtype=int) * index):
        raise ValueError("Invalid generation lattice")
    residue = (images @ adj.T) % index
    return [(int(i), *map(int, r)) for i, r in zip(sites, residue, strict=True)]
