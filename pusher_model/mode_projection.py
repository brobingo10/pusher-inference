"""Matrix-free Cartesian projection onto mass-weighted mode subspaces."""
import torch


def project_mode_displacements(positions, mode_factors, site_counts):
    """Apply D^-1 Q Q.T D independently to each contiguous crystal.

    Each factor is (D's diagonal, Q), where Q has orthonormal columns
    in mass-weighted coordinates. No dense projector is constructed.
    """
    parts = []
    for field, (root, basis) in zip(positions.split(site_counts), mode_factors, strict=True):
        weighted = root * field.reshape(-1)
        coefficients = basis.T @ weighted
        parts.append(((basis @ coefficients) / root).reshape_as(field))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
