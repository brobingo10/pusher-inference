import numpy as np
from pusher_model.mode_cell import _lift_parent


def _mapped_parent(conditioning, emission):
    geom = conditioning["geometry"]
    masses = np.asarray(conditioning["ifc_graph"]["masses_amu"])
    matrix = np.asarray(emission["generation_matrix"], dtype=int)
    expanded, _, _, copies, sites, _ = _lift_parent({"geometry": geom}, matrix, masses)
    mapped = expanded["geometry"]
    actual = emission["geometry"]
    if (sites.tolist() != emission["source_site"]
            or np.repeat(copies, len(masses), axis=0).tolist() != emission["source_image"]
            or not np.allclose(masses[sites], emission["masses_amu"], atol=1e-7, rtol=0)
            or mapped["species"] != actual["species"]
            or not np.allclose(mapped["lattice_columns_angstrom"], actual["lattice_columns_angstrom"], atol=1e-7, rtol=0)):
        raise ValueError("The emitted cell, masses or sites disagree with their original parent mapping")
    return mapped
