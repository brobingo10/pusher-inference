import numpy as np
from ase.data import atomic_numbers
from . import chgnet_reference as backend


def _forces(baseline, geometry, masses):
    with np.load(baseline, allow_pickle=False) as ar:
        if (not np.array_equal(ar["atomic_numbers"], [atomic_numbers[s] for s in geometry["species"]])
                or not np.array_equal(ar["lattice_columns_angstrom"], geometry["lattice_columns_angstrom"])
                or not np.array_equal(ar["fractional_coordinates"], geometry["fractional_coordinates"])
                or not np.array_equal(ar["masses_amu"], masses)):
            raise ValueError("CHGNet baseline differs from its mapped candidate geometry or isotope masses")
        return backend.reference._array(ar["forces_ev_a"], (len(masses), 3), "measured candidate forces")
