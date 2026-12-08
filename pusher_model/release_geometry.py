from collections import Counter
from functools import lru_cache
from math import gcd
from .daughter_physics import geometry_sha256


class _Geometries:
    def __init__(self):
        from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher

        self.values = {}
        self.compositions = {}
        self.structures = {}
        # Same tolerances as the published minimum_ids grouping. Cross-release identity
        # accepts either direction, as in the Phase 1 family acquisition screen.
        self.matcher = StructureMatcher(ltol=.02, stol=.05, angle_tol=1., primitive_cell=True,
                                        scale=False, attempt_supercell=True, comparator=ElementComparator())
        # Cache repeated comparisons within this index only. The ordering in same() is symmetric.
        self._pair = lru_cache(maxsize=65536)(self._match)

    def add(self, geometry, expected=None):
        key = geometry_sha256(geometry)
        if expected is not None and expected != key:
            raise ValueError("A released geometry disagrees with its pinned coordinate digest")
        if key not in self.values:
            self.values[key] = geometry
            counts = Counter(geometry["species"])
            divisor = gcd(*counts.values())
            self.compositions[key] = tuple(sorted((element, n // divisor) for element, n in counts.items()))
        return key

    def structure(self, key):
        if key not in self.structures:
            import numpy as np
            from pymatgen.core import Structure

            g = self.values[key]
            self.structures[key] = Structure(np.asarray(g["lattice_columns_angstrom"]).T, g["species"], g["fractional_coordinates"])
        return self.structures[key]

    def _match(self, left, right):
        a, b = self.structure(left), self.structure(right)
        return self.matcher.fit(a, b) or self.matcher.fit(b, a)

    def same(self, left, right):
        if left == right:
            return True
        return self.compositions[left] == self.compositions[right] and self._pair(*sorted((left, right)))
