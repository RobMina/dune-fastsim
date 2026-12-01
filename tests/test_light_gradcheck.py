"""dunefastsim.light.gradcheck: the base scale keeps finite-difference steps inside a key's range."""

from types import SimpleNamespace

import numpy as np

from dunefastsim.light.gradcheck import base_scale, values


class _Params(dict):
    def info(self, key):
        return SimpleNamespace(range=(0.0, 1.0) if key.startswith("sensors/") else (0.0, np.inf))


def test_base_scale_interior_and_edge():
    p = _Params({"materials/LAr/ABSLENGTH": np.array([20.0, 80.0]), "sensors/arclight/efficiency": np.ones(3),
                 "sensors/arclight/qe": np.array([0.0019])})
    assert base_scale(p, "materials/LAr/ABSLENGTH", 1 / 16) == 1.0
    assert base_scale(p, "sensors/arclight/qe", 1 / 16) == 1.0
    c = base_scale(p, "sensors/arclight/efficiency", 1 / 16)
    assert c < 1.0 and c * (1 + 1 / 16) <= 1.0


def test_values_of_table():
    t = SimpleNamespace(energy=np.array([1.0, 2.0]), value=np.array([3.0, 4.0]))
    np.testing.assert_array_equal(values(t), [3.0, 4.0])
    np.testing.assert_array_equal(values(2.5), 2.5)
