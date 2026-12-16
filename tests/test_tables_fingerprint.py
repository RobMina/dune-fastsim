"""Option B's tables carry a content fingerprint (hepsimlib.library.fingerprint) for the reports."""

import pytest

pytest.importorskip("hepsimkernels")
pytest.importorskip("hepsimlib")

from dunefastsim.transport import emphysics as em  # noqa: E402

SMALL = dict(nt=61, nk=61, nc=33, nx=33)


def test_fingerprint_is_content():
    a, b = em.build_tables(**SMALL), em.build_tables(**SMALL)
    assert em.tables_fingerprint(a) == em.tables_fingerprint(b)
    # another grid size changes only arrays (no scalar field holds nt), so this proves the arrays are hashed
    assert em.tables_fingerprint(a) != em.tables_fingerprint(em.build_tables(**{**SMALL, "nt": 65}))
