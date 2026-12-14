"""Option B's tables carry a content fingerprint (hepsimlib.library.fingerprint) for the reports."""

import pytest

pytest.importorskip("hepsimkernels")
pytest.importorskip("hepsimlib")

from dunefastsim.transport import emphysics as em  # noqa: E402

SMALL = dict(nt=61, nk=61, nc=33, nx=33)


def test_fingerprint_is_content():
    a, b = em.build_tables(**SMALL), em.build_tables(**SMALL)
    assert em.tables_fingerprint(a) == em.tables_fingerprint(b)
    assert em.tables_fingerprint(a) != em.tables_fingerprint(em.build_tables(kcut=0.2, **SMALL))
