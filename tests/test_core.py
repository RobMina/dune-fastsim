import os

import numpy as np
import pytest

from dunefastsim import dtype, profile, site


def test_dtype_default_and_fail_closed(monkeypatch):
    monkeypatch.delenv("DUNE_DEVICE_FLOAT", raising=False)
    assert dtype.resolve() == "float64"
    monkeypatch.setenv("DUNE_DEVICE_FLOAT", "float32")
    assert dtype.compute_dtype() == np.float32
    monkeypatch.setenv("DUNE_DEVICE_FLOAT", "bfloat16")
    with pytest.raises(ValueError):
        dtype.resolve()


def test_profile_stand_in():
    try:
        from hepsimlib import profile as hp
    except ImportError:
        hp = None
    previous = hp.current() if hp is not None and hasattr(hp, "current") else None
    try:
        p = profile.install()
        assert p.name == "dune" and p.dtype_env == "DUNE_DEVICE_FLOAT"
    finally:
        if previous is not None:  # install() is process-wide: do not leak it into later tests
            hp.configure(previous)


def test_dune_profile_accepts_the_shared_libraries_data():
    """hepsimlib checks every library file against the current profile: hepsimkernels' own tables (subsystem
    "core") must load under the dune profile, or option B's tables fail once the profile is installed."""
    hp = pytest.importorskip("hepsimlib.profile")
    pytest.importorskip("hepsimkernels")
    from hepsimkernels import ebrem
    from hepsimlib.library import store

    with hp.using(hp.Profile(**profile.DUNE_PROFILE_KW)):
        store.load(ebrem.DATA)


def test_site_env_rules(tmp_path, monkeypatch):
    env = tmp_path / "site.env"
    env.write_text("export A_DFS=1 # c\nA_DFS=2\nB_DFS=\nC_DFS='x y'\n")
    monkeypatch.delenv("A_DFS", raising=False)
    monkeypatch.setenv("C_DFS", "keep")
    site.load_dotenv(env)
    assert os.environ["A_DFS"] == "2" and "B_DFS" not in os.environ and os.environ["C_DFS"] == "keep"
