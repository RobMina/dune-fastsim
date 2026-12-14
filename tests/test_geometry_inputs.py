"""The pinned GDML manifest (hepsimlib.library.inputs) validates, and check_inputs reports a missing file."""

import pytest

pytest.importorskip("hepsimlib")

from dunefastsim.geometry import ndlar  # noqa: E402


def test_manifest_validates():
    m = ndlar.input_manifest()
    assert {r["path"] for r in m["files"]} >= {"nd_hall_with_lar_tms_sand_stt1_v2026.03.06.gdml"}


def test_check_reports_missing(tmp_path):
    assert {r["status"] for r in ndlar.check_inputs(tmp_path)} == {"missing"}
