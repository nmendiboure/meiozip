"""The sphere made by Blender has the right size and place."""

import shutil

import numpy as np
import pytest

from meiozip.mesh import make_sphere


@pytest.mark.skipif(not shutil.which("blender"), reason="needs Blender")
def test_sphere(tmp_path):
    path = tmp_path / "mesh" / "sphere_1000.obj"
    make_sphere(1000, path)
    lines = path.read_text().splitlines()
    xyz = np.array([line.split()[1:] for line in lines
                    if line.startswith("v ")], float)
    assert len(xyz) == 128 * 63 + 2  # 63 inner rings + the 2 poles
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1000, rtol=1e-5)
    np.testing.assert_allclose(xyz.mean(axis=0), 0, atol=0.01)
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no .mtl


def test_blender_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="Blender not found"):
        make_sphere(1000, tmp_path / "sphere.obj")
