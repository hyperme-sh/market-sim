import pytest

from market_sim.config import configured_path


def test_configured_paths_stay_within_root(tmp_path):
    root = tmp_path / "configs"
    root.mkdir()
    assert configured_path(root, "catalog.yaml") == root / "catalog.yaml"
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)
    for value in ("../elsewhere", str(outside), "linked/output"):
        with pytest.raises(ValueError, match="within"):
            configured_path(root, value)
