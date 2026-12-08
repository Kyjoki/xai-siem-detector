from xai_ids import __version__
from xai_ids.config import DATA_DIR, PROJECT_ROOT


def test_package_imports():
    assert __version__


def test_paths_point_inside_project():
    assert DATA_DIR.parent == PROJECT_ROOT
