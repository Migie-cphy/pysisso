from pysisso.utils import PACKAGE_ROOT, PROJECT_ROOT


def test_package_paths_exist():
    assert PACKAGE_ROOT.exists()
    assert PROJECT_ROOT.exists()
