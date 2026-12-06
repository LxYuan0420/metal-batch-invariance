import mbi


def test_version_matches_the_project() -> None:
    assert mbi.__version__ == "0.1.0.dev0"
