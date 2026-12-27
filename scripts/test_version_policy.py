import runpy
import tempfile
import unittest
from pathlib import Path

check = runpy.run_path(str(Path(__file__).with_name("check-version-policy.py")))["check"]


class PackageVersionTests(unittest.TestCase):
    def validate(self, version):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')

            check(root)

    def test_patch_and_minor_changes_need_no_inventory(self):
        for version in ("0.1.1", "0.1.2", "0.23.99"):
            with self.subTest(version=version):
                self.validate(version)

    def test_invalid_or_reserved_versions(self):
        for version in ("invalid", "0.1", "0.24.0", "1.0.0"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.validate(version)


if __name__ == "__main__":
    unittest.main()
