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

    def test_accepts_semantic_release_versions(self):
        for version in ("0.1.1", "0.1.2", "0.23.99", "0.24.0", "0.25.1", "1.0.0", "12.34.56"):
            with self.subTest(version=version):
                self.validate(version)

    def test_invalid_versions(self):
        for version in ("invalid", "0.1", "01.2.3", "1.02.3", "1.2.03", "1.2.3.4"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.validate(version)


if __name__ == "__main__":
    unittest.main()
