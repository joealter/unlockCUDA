"""Check the portable frontend, rejection paths and setup prompts."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from translate import lower


class Workgroups(unittest.TestCase):
    def test_package(self):
        with tempfile.TemporaryDirectory() as folder:
            for src in sorted((root / "experimental/cuda").glob("*.cu")):
                for backend, ext in [("vk", ".comp"), ("cl", ".cl")]:
                    out = Path(folder) / ("test" + ext)
                    subprocess.run(
                        [
                            sys.executable,
                            "-S",
                            root / "ucc.pyz",
                            "--workgroup",
                            src,
                            "-o",
                            out,
                        ],
                        check=True,
                    )
                    self.assertEqual(
                        out.read_text(),
                        lower(src.read_text(), backend, 64, workgroup=True),
                    )

    def test_rejections(self):
        s = (root / "experimental/cuda/scan.cu").read_text()
        for bad in [
            s.replace("[64]", "[]"),
            s.replace("__syncthreads();", "if(i) __syncthreads();"),
            s.replace("stride<64", "stride<i"),
            s.replace("int k=", "if(i) return; int k="),
        ]:
            with self.assertRaises(ValueError):
                lower(bad, "vk", 64, workgroup=True)
        with self.assertRaises(ValueError):
            lower(s, "cpu", 64, workgroup=True)
        with self.assertRaises(ValueError):
            lower(s, "vk", 64)

    def test_guidance(self):
        result = subprocess.run(
            [sys.executable, "-S", root / "ucc.pyz"],
            text=True,
            input="setup\ncpu\nstop\n",
            env={"PATH": ""},
            capture_output=True,
        )
        self.assertIn("sudo apt install g++", result.stdout)
        self.assertEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
