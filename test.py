import unittest, tempfile
from pathlib import Path
from unlock import *


class Tests(unittest.TestCase):
    def test_unsupported(self):
        for src in [
            "__global__ void a(int x){}",
            Path("smooth.cu").read_text().replace("return;", "__syncthreads();"),
        ]:
            with self.assertRaises(ValueError):
                parse(src)

    def run_backend(self, t):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            exe = build(folder, t)
            path = folder / ("kernel.cl" if t == "cl" else "kernel.spv")
            for f in ["smooth.cu", "add.cu", "affine.cu"]:
                with self.subTest(source=f):
                    src = Path(f).read_text()
                    command([sys.executable, "-S", "ucc", "-c", f, "-o", path])
                    suite = list(cases(folder, src, 64, 83))
                    device, us = evaluate(exe, path, suite)
                    print(device, f, len(suite), "passed", flush=True)
                    self.assertGreater(us, 0)
                    if f == "smooth.cu":
                        txt = lower(src, t, 64)
                        edit = folder / ("bad.cl" if t == "cl" else "bad.comp")
                        for change, error in [
                            (txt.replace("0.25f", "0.5f"), "expected"),
                            (
                                txt.replace("return;", "{ucdata[n+i]=0;return;}"),
                                "padding",
                            ),
                        ]:
                            edit.write_text(change)
                            with self.assertRaisesRegex(ValueError, error):
                                evaluate(exe, compile_kernel(edit, t), suite)
                        edit.write_text("invalid shader")
                        with self.assertRaises(ValueError):
                            evaluate(exe, compile_kernel(edit, t), suite)

    def test_cl(self):
        self.run_backend("cl")

    def test_vk(self):
        self.run_backend("vk")


if __name__ == "__main__":
    unittest.main()
