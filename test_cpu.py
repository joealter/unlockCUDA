import ctypes, tempfile, unittest
from unlock import *


class Native(unittest.TestCase):
    def test_threaded(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for f in ["add", "smooth", "affine"]:
                src = Path(f + ".cu")
                cpp = folder / (f + ".cpp")
                lib = folder / (f + ".so")
                command([sys.executable, "-S", "ucc", "-c", src, "-o", cpp])
                command(
                    [
                        os.getenv("CXX", "g++"),
                        "-std=c++17",
                        "-pthread",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        cpp,
                        "-o",
                        lib,
                    ]
                )
                fn = getattr(ctypes.CDLL(str(lib)), f)
                fn.restype = None
                for args, raw, ref in cases(folder, src.read_text(), 64, 169):
                    n, w, k = map(int, args)
                    buf = array("f", raw)
                    fn(
                        *[
                            ctypes.c_void_p(buf.buffer_info()[0] + i * n * 4)
                            for i in range(k + 1)
                        ],
                        n
                    )
                    assert buf[: n * k] == ref[: n * k] and all(
                        map(math.isnan, buf[-w:])
                    )
                    self.assertTrue(
                        all(
                            math.isclose(x, y, abs_tol=1e-6, rel_tol=1e-5)
                            for x, y in zip(buf[n * k : -w], ref[n * k : -w])
                        )
                    )
                print(f, "passed", flush=True)


if __name__ == "__main__":
    unittest.main()
