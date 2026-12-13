"""Offline regression checks for profiling and variant selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree
from sweep import lengths, plot
from tune_build import tune


class TestSweep(unittest.TestCase):
    def test_footprints(self):
        for k in (1, 2):
            for slots in (8, 16):
                sizes = lengths(k)
                self.assertTrue(all(n % 64 == 0 for n in sizes))
                mb = [n * slots * (k + 1) * 4 / 2**20 for n in sizes]
                self.assertIn(63, mb)
                self.assertIn(66, mb)

    def test_build(self):
        def run(flags, export):
            baseline = "--baseline" in flags
            if "--subgroup" in flags:
                raise ValueError("unsupported")
            export["blocksum", "vulkan"] = b"original" if baseline else b"new"
            return [
                dict(
                    kernel="blocksum",
                    n=n,
                    working_set_mib=mb,
                    translation="baseline" if baseline else "optimized",
                    vulkan=dict(
                        device="NVIDIA GeForce RTX 4080 SUPER 123",
                        mode="host144",
                        staged=False,
                        device_local=True,
                        host_mean_us=1 if baseline == (n == 65536) else 2,
                        log="/private/test",
                    ),
                )
                for n, mb in [(65536, 8), (262144, 32)]
            ]

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "build"
            tune(
                SimpleNamespace(
                    tune_build=folder,
                    large=False,
                    opencl=False,
                    subgroup=True,
                    rounds=2,
                    community=True,
                ),
                run,
            )
            self.assertEqual((folder / "blocksum-65536.spv").read_bytes(), b"original")
            self.assertEqual((folder / "blocksum-262144.spv").read_bytes(), b"new")
            text = (folder / "community.md").read_text()
            self.assertIn("4080 SUPER", text)
            self.assertNotIn("/private", text)
            self.assertNotIn("subgroup", text)
            self.assertEqual(
                len(json.loads((folder / "manifest.json").read_text())["selections"]), 2
            )

    def test_chart(self):
        rows = [
            dict(
                kernel=k,
                n=65536,
                round=1,
                slots=s,
                working_set_mib=s,
                vulkan=dict(device="A & B", host_mean_us=2),
            )
            for k in ("energy", "blocksum")
            for s in (8, 16)
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.svg"
            plot(rows, path)
            self.assertEqual(len(ElementTree.parse(path).findall(".//{*}circle")), 4)


if __name__ == "__main__":
    unittest.main()
