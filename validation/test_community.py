import os, tempfile, unittest
from unittest.mock import patch
import community as c


class Community(unittest.TestCase):
    def test_consent(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, HOME=tmp
        ), patch.object(c, "ENDPOINT", "https://example.invalid/v1"), patch.object(
            c, "collect", return_value={"status": "failed or incomplete"}
        ) as collect, patch.object(
            c, "deliver"
        ) as send, patch(
            "builtins.input", side_effect=["no", "ACCEPT", "vk", "cl", "no"]
        ):
            with patch.object(c.Path, "cwd", return_value=c.Path(tmp)):
                self.assertEqual(c.main(), 1)
                collect.assert_not_called()
                send.assert_not_called()
                self.assertEqual(c.main(), 1)
                self.assertEqual(c.main(), 1)
                self.assertEqual(send.call_count, 2)
                c.ENDPOINT = "https://example.invalid/v2"
                self.assertEqual(c.main(), 1)
                self.assertEqual(send.call_count, 2)

    def test_device(self):
        self.assertEqual(c.device_label("llvmpipe 1\t10"), "software or CPU")
        self.assertEqual(c.device_label("/home/test\t432"), "unknown")
        self.assertEqual(
            c.device_label("NVIDIA GeForce RTX 4080 SUPER 2559967232\t1316"),
            "NVIDIA GeForce RTX 4080 SUPER 2559967232",
        )

    def test_local(self):
        with patch.object(c, "ENDPOINT", ""), patch(
            "builtins.input", return_value=""
        ), patch.object(c, "deliver") as send:
            c.main()
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
