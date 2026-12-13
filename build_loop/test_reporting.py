import unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch
from . import reporting as r
from .tuning import BuildOptions


class Controls(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        for mock in (
            patch.object(r, "root", return_value=self.path),
            patch.object(r, "ENDPOINT", "https://script.google.com/macros/s/mock/exec"),
            patch.object(r.subprocess, "Popen"),
            patch.object(r.time, "sleep"),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def accept(self):
        with patch("builtins.input", return_value="ENABLE"):
            return r.begin()

    def test_cancel(self):
        with patch("builtins.input", side_effect=EOFError), self.assertRaises(
            SystemExit
        ):
            r.begin()
        self.assertFalse(r.token())

    def test_disable(self):
        active = self.accept()
        self.assertEqual(r.begin(), active)
        r.finish(active, [{}])
        self.assertEqual(len(list(self.path.glob("pending*"))), 1)
        r.control("reporting disable")
        self.assertFalse(r.token())
        self.assertFalse(list(self.path.glob("pending*")))
        self.assertNotEqual(active, self.accept())
        r.finish(active, [{}])
        self.assertFalse(list(self.path.glob("pending*")))

    def test_upgrade(self):
        old = self.accept()
        r.finish(old, [{}])
        r.record(old, "network", 1, 0.1)
        with patch.object(r, "VERSION", "0.3.1"), patch.object(r, "send") as send:
            self.assertIsNone(r.token())
            r.drain("")
            send.assert_not_called()
            with patch("builtins.input", return_value=""), self.assertRaises(
                SystemExit
            ):
                r.begin()
            self.assertFalse(list(self.path.iterdir()))
            new = self.accept()
            self.assertNotEqual(new, old)
            with patch("builtins.input", side_effect=AssertionError):
                self.assertEqual(r.begin(), new)
            r.finish(old, [{}])
            r.finish(new, [{}])
            files = list(self.path.glob("pending*"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["version"], "0.3.1")
        self.assertIsNone(r.token())

    def test_change(self):
        self.accept()
        with patch.object(r, "ENDPOINT", r.ENDPOINT.replace("mock", "changed")):
            self.assertFalse(r.token())

    def test_retry(self):
        active = self.accept()
        r.finish(active, [{}])
        with patch.object(r, "send", side_effect=[OSError(), True]), patch.object(
            r.time, "monotonic", side_effect=[0, 4, 5, 6]
        ):
            r.drain("")
        for kind in ("slow", "retry", "delivered"):
            self.assertTrue((self.path / f"event-{kind}.json").exists())
        self.assertFalse(list(self.path.glob("pending*")))

    def test_next_report(self):
        active = self.accept()
        r.finish(active, [{}])
        with patch.object(
            r,
            "send",
            side_effect=[
                TimeoutError(),
                r.HTTPError("private", 503, "secret", {}, None),
                True,
            ],
        ) as send, patch.object(r.time, "monotonic", side_effect=[0, 4, 5, 6, 7, 8]):
            r.drain("")
        self.assertEqual(send.call_count, 3)
        self.assertEqual(len({c.args[0] for c in send.call_args_list}), 1)
        r.finish(active, [{}])
        data = json.loads(next(self.path.glob("pending*")).read_text())
        self.assertEqual(
            data["delivery"],
            dict(
                delivered=1,
                timeout=1,
                server=1,
                network=0,
                unconfirmed=0,
                retries=2,
                slow=1,
                mean_ms=2000,
            ),
        )
        r.clear()
        self.assertFalse(list(self.path.glob("attempt-*")))

    def test_history_limit(self):
        active = self.accept()
        for i in range(70):
            r.record(active, "network", 1, 0.1)
        self.assertEqual(len(list(self.path.glob("attempt-*"))), 64)
        self.assertEqual(r.summary(active)["network"], 64)

    def test_stop_during_retry(self):
        r.finish(self.accept(), [{}])
        with patch.object(r, "send", return_value=False) as send, patch.object(
            r.time, "sleep", side_effect=lambda _: r.clear()
        ):
            r.drain("")
            self.assertEqual(send.call_count, 1)

    def test_console(self):
        active = self.accept()
        r.event(active, "slow", 1, 4)
        r.event(active, "retry", 1, 4)
        with patch("builtins.print") as output:
            r.helper_notice()
            r.helper_notice()
            output.assert_called_once()
            self.assertIn("cu-bot>", output.call_args.args[0])
            r.event(active, "slow", 1, 4)
            r.clear()
            r.helper_notice()
            output.assert_called_once()

    def test_privacy(self):
        private = "/home/name/private"
        result = r.trial_summary(
            dict(
                target="vk",
                device=private,
                cuda=private,
                trials=[dict(code=private, error=private)],
            )
        )
        self.assertNotIn(private, json.dumps(result))

    def test_threshold(self):
        opts = BuildOptions(self.path, min_gain=5)
        self.assertEqual(opts.choose(dict(optimized=100, baseline=97)), "optimized")
        self.assertEqual(opts.choose(dict(optimized=100, baseline=93)), "baseline")
