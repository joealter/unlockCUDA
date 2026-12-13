"""Simulate graph capture, pointer offsets and replay without an NVIDIA driver."""

import ctypes as ct
import unittest
from array import array
import check
from native import graph_batch


class Batch(unittest.TestCase):
    def trial(self, corrupt=False):
        buffers = []
        slots = []

        def driver(op, *args):
            if op == "cuMemAlloc_v2":
                buffers.append(ct.create_string_buffer(args[1].value))
                args[0]._obj.value = ct.addressof(buffers[-1])
            elif op == "cuMemcpyHtoD_v2":
                ct.memmove(args[0].value, args[1], args[2].value)
            elif op == "cuLaunchKernel":
                slots.append([ct.c_uint64.from_address(p).value for p in args[-2][:2]])
            elif op == "cuGraphLaunch":
                self.assertEqual(len(slots), 16)
                for i, slot in enumerate(slots):
                    for ptr, buf in zip(slot, buffers):
                        self.assertEqual(ptr, ct.addressof(buf) + i * 8)
                        for j in range(2):
                            ct.c_float.from_address(ptr + 4 * j).value += 1
                if corrupt:
                    ct.c_float.from_address(slots[-1][1]).value = 0
            elif op == "cuEventElapsedTime":
                args[0]._obj.value = 0.125
            elif op == "cuMemcpyDtoH_v2":
                ct.memmove(args[0], args[1].value, args[2].value)

        return graph_batch(
            driver,
            None,
            [array("f", [1, 2]), array("f", [3, 4])],
            [],
            [array("f", [2, 3]), array("f", [4, 5])],
        )

    def test_packed(self):
        for k, count in [(1, 8), (2, 8), (1, 16), (2, 16)]:
            n, w = 64, 64
            raw = array("f", [1] * (k * n) + [float("nan")] * (n + w))
            ref = raw[:]
            ref[k * n : (k + 1) * n] = array("f", [3] * n)
            slots = []
            buffers = []

            ops = []

            def driver(op, *args):
                ops.append(op)
                if op == "cuMemAlloc_v2":
                    buffers.append(ct.create_string_buffer(args[1].value))
                    args[0]._obj.value = ct.addressof(buffers[0])
                elif op == "cuMemcpyHtoD_v2":
                    ct.memmove(args[0].value, args[1], args[2].value)
                elif op == "cuLaunchKernel":
                    self.assertEqual(args[1:7], (1, 1, 1, 64, 1, 1))
                    self.assertEqual(ct.c_int.from_address(args[-2][-1]).value, n)
                    base = (
                        ct.addressof(buffers[0]) + (len(slots) % count) * len(raw) * 4
                    )
                    ptrs = [ct.c_uint64.from_address(p).value for p in args[-2][:-1]]
                    self.assertEqual(ptrs, [base + 4 * n * i for i in range(k + 1)])
                    slots.append(ptrs[-1])
                elif op == "cuGraphLaunch":
                    for dest in slots:
                        for j in range(n):
                            ct.c_float.from_address(dest + 4 * j).value = 3
                elif op == "cuMemcpyDtoH_v2":
                    ct.memmove(args[0], args[1].value, args[2].value)

            stats = graph_batch(
                driver, None, [raw], [], [ref], packed=(n, w, k), slots=count
            )
            self.assertEqual(stats["dispatches"], 144)
            self.assertFalse(any(op.startswith("cuEvent") for op in ops))
            start = ops.index("cuStreamSynchronize")
            self.assertEqual(
                ops[start + 1 : start + 11],
                ["cuGraphLaunch"] * 9 + ["cuStreamSynchronize"],
            )

    def test_replay(self):
        result = self.trial()
        self.assertEqual(result["gpu_samples_us"], [125 / 16] * 9)

    def test_wrong_last_slot(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            self.trial(True)


if __name__ == "__main__":
    unittest.main()
