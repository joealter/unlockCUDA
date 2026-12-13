"""Optional CUDA driver comparison for the fixed test fixtures only."""

from array import array
import ctypes as ct
import math


def check_energy(text, cases, symbol=b"energy", batch=None):
    cuda = ct.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(cuda, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA error {status}")

    dev = ct.c_int()
    context, module, fn = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    call("cuInit", 0)
    call("cuDeviceGet", ct.byref(dev), 0)
    call("cuDevicePrimaryCtxRetain", ct.byref(context), dev)
    try:
        call("cuCtxSetCurrent", context)
        call("cuModuleLoadData", ct.byref(module), ct.c_char_p(text.encode()))
        call("cuModuleGetFunction", ct.byref(fn), module, symbol)
        name = ct.create_string_buffer(256)
        call("cuDeviceGetName", name, 256, dev)
        for args, raw, ref in cases:
            n, w, k = map(int, args)
            size = ct.c_size_t(len(raw))
            ptr = ct.c_uint64()
            call("cuMemAlloc_v2", ct.byref(ptr), size)
            try:
                buf = array("f", raw)
                host = ct.c_void_p(buf.buffer_info()[0])
                call("cuMemcpyHtoD_v2", ptr, host, size)
                vals = [ct.c_uint64(ptr.value + i * n * 4) for i in range(k + 1)] + [
                    ct.c_int(n)
                ]
                params = (ct.c_void_p * len(vals))(*(ct.addressof(x) for x in vals))
                call(
                    "cuLaunchKernel",
                    fn,
                    (n + w - 1) // w,
                    1,
                    1,
                    w,
                    1,
                    1,
                    0,
                    None,
                    params,
                    None,
                )
                call("cuCtxSynchronize")
                call("cuMemcpyDtoH_v2", host, ptr, size)
                if buf[:-w] != ref[:-w] or not all(map(math.isnan, buf[-w:])):
                    raise ValueError(f"native PTX mismatch at n={n}")
                if batch:
                    stats = batch(
                        call, fn, [array("f", raw)], [], [buf], packed=(n, w, k)
                    )
                    stats["device"] = name.value.decode()
                    return stats
            finally:
                call("cuMemFree_v2", ptr)
        print(
            "PASS native PTX",
            symbol.decode(),
            len(cases),
            "sizes",
            name.value.decode(),
            flush=True,
        )
    finally:
        if module.value:
            call("cuModuleUnload", module)
        call("cuDevicePrimaryCtxRelease_v2", dev)
