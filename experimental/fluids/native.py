"""Native projection baseline. Only the verified external sample supplies the kernel."""

from array import array
import ctypes as ct
import shutil, statistics, time
from generate import original
from unlock import command


def benchmark(root, tmp, x, profile_gpu=False):
    if not shutil.which("nvcc"):
        raise SystemExit(
            "Native comparison needs nvcc in PATH. Omit --compare-cuda for software reference only."
        )
    notice, kernel = original(root)
    source = tmp / "baseline.cu"
    source.write_text(notice + 'extern "C" ' + kernel)
    cuda = ct.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(cuda, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA error {status}")

    call("cuInit", 0)
    dev = ct.c_int()
    call("cuDeviceGet", ct.byref(dev), 0)
    name = ct.create_string_buffer(256)
    call("cuDeviceGetName", name, 256, dev)
    major, minor = ct.c_int(), ct.c_int()
    call("cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), dev)
    path = tmp / "baseline.ptx"
    command(
        [
            "nvcc",
            "-ptx",
            "-DcData=float2",
            f"-arch=compute_{major.value}{minor.value}",
            source,
            "-o",
            path,
        ]
    )
    context = ct.c_void_p()
    call("cuDevicePrimaryCtxRetain", ct.byref(context), dev)
    call("cuCtxSetCurrent", context)
    module, fn = ct.c_void_p(), ct.c_void_p()
    call("cuModuleLoad", ct.byref(module), bytes(path))
    call("cuModuleGetFunction", ct.byref(fn), module, b"diffuseProject_k")
    # CUDA modifies two complex arrays in place. Restore both outside timing.
    channels = [array("f", [0]) * (len(x) // 2) for _ in range(2)]
    for i, a in enumerate(channels):
        a[::2] = x[2 * i :: 4]
        a[1::2] = x[2 * i + 1 :: 4]
    originals = [a[:] for a in channels]
    size = ct.c_size_t(len(channels[0]) * 4)
    ptrs = [ct.c_uint64(), ct.c_uint64()]
    for ptr in ptrs:
        call("cuMemAlloc_v2", ct.byref(ptr), size)
    values = ptrs + [
        ct.c_int(257),
        ct.c_int(512),
        ct.c_float(0.09),
        ct.c_float(0.0025),
        ct.c_int(16),
    ]
    params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
    times = []
    for _ in range(10):
        for ptr, a in zip(ptrs, channels):
            call("cuMemcpyHtoD_v2", ptr, ct.c_void_p(a.buffer_info()[0]), size)
        call("cuCtxSynchronize")
        start = time.perf_counter_ns()
        call("cuLaunchKernel", fn, 5, 8, 1, 64, 4, 1, 0, None, params, None)
        call("cuCtxSynchronize")
        times.append((time.perf_counter_ns() - start) / 1000)
    event_stats = {}
    if profile_gpu:
        # Separate event trials so recording doesn't inflate the host series.
        begin, end = ct.c_void_p(), ct.c_void_p()
        for event in (begin, end):
            call("cuEventCreate", ct.byref(event), 0)
        elapsed = ct.c_float()
        samples = []
        for _ in range(10):
            for ptr, a in zip(ptrs, channels):
                call("cuMemcpyHtoD_v2", ptr, ct.c_void_p(a.buffer_info()[0]), size)
            call("cuCtxSynchronize")
            call("cuEventRecord", begin, None)
            call("cuLaunchKernel", fn, 5, 8, 1, 64, 4, 1, 0, None, params, None)
            call("cuEventRecord", end, None)
            call("cuEventSynchronize", end)
            call("cuEventElapsedTime", ct.byref(elapsed), begin, end)
            samples.append(elapsed.value * 1000)
        for event in (begin, end):
            call("cuEventDestroy_v2", event)
        event_stats = dict(
            gpu_median_us=statistics.median(samples[1:]), gpu_samples_us=samples[1:]
        )
    y = array("f", [0]) * len(x)
    for i, (ptr, a) in enumerate(zip(ptrs, channels)):
        call("cuMemcpyDtoH_v2", ct.c_void_p(a.buffer_info()[0]), ptr, size)
        y[2 * i :: 4] = a[::2]
        y[2 * i + 1 :: 4] = a[1::2]
        call("cuMemFree_v2", ptr)
    if profile_gpu:
        event_stats["batch16"] = graph_batch(call, fn, originals, values, channels)
    call("cuModuleUnload", module)
    call("cuDevicePrimaryCtxRelease_v2", dev)
    return y, dict(
        device=name.value.decode(),
        host_median_us=statistics.median(times[1:]),
        samples_us=times[1:],
        **event_stats,
    )


def graph_batch(call, fn, channels, values, expected, *, packed=None, slots=16):
    """Time 16 independent projections or packed PTX maps in a single graph."""
    if slots not in (8, 16) or (slots != 16 and not packed):
        raise ValueError("invalid slot count")
    count = 16
    stream, graph, instance, begin, end = (ct.c_void_p() for _ in range(5))
    call("cuStreamCreate", ct.byref(stream), 1)
    for event in (() if packed else (begin, end)):
        call("cuEventCreate", ct.byref(event), 0)
    size = len(channels[0]) * 4
    buffers = [ct.c_uint64() for _ in channels]
    inputs = [a * slots for a in channels]
    for ptr in buffers:
        call("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(size * slots))
    dims = (5, 8, 1, 64, 4, 1)
    if packed:
        n, w, k = packed
        if len(buffers) != 1 or size != 4 * ((k + 1) * n + w):
            raise ValueError("invalid packed graph input")
        dims = ((n + w - 1) // w, 1, 1, w, 1, 1)
    call("cuStreamBeginCapture_v2", stream, 0)
    for i in range(count):
        args = [ct.c_uint64(p.value + (i % slots) * size) for p in buffers] + values[2:]
        if packed:
            base = args[0].value
            args = [ct.c_uint64(base + 4 * n * j) for j in range(k + 1)] + [ct.c_int(n)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        call("cuLaunchKernel", fn, *dims, 0, stream, params, None)
    call("cuStreamEndCapture", stream, ct.byref(graph))
    call("cuGraphInstantiateWithFlags", ct.byref(instance), graph, ct.c_uint64(0))
    elapsed = ct.c_float()
    host, gpu = [], []
    for _ in range(1 if packed else 10):
        for ptr, a in zip(buffers, inputs):
            call(
                "cuMemcpyHtoD_v2",
                ptr,
                ct.c_void_p(a.buffer_info()[0]),
                ct.c_size_t(size * slots),
            )
        call("cuCtxSynchronize")
        if packed:
            # PTX maps overwrite outputs and leave their inputs intact.
            call("cuGraphLaunch", instance, stream)
            call("cuStreamSynchronize", stream)
            start = time.perf_counter_ns()
            for _ in range(9):
                call("cuGraphLaunch", instance, stream)
            call("cuStreamSynchronize", stream)
            total = (time.perf_counter_ns() - start) / 1000
            break
        start = time.perf_counter_ns()
        call("cuEventRecord", begin, stream)
        call("cuGraphLaunch", instance, stream)
        call("cuEventRecord", end, stream)
        call("cuEventSynchronize", end)
        host.append((time.perf_counter_ns() - start) / 1000 / count)
        call("cuEventElapsedTime", ct.byref(elapsed), begin, end)
        gpu.append(elapsed.value * 1000 / count)
    for ptr, out, ref in zip(buffers, inputs, expected):
        call(
            "cuMemcpyDtoH_v2",
            ct.c_void_p(out.buffer_info()[0]),
            ptr,
            ct.c_size_t(size * slots),
        )
        if out.tobytes() != ref.tobytes() * slots:
            raise ValueError("CUDA graph batch differs from single launch")
        call("cuMemFree_v2", ptr)
    for event in (() if packed else (begin, end)):
        call("cuEventDestroy_v2", event)
    call("cuGraphExecDestroy", instance)
    call("cuGraphDestroy", graph)
    call("cuStreamDestroy_v2", stream)
    if packed:
        return dict(dispatches=144, host_total_us=total, host_mean_us=total / 144)
    return dict(
        count=count,
        host_median_us=statistics.median(host[1:]),
        gpu_median_us=statistics.median(gpu[1:]),
        gpu_samples_us=gpu[1:],
        host_samples_us=host[1:],
    )
