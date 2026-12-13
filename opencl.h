#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <cstring>
#define CHECK(x)                                                               \
  do {                                                                         \
    int status = (x);                                                          \
    if (status) {                                                              \
      cerr << #x << " failed " << status;                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
void execute(float *data, size_t bytes, int n, int w, const string &code) {
  cl_uint count;
  CHECK(clGetPlatformIDs(0, nullptr, &count));
  vector<cl_platform_id> platforms(count);
  CHECK(clGetPlatformIDs(count, platforms.data(), nullptr));
  vector<cl_device_id> devices;
  for (auto p : platforms) {
    cl_device_id found[64];
    cl_uint num = 0;
    if (!clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 64, found, &num))
      devices.insert(devices.end(), found, found + min(num, 64u));
  }
  auto device = devices.at(getenv("UC_DEVICE") ? atoi(getenv("UC_DEVICE")) : 0);
  char name[1024] = {}, driver[1024] = {};
  CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, nullptr));
  CHECK(clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof driver, driver,
                        nullptr));
  cl_int err;
  auto ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  CHECK(err);
#ifdef UCC_CL_BATCH
  auto q = clCreateCommandQueue(ctx, device, CL_QUEUE_PROFILING_ENABLE, &err);
#else
  auto q = clCreateCommandQueue(ctx, device, 0, &err);
#endif
  CHECK(err);
  auto ptr = code.c_str();
  auto prog = clCreateProgramWithSource(ctx, 1, &ptr, nullptr, &err);
  CHECK(err);
  if (clBuildProgram(prog, 1, &device, "", nullptr, nullptr)) {
    size_t len;
    CHECK(clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                                &len));
    vector<char> log(len + 1);
    CHECK(clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, len,
                                log.data(), nullptr));
    cerr << log.data();
    exit(1);
  }
  auto kernel = clCreateKernel(prog, "execute", &err);
  CHECK(err);
#ifdef UCC_CL_BATCH
#include "experimental/ptx/batch.inc"
#else
  auto buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                            bytes, data, &err);
  CHECK(err);
  CHECK(clSetKernelArg(kernel, 0, sizeof buf, &buf));
  CHECK(clSetKernelArg(kernel, 1, sizeof n, &n));
  size_t local = w, global = (n + w - 1) / w * w;
  vector<double> times;
  for (int i = 0; i < (n >= 65536 ? 10 : 1); i++) {
    auto start = chrono::steady_clock::now();
    CHECK(clEnqueueNDRangeKernel(q, kernel, 1, nullptr, &global, &local, 0,
                                 nullptr, nullptr));
    CHECK(clFinish(q));
    times.push_back(
        chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count());
    if (!i)
      CHECK(clEnqueueReadBuffer(q, buf, CL_TRUE, 0, bytes, data, 0, nullptr,
                                nullptr));
  }
  sort(times.begin() + 1, times.end());
  cerr << name << " " << driver << "\t" << times[times.size() / 2] << endl;
  clReleaseMemObject(buf);
#endif
  clReleaseKernel(kernel);
  clReleaseProgram(prog);
  clReleaseCommandQueue(q);
  clReleaseContext(ctx);
}
