// One host interval over 144 dispatches. Only these two PTX fixtures
// are supported here. They overwrite output and never modify input.
constexpr int batch = 16, repeats = 9;
const int slotsUsed = sweepSlots ? sweepSlots : batch;
vector<cl_mem> buffers(slotsUsed);
for (auto &slot : buffers) {
  slot = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                        bytes, data, &err);
  CHECK(err);
}
// Bind one immutable kernel per slot before the warmup.
cl_kernel bound[batch];
for (int i = 0; i < batch; ++i) {
  bound[i] = i ? clCreateKernel(prog, "execute", &err) : kernel;
  CHECK(err);
  CHECK(clSetKernelArg(bound[i], 0, sizeof(cl_mem), &buffers[i % slotsUsed]));
  CHECK(clSetKernelArg(bound[i], 1, sizeof n, &n));
}
size_t local = w, global = (n + w - 1) / w * w;
auto enqueueBatch = [&]() {
  for (auto entry : bound) {
    CHECK(clEnqueueNDRangeKernel(q, entry, 1, nullptr, &global, &local, 0,
                                 nullptr, nullptr));
  }
};
enqueueBatch();
CHECK(clFinish(q));
auto start = chrono::steady_clock::now();
for (int i = 0; i < repeats; ++i) enqueueBatch();
CHECK(clFinish(q));
auto elapsed = chrono::steady_clock::now() - start;
vector<float> other(bytes / sizeof(float));
for (int i = 0; i < batch; ++i) {
  if (i >= slotsUsed) { CHECK(clReleaseKernel(bound[i])); continue; }
  CHECK(clEnqueueReadBuffer(q, buffers[i], CL_TRUE, 0, bytes,
                            i ? other.data() : data, 0, nullptr, nullptr));
  if (i && memcmp(data, other.data(), bytes)) {
    cerr << "OpenCL batch mismatch at slot " << i;
    exit(6);
  }
  if (i) CHECK(clReleaseKernel(bound[i]));
  CHECK(clReleaseMemObject(buffers[i]));
}
cerr << "OpenCLHost144\t" << name << "\t" << driver << "\t"
     << chrono::duration<double, micro>(elapsed).count() << endl;
