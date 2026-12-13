// One in-order queue, independent buffers. Time the whole device span,
// including gaps between commands, and separately measure host submit/wait.
constexpr int batch = 16;
cl_mem buffers[batch];
for (auto &slot : buffers) {
  slot = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                        bytes, data, &err);
  CHECK(err);
}
CHECK(clSetKernelArg(kernel, 1, sizeof n, &n));
size_t local = w, global = (n + w - 1) / w * w;
vector<double> host, gpu;
for (int round = 0; round <= 9; ++round) {
  cl_event first, last;
  auto start = chrono::steady_clock::now();
  for (int i = 0; i < batch; ++i) {
    CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &buffers[i]));
    CHECK(clEnqueueNDRangeKernel(q, kernel, 1, nullptr, &global, &local, 0,
                                 nullptr, i == 0 ? &first : i == batch-1 ? &last : nullptr));
  }
  CHECK(clFinish(q));
  auto elapsed = chrono::steady_clock::now() - start;
  cl_ulong beginNs, endNs;
  CHECK(clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START,
                                sizeof beginNs, &beginNs, nullptr));
  CHECK(clGetEventProfilingInfo(last, CL_PROFILING_COMMAND_END,
                                sizeof endNs, &endNs, nullptr));
  CHECK(clReleaseEvent(first));
  CHECK(clReleaseEvent(last));
  if (endNs <= beginNs) exit(5);
  if (round) {
    gpu.push_back((endNs - beginNs) / (1000.0 * batch));
    host.push_back(chrono::duration<double, micro>(elapsed).count() / batch);
  }
}
vector<float> other(bytes / sizeof(float));
for (int i = 0; i < batch; ++i) {
  CHECK(clEnqueueReadBuffer(q, buffers[i], CL_TRUE, 0, bytes,
                            i ? other.data() : data, 0, nullptr, nullptr));
  if (i && memcmp(data, other.data(), bytes)) {
    cerr << "OpenCL batch mismatch at slot " << i;
    exit(6);
  }
  CHECK(clReleaseMemObject(buffers[i]));
}
sort(host.begin(), host.end());
sort(gpu.begin(), gpu.end());
cerr << "OpenCL16\t" << name << "\t" << driver << "\t" << gpu[4]
     << "\t" << host[4] << endl;
