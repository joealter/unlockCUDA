#include <cstring>
#define UCC_VK_PROFILE
static string vkMode;
#include <vulkan/vulkan.h>
#define VK(x)                                                                  \
  do {                                                                         \
    auto result = (x);                                                         \
    if (result) {                                                              \
      cerr << #x << " failed " << result;                                      \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
// One dispatch shape per process. One coherent storage buffer, one length
// constant.
void execute(float *data, size_t bytes, int n, int w, const string &code) {
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  const bool shuffle = vkMode == "shuffle144";
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_1;
  if (shuffle) ic.pApplicationInfo = &app;
  VkInstance instance;
  VK(vkCreateInstance(&ic, nullptr, &instance));
  uint32_t count = 0;
  VK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
  vector<VkPhysicalDevice> devices(count);
  VK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
  auto gpu = devices.at(getenv("UC_DEVICE") ? atoi(getenv("UC_DEVICE")) : 0);
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(gpu, &props);
  if (shuffle) {
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p.pNext = &sg;
    vkGetPhysicalDeviceProperties2(gpu, &p);
    if (props.apiVersion < VK_API_VERSION_1_1 ||
        !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        !(sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) {
      cerr << "Vulkan compute shuffle unavailable. Retry without --subgroup.";
      exit(11);
    }
  }
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
  vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
  uint32_t family = 0;
  while (family < count &&
         !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
    family++;
  if (family == count)
    exit(5);
  float priority = 1;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = family;
  qi.queueCount = 1;
  qi.pQueuePriorities = &priority;
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  VkDevice dev;
  VK(vkCreateDevice(gpu, &di, nullptr, &dev));
  VkQueue q;
  vkGetDeviceQueue(dev, family, 0, &q);
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  const size_t single = bytes;
  const bool hostOnly = shuffle || vkMode == "host144";
  const uint32_t batch = (hostOnly || vkMode == "batch16") ? 16 : 1;
  if (batch > 1 && (bytes > (hostOnly ? 16u : 8u) * 1024 * 1024 || n < 65536 ||
                    bytes % props.limits.minStorageBufferOffsetAlignment))
    exit(9);
  const uint32_t slotsUsed = sweepSlots ? sweepSlots : batch;
  bytes *= slotsUsed;
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  if (!vkMode.empty())
    bi.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer buf;
  VK(vkCreateBuffer(dev, &bi, nullptr, &buf));
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(dev, buf, &req);
  VkPhysicalDeviceMemoryProperties mem;
  vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  auto &idx = ai.memoryTypeIndex;
  unsigned flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  while (idx < mem.memoryTypeCount &&
         (!(req.memoryTypeBits & (1u << idx)) ||
          (mem.memoryTypes[idx].propertyFlags & flags) != flags))
    idx++;
  if (idx == mem.memoryTypeCount)
    exit(6);
  // Prefer a directly mappable device-local heap; retain first-fit fallback.
  const uint32_t first = idx;
  if (vkMode != "first") {
    const unsigned preferred = flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mem.memoryTypes[i].propertyFlags & preferred) == preferred) {
        idx = i;
        break;
      }
  }
  VkDeviceMemory memory;
  auto allocated = vkAllocateMemory(dev, &ai, nullptr, &memory);
  if (allocated != VK_SUCCESS && idx != first) {
    idx = first;
    allocated = vkAllocateMemory(dev, &ai, nullptr, &memory);
  }
  VK(allocated);
  VK(vkBindBufferMemory(dev, buf, memory, 0));
  void *mapped;
  VK(vkMapMemory(dev, memory, 0, bytes, 0, &mapped));
  for (uint32_t i=0; i<slotsUsed; ++i)
    memcpy(static_cast<char *>(mapped) + single*i, data, single);
  // For profiling, stage into a separate local buffer if no local mapping exists.
  const bool staged = (vkMode == "local" || batch > 1) &&
      !(mem.memoryTypes[idx].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkBuffer staging = VK_NULL_HANDLE;
  VkDeviceMemory localMemory = VK_NULL_HANDLE;
  if (staged) {
    staging = buf;
    VK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    vkGetBufferMemoryRequirements(dev, buf, &req);
    idx = 0;
    while (idx < mem.memoryTypeCount &&
           (!(req.memoryTypeBits & (1u << idx)) ||
            !(mem.memoryTypes[idx].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
      ++idx;
    if (idx == mem.memoryTypeCount) {
      cerr << "No device-local buffer type";
      exit(6);
    }
    ai.allocationSize = req.size;
    VK(vkAllocateMemory(dev, &ai, nullptr, &localMemory));
    VK(vkBindBufferMemory(dev, buf, localMemory, 0));
  }
  auto stage = VK_SHADER_STAGE_COMPUTE_BIT;
  auto storage = batch > 1 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                           : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  VkDescriptorSetLayoutBinding binding{0, storage, 1, stage, nullptr};
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 1;
  li.pBindings = &binding;
  VkDescriptorSetLayout layout;
  VK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &layout));
  VkDescriptorPoolSize size{storage, 1};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = pi.poolSizeCount = 1;
  pi.pPoolSizes = &size;
  VkDescriptorPool pool;
  VK(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
  VkDescriptorSetAllocateInfo sa{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  sa.descriptorPool = pool;
  sa.descriptorSetCount = 1;
  sa.pSetLayouts = &layout;
  VkDescriptorSet set;
  VK(vkAllocateDescriptorSets(dev, &sa, &set));
  VkDescriptorBufferInfo info{buf, 0, single};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = set;
  write.descriptorCount = 1;
  write.descriptorType = storage;
  write.pBufferInfo = &info;
  vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
  VkPushConstantRange range{stage, 0, 4};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = pl.pushConstantRangeCount = 1;
  pl.pSetLayouts = &layout;
  pl.pPushConstantRanges = &range;
  VkPipelineLayout pipelineLayout;
  VK(vkCreatePipelineLayout(dev, &pl, nullptr, &pipelineLayout));
  VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  vector<uint32_t> words(code.size() / 4);
  if (code.size() % 4)
    exit(7);
  memcpy(words.data(), code.data(), code.size());
  sm.codeSize = code.size();
  sm.pCode = words.data();
  VkShaderModule module;
  VK(vkCreateShaderModule(dev, &sm, nullptr, &module));
  VkComputePipelineCreateInfo pc{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pc.stage.stage = stage;
  pc.stage.module = module;
  pc.stage.pName = "main";
  pc.layout = pipelineLayout;
  VkPipeline pipeline;
  VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline));
  VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  ci.queueFamilyIndex = family;
  VkCommandPool cp;
  VK(vkCreateCommandPool(dev, &ci, nullptr, &cp));
  VkCommandBufferAllocateInfo ca{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ca.commandPool = cp;
  ca.commandBufferCount = 1;
  VkCommandBuffer cb;
  VK(vkAllocateCommandBuffers(dev, &ca, &cb));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  auto transfer = [&](bool upload) {
    VkCommandBuffer copy;
    VK(vkAllocateCommandBuffers(dev, &ca, &copy));
    VK(vkBeginCommandBuffer(copy, &begin));
    VkMemoryBarrier sync{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    if (!upload) {
      sync.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      sync.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(copy, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &sync, 0, nullptr, 0, nullptr);
    }
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(copy, upload ? staging : buf, upload ? buf : staging, 1, &region);
    sync.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    sync.dstAccessMask = upload ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                                : VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(copy, VK_PIPELINE_STAGE_TRANSFER_BIT,
        upload ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &sync, 0, nullptr, 0, nullptr);
    VK(vkEndCommandBuffer(copy));
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &copy;
    VK(vkQueueSubmit(q, 1, &info, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
  };
  if (staged) transfer(true);
  const unsigned bits = families[family].timestampValidBits;
  VkQueryPool queries = VK_NULL_HANDLE;
  if (!hostOnly && !vkMode.empty() && bits) {
    VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qc.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qc.queryCount = 2;
    VK(vkCreateQueryPool(dev, &qc, nullptr, &queries));
  }
  if (hostOnly) begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  VK(vkBeginCommandBuffer(cb, &begin));
  if (queries) vkCmdResetQueryPool(cb, queries, 0, 2);
  auto point = VK_PIPELINE_BIND_POINT_COMPUTE;
  vkCmdBindPipeline(cb, point, pipeline);
  if (batch == 1)
    vkCmdBindDescriptorSets(cb, point, pipelineLayout, 0, 1, &set, 0, nullptr);
  vkCmdPushConstants(cb, pipelineLayout, stage, 0, 4, &n);
  if (queries) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
  for (uint32_t i=0; i<batch; ++i) {
    if (batch > 1) {
      // Apply the same write ordering to both sweep arms.
      if (sweepSlots && i == 8) {
        VkMemoryBarrier order{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        order.srcAccessMask = order.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &order, 0, nullptr, 0, nullptr);
      }
      uint32_t offset = uint32_t((i % slotsUsed) * single);
      vkCmdBindDescriptorSets(cb, point, pipelineLayout, 0, 1, &set, 1, &offset);
    }
    vkCmdDispatch(cb, (n + w - 1) / w, 1, 1);
  }
  if (queries) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 1, &barrier, 0, nullptr, 0, nullptr);
  VK(vkEndCommandBuffer(cb));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cb;
  vector<double> times, gpuTimes;
  if (hostOnly) {
    // The compute barrier at the end of each replay orders slot reuse.
    VK(vkQueueSubmit(q, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
    auto start = chrono::steady_clock::now();
    for (int replay = 0; replay < 9; ++replay)
      VK(vkQueueSubmit(q, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
    auto elapsed = chrono::steady_clock::now() - start;
    times.push_back(chrono::duration<double, micro>(elapsed).count() / 9);
  } else for (int i = 0; i < (n >= 65536 ? 10 : 1); i++) {
    auto start = chrono::steady_clock::now();
    VK(vkQueueSubmit(q, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
    times.push_back(
        chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count());
    if (queries) {
      uint64_t ticks[2];
      VK(vkGetQueryPoolResults(dev, queries, 0, 2, sizeof ticks, ticks, sizeof(uint64_t),
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
      const uint64_t mask = ~uint64_t(0) >> (64 - bits);
      gpuTimes.push_back(((ticks[1] - ticks[0]) & mask) *
                         double(props.limits.timestampPeriod) / 1000.0);
    }
    if (!i && vkMode.empty()) memcpy(data, mapped, bytes);
  }
  if (!vkMode.empty()) {
    if (staged) transfer(false);
    memcpy(data, mapped, single);
    for (uint32_t i=1; i<slotsUsed; ++i) {
      if (memcmp(data, static_cast<char *>(mapped) + single*i, single)) {
        cerr << "Mismatch in Vulkan batch slot " << i;
        exit(10);
      }
    }
    cerr << "Vulkan policy=" << vkMode << " type=" << idx
         << " device_local=" << bool(mem.memoryTypes[idx].propertyFlags &
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
         << " staged=" << staged << " gpu_median_us=";
    if (queries) {
      sort(gpuTimes.begin() + 1, gpuTimes.end());
      cerr << gpuTimes[gpuTimes.size()/2] / batch;
      vkDestroyQueryPool(dev, queries, nullptr);
    } else cerr << "unavailable";
    cerr << endl;
  }
  sort(times.begin() + 1, times.end());
  cerr << props.deviceName << " " << props.driverVersion << "\t"
       << times[times.size() / 2] / batch << endl;
  vkDestroyCommandPool(dev, cp, nullptr);
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyShaderModule(dev, module, nullptr);
  vkDestroyPipelineLayout(dev, pipelineLayout, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyDescriptorSetLayout(dev, layout, nullptr);
  vkUnmapMemory(dev, memory);
  vkDestroyBuffer(dev, buf, nullptr);
  if (staged) {
    vkDestroyBuffer(dev, staging, nullptr);
    vkFreeMemory(dev, localMemory, nullptr);
  }
  vkFreeMemory(dev, memory, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(instance, nullptr);
}
