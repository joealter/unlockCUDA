#include <cstring>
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
  VkInstance instance;
  VK(vkCreateInstance(&ic, nullptr, &instance));
  uint32_t count = 0;
  VK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
  vector<VkPhysicalDevice> devices(count);
  VK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
  auto gpu = devices.at(getenv("UC_DEVICE") ? atoi(getenv("UC_DEVICE")) : 0);
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(gpu, &props);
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
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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
  VkDeviceMemory memory;
  VK(vkAllocateMemory(dev, &ai, nullptr, &memory));
  VK(vkBindBufferMemory(dev, buf, memory, 0));
  void *mapped;
  VK(vkMapMemory(dev, memory, 0, bytes, 0, &mapped));
  memcpy(mapped, data, bytes);
  auto stage = VK_SHADER_STAGE_COMPUTE_BIT;
  auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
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
  VkDescriptorBufferInfo info{buf, 0, bytes};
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
  VK(vkBeginCommandBuffer(cb, &begin));
  auto point = VK_PIPELINE_BIND_POINT_COMPUTE;
  vkCmdBindPipeline(cb, point, pipeline);
  vkCmdBindDescriptorSets(cb, point, pipelineLayout, 0, 1, &set, 0, nullptr);
  vkCmdPushConstants(cb, pipelineLayout, stage, 0, 4, &n);
  vkCmdDispatch(cb, (n + w - 1) / w, 1, 1);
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
  vector<double> times;
  for (int i = 0; i < (n >= 65536 ? 10 : 1); i++) {
    auto start = chrono::steady_clock::now();
    VK(vkQueueSubmit(q, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
    times.push_back(
        chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count());
    if (!i)
      memcpy(data, mapped, bytes);
  }
  sort(times.begin() + 1, times.end());
  cerr << props.deviceName << " " << props.driverVersion << "\t"
       << times[times.size() / 2] << endl;
  vkDestroyCommandPool(dev, cp, nullptr);
  vkDestroyPipeline(dev, pipeline, nullptr);
  vkDestroyShaderModule(dev, module, nullptr);
  vkDestroyPipelineLayout(dev, pipelineLayout, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyDescriptorSetLayout(dev, layout, nullptr);
  vkUnmapMemory(dev, memory);
  vkDestroyBuffer(dev, buf, nullptr);
  vkFreeMemory(dev, memory, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(instance, nullptr);
}
