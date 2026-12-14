// One persistent device, four pipelines, one coherent buffer per projection.
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
using namespace std;
#define VK(call) do { auto status=(call); if(status){cerr<<#call<<" failed "<<status<<endl; return 1;} }while(0)
struct Buffer {
  VkBuffer handle{};
  VkDeviceMemory memory{};
  uint32_t cols=0, channels=0, bytes=0;
  char* ptr=nullptr;
};
int main(int argc,char** argv){
  if(argc!=5 && argc!=6) return 2;
#ifdef _WIN32
  _setmode(0,_O_BINARY);
  _setmode(1,_O_BINARY);
#endif
  ios::sync_with_stdio(false);
  VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  VkInstance instance;
  VK(vkCreateInstance(&ic, nullptr, &instance));
  uint32_t count = 0;
  VK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
  vector<VkPhysicalDevice> devices(count);
  VK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
  if(!count) return 5;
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
  auto storage=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  auto stage=VK_SHADER_STAGE_COMPUTE_BIT;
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
  VkPushConstantRange range{stage, 0, 12};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = pl.pushConstantRangeCount = 1;
  pl.pSetLayouts = &layout;
  pl.pPushConstantRanges = &range;
  VkPipelineLayout pipelineLayout;
  VK(vkCreatePipelineLayout(dev, &pl, nullptr, &pipelineLayout));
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
  cerr<<"Persistent Vulkan device: "<<props.deviceName<<endl;
  VkPhysicalDeviceMemoryProperties mem;
  vkGetPhysicalDeviceMemoryProperties(gpu,&mem);
  VkPipeline pipelines[4]{};
  for(int i=0;i<4;++i){
    ifstream file(argv[i+1],ios::binary|ios::ate);
    auto len=static_cast<streamoff>(file.tellg());
    if(len<=0 || len%4 || len>1048576) return 3;
    vector<uint32_t> words(len/4);
    file.seekg(0);
    if(!file.read((char*)words.data(),len)) return 3;
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize=len; sm.pCode=words.data();
    VkShaderModule module;
    VK(vkCreateShaderModule(dev,&sm,nullptr,&module));
    VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pc.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pc.stage.stage=stage; pc.stage.module=module; pc.stage.pName="main";
    pc.layout=pipelineLayout;
    VK(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pc,nullptr,&pipelines[i]));
    vkDestroyShaderModule(dev,module,nullptr);
  }
  Buffer buffers[156]{};
  // Keep OS reads and writes away from write-combined device memory.
  vector<char> staging;
  uint32_t h[5];
  while(cin.read((char*)h,sizeof h)){
    auto [op,id,rows,cols,channels]=h;
    if(op>3 || id>=156 || !rows || rows>32) return 4;
    bool linear=op==3;
    uint32_t stride=op==2?5632:2048;
    if(linear){
      if(!id || !cols || !channels || cols>5632 || channels>5632) return 4;
    }else if(id || cols!=stride || channels!=stride) return 4;
    auto &b=buffers[id];
    uint32_t weights=linear?cols*channels:0;
    uint32_t n=rows*cols, m=rows*channels;
    if(!b.ptr){
      b.bytes=4*(linear?weights+32*(cols+channels):3*32*5632);
      b.cols=cols; b.channels=channels;
      if(b.bytes>props.limits.maxStorageBufferRange) return 5;
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.size=b.bytes; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      VK(vkCreateBuffer(dev,&bi,nullptr,&b.handle));
      VkMemoryRequirements req;
      vkGetBufferMemoryRequirements(dev,b.handle,&req);
      VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      ai.allocationSize=req.size;
      auto &idx=ai.memoryTypeIndex;
      unsigned flags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      while(idx<mem.memoryTypeCount && (!(req.memoryTypeBits&(1u<<idx)) ||
            (mem.memoryTypes[idx].propertyFlags&flags)!=flags)) ++idx;
      if(idx==mem.memoryTypeCount){cerr<<"No mappable local heap. Retry without --resident."<<endl;return 6;}
      VK(vkAllocateMemory(dev,&ai,nullptr,&b.memory));
      VK(vkBindBufferMemory(dev,b.handle,b.memory,0));
      void* ptr;
      VK(vkMapMemory(dev,b.memory,0,b.bytes,0,&ptr));
      b.ptr=(char*)ptr;
      if(weights){
        staging.resize(4*weights);
        if(argc==6){
          ifstream bulk(string(argv[5])+"-"+to_string(id),ios::binary);
          if(!bulk.read(staging.data(),staging.size())){
            cerr<<"Weight transfer failed at slot "<<id<<endl;
            return 7;
          }
        }else if(!cin.read(staging.data(),staging.size())) return 7;
        memcpy(b.ptr,staging.data(),staging.size());
      }
    }else if(linear && (cols!=b.cols || channels!=b.channels)) return 8;
    auto input=b.ptr+4*weights;
    uint32_t bytes=4*n*(linear?1:2);
    staging.resize(bytes);
    if(!cin.read(staging.data(),bytes)) return 9;
    memcpy(input,staging.data(),bytes);
    memset(input+bytes,0xff,4*m);
    VK(vkResetCommandPool(dev,cp,0));
    VkDescriptorBufferInfo info{b.handle,0,b.bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet=set; write.descriptorCount=1; write.descriptorType=storage;
    write.pBufferInfo=&info;
    vkUpdateDescriptorSets(dev,1,&write,0,nullptr);
    VK(vkBeginCommandBuffer(cb,&begin));
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[op]);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,&set,0,nullptr);
    uint32_t params[]={linear?rows:n,cols,channels};
    vkCmdPushConstants(cb,pipelineLayout,stage,0,12,params);
    vkCmdDispatch(cb,linear?channels:(op==0?rows:n/(op==1?64:256)),linear?rows:1,1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);
    VK(vkEndCommandBuffer(cb));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount=1; submit.pCommandBuffers=&cb;
    VK(vkQueueSubmit(q,1,&submit,VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
    staging.resize(4*m);
    memcpy(staging.data(),input+bytes,4*m);
    if(!cout.write(staging.data(),4*m).flush()) return 10;
  }
  vkDestroyCommandPool(dev,cp,nullptr);
  vkDestroyDescriptorPool(dev,pool,nullptr);
  for(auto &b:buffers) if(b.ptr){
    vkUnmapMemory(dev,b.memory);
    vkDestroyBuffer(dev,b.handle,nullptr);
    vkFreeMemory(dev,b.memory,nullptr);
  }
  for(auto pipeline:pipelines) vkDestroyPipeline(dev,pipeline,nullptr);
  vkDestroyPipelineLayout(dev,pipelineLayout,nullptr);
  vkDestroyDescriptorSetLayout(dev,layout,nullptr);
  vkDestroyDevice(dev,nullptr);
  vkDestroyInstance(instance,nullptr);
}
