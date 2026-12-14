// One persistent device, optional projection variants, one coherent buffer per projection.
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
#ifndef MODEL_H
#define MODEL_H 2048
#define MODEL_F 5632
#define MODEL_L 22
#define MODEL_D 256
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
  if(argc!=3 && argc!=4 && argc!=5 && argc!=6) return 2;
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
  if(argc>=4) cerr<<"Tuning on "<<props.deviceName<<endl;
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
  VkDescriptorSetLayoutBinding binding[2]={{0,storage,1,stage,nullptr},{1,storage,1,stage,nullptr}};
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 2;
  li.pBindings = binding;
  VkDescriptorSetLayout layout;
  VK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &layout));
  constexpr unsigned H=MODEL_H,F=MODEL_F,L=MODEL_L,D=MODEL_D,T=256, KV=4*H+2*F;
  VkDescriptorPoolSize size{storage, 18*L};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = 9*L; pi.poolSizeCount = 1;
  pi.pPoolSizes = &size;
  VkDescriptorPool pool;
  VK(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
  VkDescriptorSetAllocateInfo sa{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  sa.descriptorPool = pool;
  sa.descriptorSetCount = 1;
  sa.pSetLayouts = &layout;
  VkDescriptorSet sets[9*L];
  for(auto &set:sets){VK(vkAllocateDescriptorSets(dev, &sa, &set));}
  VkPushConstantRange range{stage, 0, 24};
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
  VkPhysicalDeviceMemoryProperties mem;
  vkGetPhysicalDeviceMemoryProperties(gpu,&mem);
  vector<VkPipeline> pipelines(argc-2);
  for(int i=0;i<argc-2;++i){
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

  // Slot zero contains activations and the per-layer 256-position KV cache.
  const unsigned sizes[]={H,H*H,H*D,H*D,H*H,H,H*F,H*F,H*F};
  if(argc==4 && (H/D)%2) return 11;
  const unsigned stride=T*2*D;
  Buffer buffers[9*L+1]{};
  vector<char> staging;
  for(unsigned id=0;id<=9*L;++id){
      auto &b=buffers[id];
      b.bytes=4*(id?sizes[(id-1)%9]:KV+L*stride);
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

      if(!id) continue;
      char ready;
      if(!cin.get(ready) || ready!='W') return 7;
      staging.resize(b.bytes);
      ifstream file(string(argv[argc-1])+"-"+to_string(id),ios::binary);
      if(!file.read(staging.data(),b.bytes)) return 8;
      file.close();
      memcpy(b.ptr,staging.data(),b.bytes);
      for(unsigned i=0;i<2;++i){
        auto &bound=buffers[i?id:0];
        VkDescriptorBufferInfo info{bound.handle,0,bound.bytes};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet=sets[id-1]; write.dstBinding=i; write.descriptorCount=1;
        write.descriptorType=storage; write.pBufferInfo=&info;
        vkUpdateDescriptorSets(dev,1,&write,0,nullptr);
      }
      cout.put('K').flush();
  }
  staging.resize(H*4);
  VkQueryPool timestamps = VK_NULL_HANDLE;
  const unsigned bits = families[family].timestampValidBits;
  if(argc==6 && bits && props.limits.timestampPeriod>0){
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType=VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount=2;
    if(vkCreateQueryPool(dev,&info,nullptr,&timestamps)!=VK_SUCCESS) timestamps=VK_NULL_HANDLE;
  }
  unsigned pos,next=0;
  while(cin.read((char*)&pos,4)){
    // Only the diagnostic pass requests two timestamps around the decoder.
    const bool profile=(pos & 0x80000000u)!=0;
    pos &= 0x7fffffffu;
    unsigned variant=pos>>16;
    if(variant>=pipelines.size()) return 9;
    pos &= 65535u;
    if(pos>=T || (pos && pos!=next) || !cin.read(staging.data(),4*H)) return 9;
    next=pos+1;
    memcpy(buffers[0].ptr,staging.data(),4*H);
    VK(vkResetCommandPool(dev,cp,0));
    VK(vkBeginCommandBuffer(cb,&begin));
    if(profile && timestamps){
      vkCmdResetQueryPool(cb,timestamps,0,2);
      vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timestamps,0);
    }
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipelines[variant]);
    for(unsigned l=0;l<L;++l){
      const unsigned cache=KV+l*stride;
      auto run=[&](unsigned slot,unsigned op,unsigned src,unsigned dst,unsigned cols,unsigned groups){
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&barrier,0,nullptr,0,nullptr);
        vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipelineLayout,0,1,&sets[l*9+slot],0,nullptr);
        unsigned args[]={op,src,dst,cols,pos,cache};
        vkCmdPushConstants(cb,pipelineLayout,stage,0,sizeof args,args);
        vkCmdDispatch(cb,(argc!=4 && variant<3 && (op==1 || op==2)) ? groups>>variant : groups,1,1);
      };
      constexpr unsigned N=H,Q=2*H,A=3*H,G=4*H,U=G+F;
      run(0,0,0,N,0,1); // input RMSNorm
      run(1,1,N,Q,H,H);
      run(2,1,N,cache+pos*2*D,H,D);
      run(3,1,N,cache+pos*2*D+D,H,D);
      run(0,3,Q,0,0,(H+D)/64); // RoPE
      run(0,4,Q,A,0,(argc==4 && variant==1) ? H/128 : H/64); // attention
      run(4,2,A,0,H,H); // output projection plus residual
      run(5,0,0,N,0,1);
      run(6,1,N,G,H,F);
      run(7,1,N,U,H,F);
      run(0,5,G,U,0,F/64);
      run(8,2,G,0,F,H);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);
    if(profile && timestamps)
      vkCmdWriteTimestamp(cb,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
    VK(vkEndCommandBuffer(cb));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount=1; submit.pCommandBuffers=&cb;
    VK(vkQueueSubmit(q,1,&submit,VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(q));
    memcpy(staging.data(),buffers[0].ptr,4*H);
    if(profile){
      double ms=-1;
      uint64_t ticks[2]{};
      if(timestamps && vkGetQueryPoolResults(dev,timestamps,0,2,sizeof ticks,ticks,sizeof(uint64_t),
          VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)==VK_SUCCESS){
        uint64_t mask=~uint64_t(0)>>(64-bits);
        ms=double((ticks[1]-ticks[0])&mask)*props.limits.timestampPeriod/1e6;
      }
      cout.write((char*)&ms,sizeof ms);
    }
    if(!cout.write(staging.data(),4*H).flush()) return 10;
  }
  if(timestamps) vkDestroyQueryPool(dev,timestamps,nullptr);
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
