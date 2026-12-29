#pragma once
// Diagnostics only, enabled by MOENET_GPU_SHADERS=1. Needs the patched Vulkan
// backend, which the Windows build does not compile yet. Vulkan compiles a pipeline
// when an operation first needs it. Name each one together with the batch that
// had to wait for it. Requests are counted by their batch at position zero, so
// with warm-up request 1 is the warm-up and later requests should print nothing.
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>

namespace moenet_native {
class ShaderLog {
    std::mutex mutex;
    std::string lines;
    int count=0,request=0;
    double shaderc=0,driver=0;
    bool enabled=false;

    // The patched backend reports "MOENET_SHADER name shadercMs driverMs". The
    // callback is process-wide, so pass every other message on as before.
    static void receive(ggml_log_level,const char *text,void *self) {
        char name[256];
        double a=0,b=0;
        if(std::sscanf(text,"MOENET_SHADER %255s %lf %lf",name,&a,&b)!=3) {
            std::fputs(text,stderr);
            return;
        }
        auto &log=*static_cast<ShaderLog *>(self);
        std::lock_guard<std::mutex> lock(log.mutex);
        char item[320];
        std::snprintf(item,sizeof(item),"%s[\"%s\",%.1f,%.1f]",log.count?",":"",name,a,b);
        log.lines+=item;
        ++log.count;
        log.shaderc+=a;
        log.driver+=b;
    }
public:
    void start() {
        const char *value=std::getenv("MOENET_GPU_SHADERS");
        enabled=value && std::string_view(value)=="1";
        if(enabled) ggml_log_set(receive,this);
    }
    // Call after each batch. first marks the phase that opens a request.
    void batch(const char *phase,int pos,int rows,bool first=false) {
        if(!enabled) return;
        std::lock_guard<std::mutex> lock(mutex);
        if(first && pos==0) ++request;
        if(!count) return;
        std::fprintf(stderr,"MOENET_GPU_SHADERS {\"request\":%d,\"phase\":\"%s\",\"pos\":%d,\"rows\":%d,\"count\":%d,"
            "\"shadercMs\":%.1f,\"driverMs\":%.1f,\"pipelines\":[%s]}\n",request,phase,pos,rows,count,shaderc,driver,lines.c_str());
        lines.clear();
        count=0;
        shaderc=driver=0;
    }
};
inline ShaderLog shader_log;
}
