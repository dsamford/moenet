// Loads a backend library that sits next to the executable.
#pragma once
#include "../moenet_backend.h"
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace mnb {
// The native GPU backends of this system, in the order in which a worker tries them.
#ifdef __APPLE__
#define MNB_GPU_BACKENDS "metal"
#else
#define MNB_GPU_BACKENDS "hip","cuda","sycl"
#endif
inline std::string program_dir() {
#ifdef _WIN32
    char path[4096]; const DWORD n=GetModuleFileNameA(nullptr,path,sizeof(path));
    const char *cut="\\/";
#elif defined(__APPLE__)
    char named[4096],path[4096]; uint32_t space=sizeof(named);
    if(_NSGetExecutablePath(named,&space) || !realpath(named,path)) throw std::runtime_error("cannot locate the program folder");
    const size_t n=std::strlen(path);
    const char *cut="/";
#else
    char path[4096]; const ssize_t n=readlink("/proc/self/exe",path,sizeof(path));
    const char *cut="/";
#endif
    if(n<=0 || size_t(n)>=sizeof(path)) throw std::runtime_error("cannot locate the program folder");
    const std::string s(path,size_t(n));
    return s.substr(0,s.find_last_of(cut)+1);
}

#define MNB_FUNCTIONS(X) X(abi_version) X(backend_name) X(device_count) X(device_query) X(open) X(close) X(path) \
    X(last_error) X(segment_create) X(segment_tensor) X(segment_finish) X(segment_destroy) X(segment_reset) \
    X(segment_decode) X(segment_rollback) X(segment_seek) X(segment_warm) X(segment_memory) X(segment_check)

struct Library {
#define MNB_POINTER(f) decltype(&mnb_##f) f=nullptr;
    MNB_FUNCTIONS(MNB_POINTER)
#undef MNB_POINTER
    decltype(&mnb_device_location) device_location=nullptr; // optional
    mnb_bind_experts_v1_fn bind_experts_v1=nullptr;
    mnb_expert_memory_v1_fn expert_memory_v1=nullptr;
    mnb_expert_read_v2_fn expert_read_v2=nullptr;
    mnb_pool_create_v1_fn pool_create_v1=nullptr;
    mnb_pool_destroy_v1_fn pool_destroy_v1=nullptr;
    mnb_pool_tensor_v1_fn pool_tensor_v1=nullptr;
    mnb_pool_start_v1_fn pool_start_v1=nullptr;
    mnb_pool_finish_v1_fn pool_finish_v1=nullptr;
    mnb_pool_memory_v1_fn pool_memory_v1=nullptr;
    mnb_place_experts_v1_fn place_experts_v1=nullptr;
    mnb_place_times_v1_fn place_times_v1=nullptr;
    bool has_pool() const {return pool_create_v1 && pool_destroy_v1 && pool_tensor_v1 && pool_start_v1 && pool_finish_v1 && pool_memory_v1 && device_location;}
    std::string why; // the reason when it did not load

    explicit Library(const std::string &name) {
        if(name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_")!=std::string::npos) {
            why="invalid backend name";
            return;
        }
#ifdef _WIN32
        HMODULE lib=LoadLibraryA((program_dir()+"moenet_"+name+".dll").c_str());
        if(!lib) {why="library missing, or its GPU runtime is not installed"; return;}
        const auto find=[&](const char *f) {return reinterpret_cast<void *>(GetProcAddress(lib,f));};
#else
        // On a shared machine, OpenMP threads that spin while they wait slow the CPU
        // reference down many times over. Read by the OpenMP runtime when it loads.
        setenv("OMP_WAIT_POLICY","passive",0);
#ifdef __APPLE__
        const char *suffix=".dylib";
#else
        const char *suffix=".so";
#endif
        void *lib=dlopen((program_dir()+"libmoenet_"+name+suffix).c_str(),RTLD_NOW|RTLD_LOCAL);
        if(!lib) {why="library missing, or its GPU runtime is not installed"; return;}
        const auto find=[&](const char *f) {return dlsym(lib,f);};
#endif
#define MNB_FIND(f) f=reinterpret_cast<decltype(f)>(find("mnb_" #f)); if(!f) {why="missing function mnb_" #f; return;}
        MNB_FUNCTIONS(MNB_FIND)
#undef MNB_FIND
        device_location=reinterpret_cast<decltype(device_location)>(find("mnb_device_location"));
        bind_experts_v1=reinterpret_cast<mnb_bind_experts_v1_fn>(find("mnb_bind_experts_v1"));
        expert_memory_v1=reinterpret_cast<mnb_expert_memory_v1_fn>(find("mnb_expert_memory_v1"));
        expert_read_v2=reinterpret_cast<mnb_expert_read_v2_fn>(find("mnb_expert_read_v2"));
        pool_create_v1=reinterpret_cast<mnb_pool_create_v1_fn>(find("mnb_pool_create_v1"));
        pool_destroy_v1=reinterpret_cast<mnb_pool_destroy_v1_fn>(find("mnb_pool_destroy_v1"));
        pool_tensor_v1=reinterpret_cast<mnb_pool_tensor_v1_fn>(find("mnb_pool_tensor_v1"));
        pool_start_v1=reinterpret_cast<mnb_pool_start_v1_fn>(find("mnb_pool_start_v1"));
        pool_finish_v1=reinterpret_cast<mnb_pool_finish_v1_fn>(find("mnb_pool_finish_v1"));
        pool_memory_v1=reinterpret_cast<mnb_pool_memory_v1_fn>(find("mnb_pool_memory_v1"));
        place_experts_v1=reinterpret_cast<mnb_place_experts_v1_fn>(find("mnb_place_experts_v1"));
        place_times_v1=reinterpret_cast<mnb_place_times_v1_fn>(find("mnb_place_times_v1"));
        if(abi_version()!=MNB_ABI_VERSION) why="wrong interface version";
        else if(name!=backend_name()) why="wrong library";
    }
    explicit operator bool() const {return why.empty();}
};

// The libraries of one backend, whose devices are counted through. NVIDIA cards before Ampere need a library built with an
// older toolkit. Its cards follow those of the main library, so everything outside this program knows only "cuda".
// Each library leaves out the cards of the other.
class Backend {
    std::vector<std::unique_ptr<Library>> libs;
public:
    std::string why; // the reason when no library can be used
    explicit Backend(const std::string &name) {
        libs.push_back(std::make_unique<Library>(name));
        why=libs[0]->why;
        if(name!="cuda") return;
        auto old=std::make_unique<Library>("cuda_legacy");
        // Alone and without a card it still counts, so that the reason is the card or driver and not a missing library.
        if(!*old || (*libs[0] && old->device_count()<1)) return;
        if(!*libs[0]) libs.clear();
        libs.push_back(std::move(old));
        why.clear();
    }
    explicit operator bool() const {return why.empty();}
    int device_count() const {
        int n=0;
        for(const auto &l: libs) n+=l->device_count();
        return n;
    }
    // The library of a device. `index` becomes the number in that library.
    Library &pick(int &index) const {
        for(const auto &l: libs) {
            const int n=l->device_count();
            if(index<n || l==libs.back()) return *l;
            index-=n;
        }
        throw std::runtime_error("no such device");
    }
};

inline mnb_device_info query(const Library &lib,int index) {
    mnb_device_info i{};
    i.struct_size=sizeof(i);
    if(lib.device_query(index,&i)) throw std::runtime_error(lib.last_error(nullptr));
    return i;
}

// Faster paths that a backend knows but this device doesn't offer, with the reason. Without this, a path that broke, say
// because the system could not compile its kernels, would just be absent.
struct Missing {std::string path,why;};
inline std::vector<Missing> missing(const Library &lib,int index,const std::string &offered) {
    std::vector<Missing> list;
    if(std::string(lib.backend_name())!="metal") return list; // the others choose by the chip
    for(const char *path: {"matrix","simd"}) {
        if((","+offered+",").find(std::string(",")+path+",")!=std::string::npos) continue;
        mnb_open_options o{};
        o.struct_size=sizeof(o); o.index=index; o.path=path;
        mnb_device *dev=nullptr;
        if(!lib.open(&o,&dev)) {lib.close(dev); continue;}
        list.push_back({path,lib.last_error(nullptr)});
    }
    return list;
}

// One device and one segment, released in the right order.
struct Session {
    const Library &lib;
    mnb_device *dev=nullptr;
    mnb_segment *seg=nullptr;
    Session(const Library &l,int index,const char *path,int threads,const std::string &options={}):lib(l) {
        mnb_open_options o{};
        o.struct_size=sizeof(o); o.index=index; o.threads=threads; o.path=path;
        if(!options.empty()) o.options=options.c_str();
        if(lib.open(&o,&dev)) throw std::runtime_error(lib.last_error(nullptr));
    }
    ~Session() {drop(); lib.close(dev);}
    Session(const Session &)=delete;
    Session &operator=(const Session &)=delete;
    void drop() {if(seg) lib.segment_destroy(seg); seg=nullptr;}
    void ok(int status) const {if(status) throw std::runtime_error(std::string(lib.backend_name())+": "+lib.last_error(dev));}
    void create(const mnb_segment_desc &d) {drop(); ok(lib.segment_create(dev,&d,&seg));}
    void decode(uint32_t pos,uint32_t rows,const float *in,float *out) const {ok(lib.segment_decode(seg,pos,rows,in,out));}
    mnb_memory memory() const {mnb_memory m{}; m.struct_size=sizeof(m); ok(lib.segment_memory(seg,&m)); return m;}
};
} // namespace mnb
