// The engine of engine.hpp with Metal. Automatic reference counting; the shaders are compiled by macOS when the device is
// opened, so building needs only the Command Line Tools. SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

// Runtime availability alone cannot hide unknown identifiers from the 14.x SDK.
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#define MNB_METAL_RESIDENCY 1
#else
#define MNB_METAL_RESIDENCY 0
#endif

namespace {

// Written by build.sh: `char` arrays with the text of the shaders.
#include "shaders.inc"

using mmt::facts;

std::string text(NSString *s) { return s && [s UTF8String] ? std::string([s UTF8String]) : std::string(); }
std::string text(NSError *e) { return e ? text([e localizedDescription]) : std::string("unknown error"); }

// GPUs with unified memory of family 7 (M1) and later: they have simdgroups of 32 threads and simdgroup matrices.
NSArray<id<MTLDevice>> *devices() {
    static NSArray<id<MTLDevice>> *list = nil;
    static std::once_flag once;
    std::call_once(once, [] {
        NSMutableArray<id<MTLDevice>> *found = [NSMutableArray array];
        for (id<MTLDevice> d in MTLCopyAllDevices())
            if ([d hasUnifiedMemory] && [d supportsFamily:MTLGPUFamilyApple7]) [found addObject:d];
        list = found;
    });
    return list;
}

struct buffer { id<MTLBuffer> metal; size_t bytes; };

struct metal_engine : mmt::engine {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library, tensor_library;
    id<MTLCommandBuffer> commands;          // being recorded
    id<MTLComputeCommandEncoder> encoder;
    std::vector<id<MTLCommandBuffer>> sent;  // committed, not yet checked
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    std::map<uintptr_t, buffer> buffers;     // by host address
#if MNB_METAL_RESIDENCY
    id<NSObject> residency;                  // MTLResidencySet on macOS 15 and later
#endif
    uint32_t recorded = 0;

    explicit metal_engine(id<MTLDevice> d) : device(d) {
        queue = [device newCommandQueue];
        if (!queue) throw std::runtime_error("Metal gave no command queue");
        library = compile(std::string(text_params) + text_common + text_baseline + text_simd, 0);
#if MNB_METAL_RESIDENCY
        if (@available(macOS 15.0, *)) {
            NSError *error = nil;
            id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
            if (set) {
                [queue addResidencySet:set];
                residency = set;
            }
        }
#endif
    }
    ~metal_engine() override {
        @autoreleasepool {
            try { wait(); } catch (...) {}
#if MNB_METAL_RESIDENCY
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> set = (id<MTLResidencySet>) residency;
                if (set) {
                    [set endResidency];
                    [queue removeResidencySet:set];
                }
            }
#endif
        }
    }

    // Safe math: the codes need correctly rounded division, and infinities are used. Metal's default is fast math.
    id<MTLLibrary> compile(const std::string &kernels, uint32_t tensors) {
        std::string source = "#include <metal_stdlib>\nusing namespace metal;\n";
        if (tensors) source += "#define MNB_FEWEST_ROWS " + std::to_string(tensors) + "\n";
        source += kernels;
        MTLCompileOptions *options = [MTLCompileOptions new];
        // This also sets mathFloatingPointFunctions to precise with newer SDKs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        if (tensors) {
            if (@available(macOS 26.0, *)) options.languageVersion = (MTLLanguageVersion) (4 << 16);  // 4.0; older SDKs lack the name
            else throw std::runtime_error("tensor operations need macOS 26");
        }
        NSError *error = nil;
        id<MTLLibrary> made = nil;
        @try {
            made = [device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:options error:&error];
        } @catch (NSException *e) {
            throw std::runtime_error("Metal refused the shader options: " + mmt::first_error(text([e reason])));
        }
        if (!made) throw std::runtime_error("Metal could not compile the shaders: " + mmt::first_error(text(error)));
        return made;
    }

    bool tensors(uint32_t fewest, std::string &why) override {
        @autoreleasepool {
            try {
                tensor_library = compile(std::string(text_params) + text_common + text_tensor, fewest);
                for (const char *old : {"product_tensor_8", "product_tensor_16"}) pipelines.erase(old);
                return true;
            } catch (const std::exception &e) { why = e.what(); }
            return false;
        }
    }

    id<MTLComputePipelineState> pipeline(const char *name) {
        const auto it = pipelines.find(name);
        if (it != pipelines.end()) return it->second;
        NSString *function = [NSString stringWithUTF8String:name];
        id<MTLFunction> f = [library newFunctionWithName:function];
        if (!f && tensor_library) f = [tensor_library newFunctionWithName:function];
        if (!f) throw std::runtime_error(std::string("no kernel ") + name);
        NSError *error = nil;
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:&error];
        if (!p) throw std::runtime_error(std::string("Metal could not build the kernel ") + name + ": " + mmt::first_error(text(error)));
        if ([p threadExecutionWidth] != 32) throw std::runtime_error(std::string("the kernel ") + name + " does not run with 32 threads per simdgroup");
        pipelines[name] = p;
        return p;
    }

    void *alloc(size_t bytes, const char *what) override {
        @autoreleasepool {
            id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b || ![b contents]) throw std::runtime_error(std::string("out of memory for ") + what + " (" + std::to_string(bytes) + " bytes)");
            buffers[(uintptr_t) [b contents]] = {b, bytes};
#if MNB_METAL_RESIDENCY
            if (@available(macOS 15.0, *)) [(id<MTLResidencySet>) residency addAllocation:b];
#endif
            return [b contents];
        }
    }
    void free(void *p) override {
        @autoreleasepool {
            const auto it = buffers.find((uintptr_t) p);
            if (it == buffers.end()) return;
#if MNB_METAL_RESIDENCY
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> set = (id<MTLResidencySet>) residency;
                [set removeAllocation:it->second.metal];
                if (it->second.bytes >= 1u << 20) [set commit];  // until then the set holds the memory
            }
#endif
            buffers.erase(it);
        }
    }

    void run(const char *kernel, const void *params, size_t bytes, std::initializer_list<const void *> list, uint32_t x, uint32_t y, uint32_t group) override {
        @autoreleasepool {
            id<MTLComputePipelineState> p = pipeline(kernel);
            if (!x || !y || !group || group > [p maxTotalThreadsPerThreadgroup]) throw std::runtime_error(std::string("the kernel ") + kernel + " cannot run with this group size");
            if (!encoder) {
                commands = [queue commandBuffer];
                encoder = [commands computeCommandEncoder];  // serial: every run sees the results of the ones before
                if (!encoder) {
                    commands = nil;  // otherwise later runs would seem to succeed
                    throw std::runtime_error("Metal gave no command encoder");
                }
            }
            [encoder setComputePipelineState:p];
            [encoder setBytes:params length:bytes atIndex:0];
            NSUInteger index = 1;
            for (const void *q : list) {
                auto it = buffers.upper_bound((uintptr_t) q);
                if (it == buffers.begin() || (uintptr_t) q >= (--it)->first + it->second.bytes) throw std::runtime_error(std::string("not a buffer in ") + kernel);
                [encoder setBuffer:it->second.metal offset:(uintptr_t) q - it->first atIndex:index++];
            }
            [encoder dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            if (++recorded >= 64) flush();
        }
    }

    void flush() override {
        @autoreleasepool {
            if (!encoder) return;
            [encoder endEncoding];
            [commands commit];
            sent.push_back(commands);
            encoder = nil;
            commands = nil;
            recorded = 0;
        }
    }

    void wait() override {
        @autoreleasepool {
            flush();
            if (sent.empty()) return;
            [sent.back() waitUntilCompleted];  // one queue: the earlier ones are done too
            std::string wrong;
            for (id<MTLCommandBuffer> c : sent) {
                if ([c status] != MTLCommandBufferStatusCompleted) [c waitUntilCompleted];
                if (wrong.empty() && ([c status] == MTLCommandBufferStatusError || [c error])) wrong = "the GPU reported an error: " + mmt::first_error(text([c error]));
            }
            sent.clear();
            if (!wrong.empty()) throw std::runtime_error(wrong);
        }
    }

    void keep() override {
#if MNB_METAL_RESIDENCY
        @autoreleasepool {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> set = (id<MTLResidencySet>) residency;
                [set commit];
                [set requestResidency];
            }
        }
#endif
    }
};

}  // namespace

namespace mmt {

int count() {
    @autoreleasepool { return (int) [devices() count]; }
}

facts query(int index) {
    @autoreleasepool {
        id<MTLDevice> d = [devices() objectAtIndex:(NSUInteger) index];
        facts f;
        f.name = text([d name]);
        if (@available(macOS 14.0, *)) f.arch = text([[d architecture] name]);
        if (f.arch.empty()) f.arch = "apple_gpu";
        const NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
        f.driver = "macOS " + std::to_string(v.majorVersion) + "." + std::to_string(v.minorVersion) + "." + std::to_string(v.patchVersion);
        f.memory_total = [d recommendedMaxWorkingSetSize];
        const uint64_t used = [d currentAllocatedSize];  // by this process only
        f.memory_free = f.memory_total > used ? f.memory_total - used : 0;
        f.max_allocation = [d maxBufferLength];
        f.matrix_unit = [d supportsFamily:(MTLGPUFamily) 1010];  // MTLGPUFamilyApple10 (M5); older SDKs lack the name
        return f;
    }
}

std::unique_ptr<engine> open(int index) {
    @autoreleasepool { return std::make_unique<metal_engine>([devices() objectAtIndex:(NSUInteger) index]); }
}

}  // namespace mmt
