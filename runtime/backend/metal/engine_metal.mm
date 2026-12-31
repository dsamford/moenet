// The engine of engine.hpp with Metal. Automatic reference counting; the shaders are compiled by macOS when the device is
// opened, so building needs only the Command Line Tools. SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <IOKit/ps/IOPowerSources.h>
#import <Metal/Metal.h>

#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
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

// macOS lowers the GPU's clock in every pause, already within 40 ms, and a batch of a few rows then takes twice as long or
// more. In longer pauses, of 2 seconds for example, it also takes back the residency of the buffers, and the next batch
// waits for that. In an output that travels between machines every round has a pause. Apple documents no way to ask for a
// higher clock, and work with gaps of 1 ms between it did not help. So this thread keeps one simdgroup counting, without gaps, from the end of a
// batch to the next one, for at most `hold`. Not in Low Power Mode, when the Mac is hot or, unless it was asked for, on
// battery. It looks at the power source at most once per second, also in the middle of a request. It repeats the request for
// residency for as long as `resident`. It has its own queue and buffer, so it cannot change a result.
class keep_awake {
    using clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds hold{900}, request{500}, look{1000};
    static constexpr std::chrono::minutes resident{3};
    id<MTLComputePipelineState> count;  // nil: only residency
    id<MTLCommandQueue> queue;
    id<MTLBuffer> word;
    void (^ask)(void);
    std::mutex mutex;
    std::condition_variable changed;
    clock::time_point batch{};
    bool busy = false, armed = false, stop = false;
    const bool on_battery_too;
    // Only for the thread.
    bool battery = false;
    clock::time_point looked{};
    const char *said = "on";
    std::thread thread;

    // A Mac without a battery never reports this source.
    void look_at_power() {
        const auto now = clock::now();
        if (on_battery_too || (looked != clock::time_point{} && now < looked + look)) return;
        looked = now;
        const CFTypeRef sources = IOPSCopyPowerSourcesInfo();
        const CFStringRef source = sources ? IOPSGetProvidingPowerSourceType(sources) : nullptr;  // not ours to release
        battery = source && CFEqual(source, CFSTR(kIOPMBatteryPowerKey));
        if (sources) CFRelease(sources);
    }
    // One line whenever the answer changes.
    bool allowed() {
        NSProcessInfo *info = [NSProcessInfo processInfo];
        const char *now = battery ? "off, battery" : [info isLowPowerModeEnabled] ? "off, Low Power Mode" :
                          [info thermalState] >= NSProcessInfoThermalStateSerious ? "off, hot" : "on";
        if (std::strcmp(now, said)) std::fprintf(stderr, "MOENET_GPU_KEEP_AWAKE %s\n", now);
        said = now;
        return !std::strcmp(now, "on");
    }
    id<MTLCommandBuffer> start() {
        id<MTLCommandBuffer> c = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        if (!e) return nil;
        [e setComputePipelineState:count];
        [e setBuffer:word offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [c commit];
        return c;
    }
    void run() {
        clock::time_point asked{};
        std::unique_lock<std::mutex> lock(mutex);
        while (!stop) {
            if (busy || !armed) { changed.wait(lock); continue; }
            const auto end = batch;
            const auto now = clock::now();
            if (now >= end + resident) { armed = false; continue; }
            lock.unlock();
            @autoreleasepool {
                if (now >= std::max(asked, end) + request) { ask(); asked = clock::now(); }
                if (battery || looked == clock::time_point{}) look_at_power();
                if (count && now < end + hold && allowed()) {
                    // Two at a time: the next one waits on the GPU when one ends.
                    id<MTLCommandBuffer> first = start(), second = start();
                    look_at_power();  // may take a moment, so not before the GPU is busy
                    lock.lock();
                    while (!stop && !busy && !battery && first && second && clock::now() < end + hold && clock::now() < std::max(asked, end) + request) {
                        lock.unlock();
                        [first waitUntilCompleted];
                        first = [first status] == MTLCommandBufferStatusCompleted ? second : nil;
                        second = first ? start() : nil;
                        lock.lock();
                    }
                    if (!first || !second) count = nil;  // only slower without it; a real fault shows up in the next batch
                    continue;
                }
            }
            lock.lock();
            if (!stop && !busy) changed.wait_until(lock, std::max(asked, end) + request);
        }
    }

public:
    keep_awake(id<MTLComputePipelineState> p, id<MTLCommandQueue> q, id<MTLBuffer> b, bool always, void (^residency)(void))
        : count(p), queue(q), word(b), ask(residency), on_battery_too(always), thread([this] { run(); }) {}
    ~keep_awake() {
        { std::lock_guard<std::mutex> lock(mutex); stop = true; }
        changed.notify_all();
        thread.join();
    }
    void begin() { std::lock_guard<std::mutex> lock(mutex); busy = true; }
    void end() {
        { std::lock_guard<std::mutex> lock(mutex); busy = false; armed = true; batch = clock::now(); }
        changed.notify_all();
    }
};
const char *const text_count =
    "kernel void moenet_count(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {\n"
    "    uint x = t + out[0];\n"
    "    for (uint i = 0; i < 300000u; ++i) x = x * 1664525u + 1013904223u;\n"
    "    out[t] = x;\n"
    "}\n";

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
    std::mutex residency_lock;               // the thread below uses the set too
    uint32_t recorded = 0;
    std::unique_ptr<keep_awake> awake;       // from keep() on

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
        awake.reset();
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
            if (@available(macOS 15.0, *)) {
                std::lock_guard<std::mutex> lock(residency_lock);
                [(id<MTLResidencySet>) residency addAllocation:b];
            }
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
                std::lock_guard<std::mutex> lock(residency_lock);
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
                if (awake && sent.empty()) awake->begin();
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
            if (awake) awake->end();
            if (!wrong.empty()) throw std::runtime_error(wrong);
        }
    }

    void stay() {
#if MNB_METAL_RESIDENCY
        if (@available(macOS 15.0, *)) {
            std::lock_guard<std::mutex> lock(residency_lock);
            [(id<MTLResidencySet>) residency requestResidency];
        }
#endif
    }

    void keep(enum engine::awake when) override {
        @autoreleasepool {
#if MNB_METAL_RESIDENCY
            if (@available(macOS 15.0, *)) {
                std::lock_guard<std::mutex> lock(residency_lock);
                [(id<MTLResidencySet>) residency commit];
            }
#endif
            stay();
            if (awake) return;
            id<MTLComputePipelineState> count = nil;
            id<MTLCommandQueue> other = nil;
            id<MTLBuffer> word = nil;
            if (when != engine::awake::never) {
                NSError *error = nil;
                id<MTLFunction> f = [compile(text_count, 0) newFunctionWithName:@"moenet_count"];
                if (f) count = [device newComputePipelineStateWithFunction:f error:&error];
                other = [device newCommandQueue];
                word = [device newBufferWithLength:128 options:MTLResourceStorageModeShared];
                if (!other || !word) count = nil;
                if (count) std::memset([word contents], 0, 128);
            }
            awake = std::make_unique<keep_awake>(count, other, word, when == engine::awake::always, ^{ stay(); });
        }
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
