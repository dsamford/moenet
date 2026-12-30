// Declarations of the Metal parts that engine_metal.mm uses, written from Apple's documentation; see ../Foundation.
// SPDX-License-Identifier: MIT
#pragma once
#include <Foundation/Foundation.h>
#define SINCE(v) __attribute__((availability(macos, introduced = v)))
typedef struct { NSUInteger width, height, depth; } MTLSize;
static inline MTLSize MTLSizeMake(NSUInteger w, NSUInteger h, NSUInteger d) { return {w, h, d}; }
typedef NS_ENUM(NSInteger, MTLGPUFamily) { MTLGPUFamilyApple7 = 1007, MTLGPUFamilyApple9 = 1009 };
typedef NS_ENUM(NSUInteger, MTLLanguageVersion) { MTLLanguageVersion3_0 = 3 << 16 };
typedef NS_ENUM(NSInteger, MTLMathMode) { MTLMathModeSafe = 0, MTLMathModeRelaxed = 1, MTLMathModeFast = 2 };
typedef NSUInteger MTLResourceOptions;
static const MTLResourceOptions MTLResourceStorageModeShared = 0;
typedef NS_ENUM(NSUInteger, MTLCommandBufferStatus) { MTLCommandBufferStatusCompleted = 4, MTLCommandBufferStatusError = 5 };
@interface MTLCompileOptions : NSObject
@property BOOL fastMathEnabled __attribute__((availability(macos, introduced = 10.11, deprecated = 15.0)));
@property MTLMathMode mathMode SINCE(15.0);
@property MTLLanguageVersion languageVersion;
@end
@protocol MTLAllocation <NSObject>
@end
@protocol MTLBuffer <MTLAllocation>
- (void *) contents;
@end
@protocol MTLFunction <NSObject>
@end
@protocol MTLLibrary <NSObject>
- (id<MTLFunction>) newFunctionWithName:(NSString *) name;
@end
@protocol MTLComputePipelineState <NSObject>
@property (readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@property (readonly) NSUInteger threadExecutionWidth;
@end
@protocol MTLComputeCommandEncoder <NSObject>
- (void) setComputePipelineState:(id<MTLComputePipelineState>) state;
- (void) setBytes:(const void *) bytes length:(NSUInteger) length atIndex:(NSUInteger) index;
- (void) setBuffer:(id<MTLBuffer>) buffer offset:(NSUInteger) offset atIndex:(NSUInteger) index;
- (void) dispatchThreads:(MTLSize) threads threadsPerThreadgroup:(MTLSize) group;
- (void) endEncoding;
@end
@protocol MTLCommandBuffer <NSObject>
- (id<MTLComputeCommandEncoder>) computeCommandEncoder;
- (void) commit;
- (void) waitUntilCompleted;
@property (readonly) MTLCommandBufferStatus status;
@property (readonly) NSError *error;
@end
SINCE(15.0) @interface MTLResidencySetDescriptor : NSObject
@end
SINCE(15.0) @protocol MTLResidencySet <NSObject>
- (void) addAllocation:(id<MTLAllocation>) a;
- (void) removeAllocation:(id<MTLAllocation>) a;
- (void) commit;
- (void) requestResidency;
- (void) endResidency;
@end
@protocol MTLCommandQueue <NSObject>
- (id<MTLCommandBuffer>) commandBuffer;
- (void) addResidencySet:(id<MTLResidencySet>) set SINCE(15.0);
- (void) removeResidencySet:(id<MTLResidencySet>) set SINCE(15.0);
@end
SINCE(14.0) @interface MTLArchitecture : NSObject
@property (readonly, copy) NSString *name;
@end
@protocol MTLDevice <NSObject>
@property (readonly) NSString *name;
@property (readonly) MTLArchitecture *architecture SINCE(14.0);
@property (readonly) BOOL hasUnifiedMemory;
@property (readonly) uint64_t recommendedMaxWorkingSetSize;
@property (readonly) NSUInteger currentAllocatedSize;
@property (readonly) NSUInteger maxBufferLength;
- (BOOL) supportsFamily:(MTLGPUFamily) family;
- (id<MTLCommandQueue>) newCommandQueue;
- (id<MTLBuffer>) newBufferWithLength:(NSUInteger) length options:(MTLResourceOptions) options;
- (id<MTLLibrary>) newLibraryWithSource:(NSString *) source options:(MTLCompileOptions *) options error:(NSError **) error;
- (id<MTLComputePipelineState>) newComputePipelineStateWithFunction:(id<MTLFunction>) f error:(NSError **) error;
- (id<MTLResidencySet>) newResidencySetWithDescriptor:(MTLResidencySetDescriptor *) d error:(NSError **) error SINCE(15.0);
@end
extern "C" NSArray<id<MTLDevice>> *MTLCopyAllDevices(void) __attribute__((ns_returns_retained));
