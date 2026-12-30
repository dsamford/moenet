// Declarations of the few Foundation parts that engine_metal.mm uses, written from Apple's documentation, so that clang on
// Linux can check the file's syntax and types. Never used on a Mac. SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
typedef unsigned long NSUInteger;
typedef long NSInteger;
typedef signed char BOOL;
#define YES ((BOOL) 1)
#define NO ((BOOL) 0)
#define nil nullptr
#define NS_ENUM(type, name) enum name : type name; enum name : type
@protocol NSObject
@end
__attribute__((objc_root_class)) @interface NSObject <NSObject>
+ (instancetype) alloc;
+ (instancetype) new;
- (instancetype) init;
@end
@protocol NSFastEnumeration
- (NSUInteger) countByEnumeratingWithState:(void *) state objects:(id __unsafe_unretained *) buffer count:(NSUInteger) n;
@end
@interface NSString : NSObject
+ (instancetype) stringWithUTF8String:(const char *) s;
@property (readonly) const char *UTF8String;
@end
@interface NSError : NSObject
@property (readonly, copy) NSString *localizedDescription;
@end
@interface NSException : NSObject
@property (readonly, copy) NSString *reason;
@end
@interface NSArray<T> : NSObject <NSFastEnumeration>
@property (readonly) NSUInteger count;
- (T) objectAtIndex:(NSUInteger) i;
@end
@interface NSMutableArray<T> : NSArray<T>
+ (instancetype) array;
- (void) addObject:(T) object;
@end
typedef struct { NSInteger majorVersion, minorVersion, patchVersion; } NSOperatingSystemVersion;
@interface NSProcessInfo : NSObject
@property (class, readonly, strong) NSProcessInfo *processInfo;
@property (readonly) NSOperatingSystemVersion operatingSystemVersion;
@end
