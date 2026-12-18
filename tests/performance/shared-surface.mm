// Build on macOS with clang++ -std=c++17 -O2 -fobjc-arc -framework Foundation
// -framework Metal -framework IOSurface shared-surface.mm -o shared-surface.
// Each sample waits for completion. Pixel checks and CPU edits run outside timing.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr NSUInteger width = 2048, height = 1280;
constexpr MTLPixelFormat format = MTLPixelFormatBGRA8Unorm;

// The fragment stage reads a private red image and supplies green. On a BGRA8
// target the result is yellow, distinct from the pass clear and the blit source.
static const char *shader = R"metal(
#include <metal_stdlib>
using namespace metal;
vertex float4 full(uint i [[vertex_id]]) {
    float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };
    return float4(p[i], 0, 1);
}
fragment float4 composite(float4 p [[position]], texture2d<float, access::read> image [[texture(0)]]) {
    float4 value = image.read(uint2(p.xy));
    return float4(value.r, 1.0, value.b, 1.0);
}
)metal";

enum Op { Clear, Upload, Blit, Composite, Load, PartialClear, PartialUpload, PartialBlit };
static const char *names[] = {"Clear","Upload","Blit","Composite","Load","PartialClear","PartialUpload","PartialBlit"};

static bool finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return true;
    fprintf(stderr,"command error %s\n", cb.error.localizedDescription.UTF8String ?: "unknown");
    return false;
}

// Both common forms of a CPU-visible render target have row padding. The CPU
// only accesses the IOSurface between lock and unlock and after GPU completion.
static int measure(id<MTLDevice> device, id<MTLCommandQueue> queue,
                   id<MTLRenderPipelineState> pipeline, bool surface, int groups) {
    NSUInteger step = std::max<NSUInteger>(256,[device minimumLinearTextureAlignmentForPixelFormat:format]);
    NSUInteger pitch = ((width*4 + step)/step)*step, len = pitch*height;
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    auto image = [device newTextureWithDescriptor:desc];
    auto bytes = [device newBufferWithLength:width*4*height options:MTLResourceStorageModePrivate];
    desc.storageMode = MTLStorageModeShared;
    id<MTLBuffer> backing = nil;
    id<MTLTexture> target = nil;
    IOSurfaceRef io = nullptr;
    // ARC retains both the native object and any Metal resource for the run.
    __attribute__((objc_precise_lifetime)) id holder = nil;
    if (surface) {
        NSDictionary *info = @{(__bridge id)kIOSurfaceWidth:@(width), (__bridge id)kIOSurfaceHeight:@(height),
            (__bridge id)kIOSurfaceBytesPerElement:@4, (__bridge id)kIOSurfaceBytesPerRow:@(pitch),
            (__bridge id)kIOSurfaceAllocSize:@(len), (__bridge id)kIOSurfacePixelFormat:@(0x42475241)};
        holder = CFBridgingRelease(IOSurfaceCreate((__bridge CFDictionaryRef)info));
        io = (__bridge IOSurfaceRef)holder;
        if (!io || IOSurfaceGetBytesPerRow(io)!=pitch) return 3;
        target = [device newTextureWithDescriptor:desc iosurface:io plane:0];
    } else {
        backing = [device newBufferWithLength:len options:MTLResourceStorageModeShared];
        target = [backing newTextureWithDescriptor:desc offset:0 bytesPerRow:pitch];
    }
    if (!image || !bytes || !target) return 4;
    auto init=[queue commandBuffer];
    auto fill=[init blitCommandEncoder];
    [fill fillBuffer:bytes range:NSMakeRange(0,width*4*height) value:0x59];
    [fill endEncoding];
    auto start=[MTLRenderPassDescriptor renderPassDescriptor];
    start.colorAttachments[0].texture=image;
    start.colorAttachments[0].loadAction=MTLLoadActionClear;
    start.colorAttachments[0].storeAction=MTLStoreActionStore;
    start.colorAttachments[0].clearColor=MTLClearColorMake(1,0,0,1);
    [[init renderCommandEncoderWithDescriptor:start] endEncoding];
    if (!finish(init)) return 5;

    // A partial update must preserve the right half. Even a full update must
    // preserve pitch padding. Poison every row again before each operation.
    auto check = [&](bool poison, NSUInteger wide, uint32_t expected) {
        if (io && IOSurfaceLock(io,0,nullptr)!=0) return false;
        auto *p = static_cast<uint32_t*>(io ? IOSurfaceGetBaseAddress(io) : backing.contents);
        bool ok = p!=nullptr;
        if (ok && poison) memset(p,0x37,len);
        if (ok && !poison) {
            for (NSUInteger y=0;y<height && ok;++y)
                for (NSUInteger x=0;x<pitch/4;++x) {
                    uint32_t want = x<wide ? expected : 0x37373737;
                    if (p[y*pitch/4+x]!=want) {
                        fprintf(stderr,"pixel (%lu,%lu) got %08x expected %08x\n",
                                x,y,p[y*pitch/4+x],want);
                        ok=false;
                        break;
                    }
                }
        }
        if (io && IOSurfaceUnlock(io,0,nullptr)!=0) return false;
        return ok;
    };
    for(int group=1;group<=groups;++group) {
        for(Op op : {Clear,Upload,Blit,Composite,Load,PartialClear,PartialUpload,PartialBlit}) {
            NSUInteger wide = op>=PartialClear ? width/2 : width;
            uint32_t want = op==Upload || op==PartialUpload ? 0x59595959 :
                op==Blit || op==PartialBlit ? 0xffff0000 :
                op==Composite ? 0xffffff00 : op==Load ? 0x37373737 : 0xffffffff;
            if (!check(true,wide,want)) return 6;
            std::vector<double> times;
            for(int i=-4;i<36;++i) { @autoreleasepool {
                auto begin=Clock::now();
                auto cb=[queue commandBuffer];
                if (op==Upload || op==PartialUpload || op==Blit || op==PartialBlit) {
                    auto enc=[cb blitCommandEncoder];
                    MTLSize size=MTLSizeMake(wide,height,1);
                    MTLOrigin zero=MTLOriginMake(0,0,0);
                    if (op==Upload || op==PartialUpload) {
                        [enc copyFromBuffer:bytes sourceOffset:0 sourceBytesPerRow:width*4
                            sourceBytesPerImage:width*4*height sourceSize:size toTexture:target
                            destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
                    } else {
                        [enc copyFromTexture:image sourceSlice:0 sourceLevel:0 sourceOrigin:zero
                            sourceSize:size toTexture:target destinationSlice:0 destinationLevel:0 destinationOrigin:zero];
                    }
                    [enc endEncoding];
                } else {
                    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
                    pass.renderTargetWidth=wide;
                    pass.renderTargetHeight=height;
                    pass.colorAttachments[0].texture=target;
                    pass.colorAttachments[0].loadAction=op==Load ? MTLLoadActionLoad : MTLLoadActionClear;
                    pass.colorAttachments[0].storeAction=MTLStoreActionStore;
                    pass.colorAttachments[0].clearColor=MTLClearColorMake(1,1,1,1);
                    auto enc=[cb renderCommandEncoderWithDescriptor:pass];
                    if (op==Composite) {
                        [enc setRenderPipelineState:pipeline];
                        [enc setFragmentTexture:image atIndex:0];
                        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    }
                    [enc endEncoding];
                }
                if(!finish(cb)) return 7;
                if(i>=0) times.push_back(1000*std::chrono::duration<double>(Clock::now()-begin).count());
            }}
            if(!check(false,wide,want)) {
                fprintf(stderr,"failed %s\n",names[op]);
                return 8;
            }
            std::sort(times.begin(),times.end());
            printf("SURFACE type=%s group=%d op=%s median_ms=%.6f p95_ms=%.6f verified=1\n",
                   surface?"IOSurface":"Buffer",group,names[op],times[18],times[34]);
            fflush(stdout);
        }
    }
    return 0;
}

int main(int argc,char **argv) { @autoreleasepool {
    auto dev=MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError *error=nil;
    auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:shader] options:nil error:&error];
    auto spec=[MTLRenderPipelineDescriptor new];
    spec.vertexFunction=[lib newFunctionWithName:@"full"];
    spec.fragmentFunction=[lib newFunctionWithName:@"composite"];
    spec.colorAttachments[0].pixelFormat=format;
    auto pipeline=lib?[dev newRenderPipelineStateWithDescriptor:spec error:&error]:nil;
    if(!pipeline) {
        fprintf(stderr,"pipeline %s\n",error.localizedDescription.UTF8String ?: "unknown");
        return 2;
    }
    auto queue=[dev newCommandQueue];
    return measure(dev,queue,pipeline,argc<2 || strcmp(argv[1],"buffer")!=0,
                   argc==3 ? std::clamp(atoi(argv[2]),1,10) : 1);
}}
