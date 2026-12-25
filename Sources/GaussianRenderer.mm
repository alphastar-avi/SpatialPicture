#import "GaussianRenderer.h"
#import <simd/simd.h>
#import <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

@interface GSAsset : NSObject
@property unsigned numGaussians, numFeatures, maxCoeff, activationScale, activationOpacity;
@property BOOL rawDiffuseColor;
@property unsigned defaultPrepareOptions, maxFrames;
@property matrix_float4x4 modelMatrix, defaultViewMatrix;
@property matrix_float3x3 defaultIntrinsics;
@property vector_uint2 defaultImageSize;
@property CGColorSpaceRef cgColorSpace;
@property(readonly) NSString *descriptionJSON;
- (BOOL)computeCentroids;
- (void)setCoords:(id)b withFormat:(NSUInteger)f stride:(NSUInteger)s offset:(NSUInteger)o;
- (void)setScales:(id)b withFormat:(NSUInteger)f stride:(NSUInteger)s offset:(NSUInteger)o;
- (void)setRots:(id)b withFormat:(NSUInteger)f stride:(NSUInteger)s offset:(NSUInteger)o;
- (void)setFeatures:(id)b withFormat:(NSUInteger)f stride:(NSUInteger)s offset:(NSUInteger)o;
- (void)setAlphas:(id)b withFormat:(NSUInteger)f stride:(NSUInteger)s offset:(NSUInteger)o;
- (BOOL)prepareWithCommandBuffer:(id)b error:(NSError **)e;
- (BOOL)computeCovariancesWith:(id)b error:(NSError **)e;
@end

@interface GSRenderDescriptor : NSObject
- (instancetype)initForMaxCameras:(unsigned)c;
@property matrix_float4x4 *viewMatrices, *projectionMatrices;
@property MTLViewport *viewports;
@property unsigned degree, primitiveType, blendingOrder, blendingPipeline, depthMode, alphaMode, maskType;
@property float alphaConstant, powerThreshold, saturationThreshold, sigmaFloor;
@end

@interface GSSorterDescriptor : NSObject
@property unsigned sortingMode, sortingHardware, sortingAlgorithm, cullingMode;
@end

@interface GSSorter : NSObject
- (instancetype)initWithDevice:(id)d forAssets:(NSArray *)a error:(NSError **)e;
- (BOOL)encodeSorting:(id)b forAssets:(NSArray *)a sorterDescriptor:(id)s renderDescriptor:(id)r error:(NSError **)e;
@end

@interface GSRenderer : NSObject
- (void)updateViewMatrices:(const matrix_float4x4 *)m;
- (instancetype)initWithDevice:(id)d colorPixelFormat:(NSUInteger)c depthPixelFormat:(NSUInteger)p error:(NSError **)e;
- (id)createRenderPassDescriptorForColorTarget:(id)c depthTarget:(id)d rasterizationRateMap:(id)m error:(NSError **)e;
- (BOOL)encodeSplatting:(id)b withSorter:(id)s renderPassDescriptor:(id)p renderDescriptor:(id)r error:(NSError **)e;
@end

static NSString *const kErrorDomain = @"SpatialPicture.Renderer";

static BOOL setErr(NSError **error, NSInteger code, NSString *msg, NSError *underlying = nil) {
    if (error) {
        NSMutableDictionary *info = [@{NSLocalizedDescriptionKey: msg} mutableCopy];
        if (underlying) info[NSUnderlyingErrorKey] = underlying;
        *error = [NSError errorWithDomain:kErrorDomain code:code userInfo:info];
    }
    return NO;
}

static matrix_float4x4 lookAt(vector_float3 eye, vector_float3 target) {
    const vector_float3 back = simd_normalize(eye - target);
    const vector_float3 right = simd_normalize(simd_cross((vector_float3){0, -1, 0}, back));
    const vector_float3 up = simd_cross(back, right);
    return (matrix_float4x4){
        (vector_float4){right.x, up.x, back.x, 0},
        (vector_float4){right.y, up.y, back.y, 0},
        (vector_float4){right.z, up.z, back.z, 0},
        (vector_float4){-simd_dot(right, eye), -simd_dot(up, eye), -simd_dot(back, eye), 1}
    };
}

static id<MTLBuffer> packBuffer(id<MTLDevice> device,
                                CVPixelBufferRef pixelBuffer,
                                NSUInteger expectedBytes,
                                NSString *label,
                                NSError **error) {
    if (!pixelBuffer) {
        setErr(error, 2, [NSString stringWithFormat:@"Missing %@ buffer.", label]);
        return nil;
    }
    CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    const NSUInteger width = CVPixelBufferGetWidth(pixelBuffer);
    const NSUInteger height = CVPixelBufferGetHeight(pixelBuffer);
    const NSUInteger srcStride = CVPixelBufferGetBytesPerRow(pixelBuffer);
    const uint8_t *base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(pixelBuffer));
    const NSUInteger rowBytes = width * sizeof(__fp16);
    const NSUInteger totalBytes = height * rowBytes;

    if (!base || totalBytes != expectedBytes || srcStride < rowBytes || totalBytes > device.maxBufferLength) {
        CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
        setErr(error, 3, [NSString stringWithFormat:@"Unexpected %@ size (%lu bytes, expected %lu; %lux%lu, stride %lu).",
                          label, (unsigned long)totalBytes, (unsigned long)expectedBytes,
                          (unsigned long)width, (unsigned long)height, (unsigned long)srcStride]);
        return nil;
    }

    id<MTLBuffer> buffer = [device newBufferWithLength:totalBytes options:MTLResourceStorageModeShared];
    if (!buffer) {
        CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
        setErr(error, 4, @"Insufficient GPU memory for Gaussian buffers.");
        return nil;
    }

    uint8_t *dst = static_cast<uint8_t *>(buffer.contents);
    if (srcStride == rowBytes) {
        std::memcpy(dst, base, totalBytes);
    } else {
        for (NSUInteger row = 0; row < height; ++row) {
            std::memcpy(dst + row * rowBytes, base + row * srcStride, rowBytes);
        }
    }
    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);

    // Reject non-finite half values before feeding covariance/sorting kernels.
    const __fp16 *halfs = reinterpret_cast<const __fp16 *>(dst);
    const NSUInteger halfCount = totalBytes / sizeof(__fp16);
    for (NSUInteger i = 0; i < halfCount; ++i) {
        if (!std::isfinite(static_cast<float>(halfs[i]))) {
            setErr(error, 5, [NSString stringWithFormat:@"Non-finite value in %@ buffer.", label]);
            return nil;
        }
    }
    buffer.label = [@"SpatialPicture " stringByAppendingString:label];
    return buffer;
}

@implementation SpatialGaussianScene {
    id<MTLDevice> _device;
    GSAsset *_asset;
    GSRenderer *_renderer;
    GSSorter *_sorter;
    GSRenderDescriptor *_renderDescriptor;
    GSSorterDescriptor *_sortDescriptor;
    NSArray<id<MTLBuffer>> *_buffers;
    id<MTLCommandQueue> _frameQueue;
    id<MTLTexture> _color[2];
    id<MTLTexture> _depth[2];
    matrix_float4x4 _view[2];
    matrix_float4x4 _projection[2];
    NSUInteger _renderWidth, _renderHeight, _frameIndex;
    NSUInteger _gaussianCount;
    CGSize _sourceSize;
    float _focusDepth, _travelDepth;
    CGColorSpaceRef _linear;
}

+ (BOOL)isAvailable {
    static BOOL available = NO;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        void *lib = dlopen("/System/Library/PrivateFrameworks/CoreRE3DGSFoundation.framework/CoreRE3DGSFoundation", RTLD_NOW | RTLD_LOCAL);
        available = lib && NSClassFromString(@"GSAsset") && NSClassFromString(@"GSRenderer") &&
                    NSClassFromString(@"GSSorter") && NSClassFromString(@"GSRenderDescriptor") &&
                    NSClassFromString(@"GSSorterDescriptor");
    });
    return available;
}

- (NSUInteger)gaussianCount { return _gaussianCount; }
- (CGSize)sourceSize { return _sourceSize; }
- (float)travelDepth { return _travelDepth; }
- (float)focusDepth { return _focusDepth; }

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             sourceSize:(CGSize)sourceSize
                              positions:(CVPixelBufferRef)positions
                              rotations:(CVPixelBufferRef)rotations
                                 scales:(CVPixelBufferRef)scales
                                 colors:(CVPixelBufferRef)colors
                                 alphas:(CVPixelBufferRef)alphas
                                  error:(NSError **)error {
    if (!(self = [super init])) return nil;
    @try {
        if (!device || ![SpatialGaussianScene isAvailable] || sourceSize.width < 1 || sourceSize.height < 1) {
            setErr(error, 1, @"Apple's Gaussian renderer or Metal device is unavailable.");
            return nil;
        }
        _device = device;
        _sourceSize = sourceSize;

        const NSUInteger count = CVPixelBufferGetWidth(alphas) * CVPixelBufferGetHeight(alphas);
        if (count == 0 || count > std::numeric_limits<unsigned>::max() || count > device.maxBufferLength / 8) {
            setErr(error, 2, @"Invalid Gaussian splat count.");
            return nil;
        }
        _gaussianCount = count;

        NSError *detail = nil;
        id<MTLBuffer> alphaBuf = packBuffer(device, alphas, count * 2, @"alphas", &detail);
        id<MTLBuffer> posBuf = packBuffer(device, positions, count * 6, @"positions", &detail);
        id<MTLBuffer> scaleBuf = packBuffer(device, scales, count * 6, @"scales", &detail);
        id<MTLBuffer> rotBuf = packBuffer(device, rotations, count * 8, @"rotations", &detail);
        id<MTLBuffer> colorBuf = packBuffer(device, colors, count * 6, @"colors", &detail);
        if (!alphaBuf || !posBuf || !scaleBuf || !rotBuf || !colorBuf) {
            if (error) *error = detail;
            return nil;
        }
        _buffers = @[alphaBuf, posBuf, scaleBuf, rotBuf, colorBuf];

        _linear = CGColorSpaceCreateWithName(kCGColorSpaceLinearSRGB);
        if (!_linear) {
            setErr(error, 6, @"Failed to create linear sRGB color space.");
            return nil;
        }

        _asset = [NSClassFromString(@"GSAsset") new];
        _asset.numGaussians = (unsigned)count;
        _asset.numFeatures = 3;
        _asset.maxCoeff = 1;
        _asset.activationScale = 0;
        _asset.activationOpacity = 0;
        _asset.maxFrames = 1;
        _asset.modelMatrix = matrix_identity_float4x4;
        _asset.cgColorSpace = _linear;
        [_asset setAlphas:alphaBuf withFormat:MTLAttributeFormatHalf stride:2 offset:0];
        [_asset setCoords:posBuf withFormat:MTLAttributeFormatHalf3 stride:6 offset:0];
        [_asset setScales:scaleBuf withFormat:MTLAttributeFormatHalf3 stride:6 offset:0];
        [_asset setRots:rotBuf withFormat:MTLAttributeFormatHalf4 stride:8 offset:0];
        [_asset setFeatures:colorBuf withFormat:MTLAttributeFormatHalf3 stride:6 offset:0];

        // Estimate robust foreground focus depth so distant sky doesn't inflate parallax.
        const __fp16 *pos = static_cast<const __fp16 *>(posBuf.contents);
        const NSUInteger grid = static_cast<NSUInteger>(std::sqrt(count / 2));
        if (grid < 8) {
            setErr(error, 7, @"Gaussian scene has too few points.");
            return nil;
        }
        std::vector<float> depths;
        for (NSUInteger y = grid * 3 / 8; y < grid * 5 / 8; y += 4)
            for (NSUInteger x = grid * 3 / 8; x < grid * 5 / 8; x += 4) {
                float z = pos[(y * grid + x) * 3 + 2];
                if (z > 0.01f) depths.push_back(z);
            }
        if (depths.empty()) {
            setErr(error, 7, @"No valid center depth found.");
            return nil;
        }
        auto mid = depths.begin() + depths.size() / 2;
        std::nth_element(depths.begin(), mid, depths.end());
        const float centerDepth = *mid;

        depths.clear();
        for (NSUInteger y = grid / 10; y < grid * 9 / 10; y += 4)
            for (NSUInteger x = grid / 10; x < grid * 9 / 10; x += 4) {
                float z = pos[(y * grid + x) * 3 + 2];
                if (z > 0.01f) depths.push_back(z);
            }
        if (depths.empty()) {
            setErr(error, 7, @"No valid foreground depth found.");
            return nil;
        }
        auto fg = depths.begin() + depths.size() / 5;
        std::nth_element(depths.begin(), fg, depths.end());
        _focusDepth = std::min(centerDepth, *fg * 1.5f);
        _travelDepth = std::min(_focusDepth, *fg);

        id<MTLCommandQueue> prepQueue = [device newCommandQueue];
        id<MTLCommandBuffer> prep = [prepQueue commandBuffer];
        if (!prep || ![_asset computeCovariancesWith:prep error:&detail] ||
            ![_asset prepareWithCommandBuffer:prep error:&detail]) {
            setErr(error, 8, @"Failed to prepare Gaussian asset.", detail);
            return nil;
        }
        [prep commit];
        [prep waitUntilCompleted];
        if (prep.status != MTLCommandBufferStatusCompleted) {
            setErr(error, 8, @"GPU preparation failed.", prep.error);
            return nil;
        }

        _renderer = [(GSRenderer *)[NSClassFromString(@"GSRenderer") alloc] initWithDevice:device
                                                                          colorPixelFormat:MTLPixelFormatRGBA16Float
                                                                          depthPixelFormat:MTLPixelFormatDepth32Float
                                                                                     error:&detail];
        _sorter = [(GSSorter *)[NSClassFromString(@"GSSorter") alloc] initWithDevice:device forAssets:@[_asset] error:&detail];
        _sortDescriptor = [NSClassFromString(@"GSSorterDescriptor") new];
        _renderDescriptor = [(GSRenderDescriptor *)[NSClassFromString(@"GSRenderDescriptor") alloc] initForMaxCameras:1];
        if (!_renderer || !_sorter || !_sortDescriptor || !_renderDescriptor || !_renderDescriptor.viewports) {
            setErr(error, 9, @"Failed to initialize Gaussian renderer.", detail);
            return nil;
        }
        _sortDescriptor.cullingMode = 0;
        _renderDescriptor.degree = 0;
    } @catch (NSException *ex) {
        setErr(error, 10, [NSString stringWithFormat:@"Renderer exception: %@", ex.reason ?: ex.name]);
        return nil;
    }
    return self;
}

- (void)dealloc {
    if (_linear) CGColorSpaceRelease(_linear);
}

- (nullable CIImage *)encodeFrameWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
                                             width:(NSUInteger)width
                                            height:(NSUInteger)height
                                               fit:(BOOL)fit
                                           offsetX:(float)offsetX
                                           offsetY:(float)offsetY
                                           offsetZ:(float)offsetZ
                                              zoom:(float)zoom
                                             error:(NSError **)error {
    @try {
        if (!commandBuffer || width == 0 || height == 0 || width > 8192 || height > 8192) {
            setErr(error, 11, @"Invalid frame dimensions or command buffer.");
            return nil;
        }
        if (_frameQueue && _frameQueue != commandBuffer.commandQueue) {
            setErr(error, 11, @"Scene must render on a single Metal command queue.");
            return nil;
        }
        _frameQueue = commandBuffer.commandQueue;

        const double scale = std::min((double)width / _sourceSize.width, (double)height / _sourceSize.height);
        NSUInteger rw = fit ? std::max((NSUInteger)1, (NSUInteger)std::llround(_sourceSize.width * scale)) : width;
        NSUInteger rh = fit ? std::max((NSUInteger)1, (NSUInteger)std::llround(_sourceSize.height * scale)) : height;
        if (_renderWidth != rw || _renderHeight != rh) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                           width:rw
                                                                          height:rh
                                                                       mipmapped:NO];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> c0 = [_device newTextureWithDescriptor:desc];
            id<MTLTexture> c1 = [_device newTextureWithDescriptor:desc];
            desc.pixelFormat = MTLPixelFormatDepth32Float;
            id<MTLTexture> d0 = [_device newTextureWithDescriptor:desc];
            id<MTLTexture> d1 = [_device newTextureWithDescriptor:desc];
            if (!c0 || !c1 || !d0 || !d1) {
                setErr(error, 12, @"Failed to allocate render targets.");
                return nil;
            }
            _color[0] = c0; _color[1] = c1;
            _depth[0] = d0; _depth[1] = d1;
            _renderWidth = rw;
            _renderHeight = rh;
        }

        const float aspect = (float)(_sourceSize.width / _sourceSize.height);
        const float outAspect = (float)rw / (float)rh;
        const vector_float2 projScale = {std::max(1.f, aspect / outAspect), std::max(1.f, outAspect / aspect)};

        const vector_float3 eye = {
            std::clamp(offsetX, -1.5f, 1.5f) * 0.14f * _travelDepth,
            std::clamp(offsetY, -1.5f, 1.5f) * 0.14f * _travelDepth,
            std::clamp(offsetZ, -1.5f, 1.5f) * 0.14f * _travelDepth
        };

        const NSUInteger slot = _frameIndex++ % 2;
        matrix_float4x4 &view = _view[slot];
        matrix_float4x4 &proj = _projection[slot];
        view = lookAt(eye, (vector_float3){0, 0, _focusDepth});
        proj = {};
        const float clampedZoom = std::clamp(zoom, 0.5f, 4.0f);
        proj.columns[0].x = clampedZoom * projScale.x;
        proj.columns[1].y = clampedZoom * projScale.y;
        constexpr float nearPlane = 0.01f, farPlane = 10000.f;
        proj.columns[2].z = nearPlane / (farPlane - nearPlane);
        proj.columns[2].w = -1.f;
        proj.columns[3].z = nearPlane * farPlane / (farPlane - nearPlane);

        _renderDescriptor.viewports[0] = (MTLViewport){0, 0, (double)rw, (double)rh, 0, 1};
        _renderDescriptor.viewMatrices = &view;
        _renderDescriptor.projectionMatrices = &proj;
        [_renderer updateViewMatrices:&view];

        NSError *detail = nil;
        if (![_sorter encodeSorting:commandBuffer forAssets:@[_asset] sorterDescriptor:_sortDescriptor renderDescriptor:_renderDescriptor error:&detail]) {
            setErr(error, 13, @"Sorting failed.", detail);
            return nil;
        }
        MTLRenderPassDescriptor *pass = [_renderer createRenderPassDescriptorForColorTarget:_color[slot]
                                                                                depthTarget:_depth[slot]
                                                                       rasterizationRateMap:nil
                                                                                      error:&detail];
        if (!pass || ![_renderer encodeSplatting:commandBuffer withSorter:_sorter renderPassDescriptor:pass renderDescriptor:_renderDescriptor error:&detail]) {
            setErr(error, 13, @"Splat rendering failed.", detail);
            return nil;
        }

        CIImage *image = [CIImage imageWithMTLTexture:_color[slot] options:@{kCIImageColorSpace: (__bridge id)_linear}];
        if (!image) {
            setErr(error, 14, @"Failed to wrap Metal output as CIImage.");
            return nil;
        }
        image = [image imageByApplyingTransform:CGAffineTransformMake(1, 0, 0, -1, 0, (CGFloat)rh)];
        image = [image imageByApplyingTransform:CGAffineTransformMakeTranslation(((CGFloat)width - rw) / 2.0, ((CGFloat)height - rh) / 2.0)];
        CIImage *bg = [[CIImage imageWithColor:[CIColor colorWithRed:0.03 green:0.03 blue:0.04]] imageByCroppingToRect:CGRectMake(0, 0, width, height)];
        [commandBuffer addCompletedHandler:^(__unused id<MTLCommandBuffer> completed) { (void)[self gaussianCount]; }];
        return [[image imageByCompositingOverImage:bg] imageByCroppingToRect:bg.extent];
    } @catch (NSException *ex) {
        setErr(error, 15, [NSString stringWithFormat:@"Render exception: %@", ex.reason ?: ex.name]);
        return nil;
    }
}

@end
