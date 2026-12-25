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

struct PointCloudUniforms {
    matrix_float4x4 viewProj;
    float pointSize;
    float minOpacity;
    float nearDepth;
    float farDepth;
    uint32_t stride;
    uint32_t totalCount;
    uint32_t colorMode;
    uint32_t pad;
};

static NSString *const kPointCloudShaderSource = @""
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct PointCloudUniforms {\n"
"    float4x4 viewProj;\n"
"    float pointSize;\n"
"    float minOpacity;\n"
"    float nearDepth;\n"
"    float farDepth;\n"
"    uint stride;\n"
"    uint totalCount;\n"
"    uint colorMode;\n"
"    uint pad;\n"
"};\n"
"\n"
"struct VSOut {\n"
"    float4 position [[position]];\n"
"    float3 color;\n"
"    float alpha;\n"
"    float size [[point_size]];\n"
"};\n"
"\n"
"static uint hash32(uint x) {\n"
"    x ^= x >> 16;\n"
"    x *= 0x7feb352du;\n"
"    x ^= x >> 15;\n"
"    x *= 0x846ca68bu;\n"
"    x ^= x >> 16;\n"
"    return x;\n"
"}\n"
"\n"
"static float3 depthPalette(float t) {\n"
"    t = clamp(t, 0.0f, 1.0f);\n"
"    const float3 c0 = float3(0.98f, 0.90f, 0.25f);\n"
"    const float3 c1 = float3(0.95f, 0.36f, 0.20f);\n"
"    const float3 c2 = float3(0.38f, 0.22f, 0.85f);\n"
"    const float3 c3 = float3(0.05f, 0.14f, 0.38f);\n"
"    if (t < 0.33f) return mix(c0, c1, t / 0.33f);\n"
"    if (t < 0.66f) return mix(c1, c2, (t - 0.33f) / 0.33f);\n"
"    return mix(c2, c3, (t - 0.66f) / 0.34f);\n"
"}\n"
"\n"
"vertex VSOut point_vertex(\n"
"    uint vid [[vertex_id]],\n"
"    const device half *positions [[buffer(0)]],\n"
"    const device half *colors [[buffer(1)]],\n"
"    const device half *alphas [[buffer(2)]],\n"
"    constant PointCloudUniforms &u [[buffer(3)]])\n"
"{\n"
"    VSOut out;\n"
"    uint idx = vid * u.stride + (u.stride > 1 ? (hash32(vid) % u.stride) : 0u);\n"
"    if (idx >= u.totalCount) {\n"
"        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);\n"
"        out.color = float3(0.0f);\n"
"        out.alpha = 0.0f;\n"
"        out.size = 0.0f;\n"
"        return out;\n"
"    }\n"
"    float alpha = float(alphas[idx]);\n"
"    float3 p = float3(float(positions[idx * 3 + 0]),\n"
"                      float(positions[idx * 3 + 1]),\n"
"                      float(positions[idx * 3 + 2]));\n"
"    if (alpha < u.minOpacity || p.z <= 0.01f) {\n"
"        out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);\n"
"        out.color = float3(0.0f);\n"
"        out.alpha = 0.0f;\n"
"        out.size = 0.0f;\n"
"        return out;\n"
"    }\n"
"    out.position = u.viewProj * float4(p, 1.0f);\n"
"    if (u.colorMode == 1) {\n"
"        float norm = (p.z - u.nearDepth) / max(u.farDepth - u.nearDepth, 0.02f);\n"
"        out.color = depthPalette(norm);\n"
"    } else {\n"
"        // Decode 3DGS degree-0 Spherical Harmonics (C0 = 1 / (2*sqrt(pi))).\n"
"        const float shC0 = 0.28209479177387814f;\n"
"        float3 sh = float3(float(colors[idx * 3 + 0]),\n"
"                           float(colors[idx * 3 + 1]),\n"
"                           float(colors[idx * 3 + 2]));\n"
"        out.color = clamp(0.5f + shC0 * sh, 0.0f, 1.0f);\n"
"    }\n"
"    out.alpha = clamp(alpha, 0.0f, 1.0f);\n"
"    out.size = max(u.pointSize, 1.0f);\n"
"    return out;\n"
"}\n"
"\n"
"fragment float4 point_fragment(VSOut in [[stage_in]], float2 coord [[point_coord]]) {\n"
"    float2 d = coord - float2(0.5f);\n"
"    if (dot(d, d) > 0.25f) discard_fragment();\n"
"    return float4(in.color, in.alpha);\n"
"}\n";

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
    id<MTLRenderPipelineState> _pointPipeline;
    id<MTLDepthStencilState> _pointDepthState;
    NSArray<id<MTLBuffer>> *_buffers;
    id<MTLCommandQueue> _frameQueue;
    id<MTLTexture> _color[2];
    id<MTLTexture> _depth[2];
    matrix_float4x4 _view[2];
    matrix_float4x4 _projection[2];
    NSUInteger _renderWidth, _renderHeight, _frameIndex;
    NSUInteger _gaussianCount;
    CGSize _sourceSize;
    float _focusDepth, _travelDepth, _nearDepth, _farDepth;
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
        const float fgDepth = *fg;
        auto nearIt = depths.begin() + depths.size() / 20;
        std::nth_element(depths.begin(), nearIt, depths.end());
        const float nearDepth = *nearIt;
        auto farIt = depths.begin() + (depths.size() * 19) / 20;
        std::nth_element(depths.begin(), farIt, depths.end());
        const float farDepth = *farIt;
        _focusDepth = std::min(centerDepth, fgDepth * 1.5f);
        _travelDepth = std::min(_focusDepth, fgDepth);
        _nearDepth = nearDepth;
        _farDepth = std::max(farDepth, _nearDepth + 0.02f);

        if (![self setupPipelinesWithError:&detail]) {
            if (error) *error = detail;
            return nil;
        }
    } @catch (NSException *ex) {
        setErr(error, 10, [NSString stringWithFormat:@"Renderer exception: %@", ex.reason ?: ex.name]);
        return nil;
    }
    return self;
}

- (instancetype)initEmpty {
    return [super init];
}

- (nullable instancetype)cloneWithError:(NSError **)error {
    SpatialGaussianScene *copy = [[SpatialGaussianScene alloc] initEmpty];
    if (!copy) return nil;
    return [self populateClone:copy error:error];
}

- (nullable instancetype)populateClone:(SpatialGaussianScene *)copy error:(NSError **)error {
    @try {
        copy->_device = _device;
        copy->_buffers = _buffers;
        copy->_gaussianCount = _gaussianCount;
        copy->_sourceSize = _sourceSize;
        copy->_focusDepth = _focusDepth;
        copy->_travelDepth = _travelDepth;
        copy->_nearDepth = _nearDepth;
        copy->_farDepth = _farDepth;
        copy->_pointPipeline = _pointPipeline;
        copy->_pointDepthState = _pointDepthState;
        copy->_linear = CGColorSpaceRetain(_linear);
        NSError *detail = nil;
        if (![copy setupGaussianPipelineWithError:&detail]) {
            if (error) *error = detail;
            return nil;
        }
        return copy;
    } @catch (NSException *ex) {
        setErr(error, 10, [NSString stringWithFormat:@"Clone exception: %@", ex.reason ?: ex.name]);
        return nil;
    }
}

- (BOOL)setupGaussianPipelineWithError:(NSError **)error {
    NSError *detail = nil;
    _asset = [NSClassFromString(@"GSAsset") new];
    _asset.numGaussians = (unsigned)_gaussianCount;
    _asset.numFeatures = 3;
    _asset.maxCoeff = 1;
    _asset.activationScale = 0;
    _asset.activationOpacity = 0;
    _asset.maxFrames = 1;
    _asset.modelMatrix = matrix_identity_float4x4;
    _asset.cgColorSpace = _linear;
    [_asset setAlphas:_buffers[0] withFormat:MTLAttributeFormatHalf stride:2 offset:0];
    [_asset setCoords:_buffers[1] withFormat:MTLAttributeFormatHalf3 stride:6 offset:0];
    [_asset setScales:_buffers[2] withFormat:MTLAttributeFormatHalf3 stride:6 offset:0];
    [_asset setRots:_buffers[3] withFormat:MTLAttributeFormatHalf4 stride:8 offset:0];
    [_asset setFeatures:_buffers[4] withFormat:MTLAttributeFormatHalf3 stride:6 offset:0];

    id<MTLCommandQueue> prepQueue = [_device newCommandQueue];
    id<MTLCommandBuffer> prep = [prepQueue commandBuffer];
    if (!prep || ![_asset computeCovariancesWith:prep error:&detail] ||
        ![_asset prepareWithCommandBuffer:prep error:&detail]) {
        return setErr(error, 8, @"Failed to prepare Gaussian asset.", detail);
    }
    [prep commit];
    [prep waitUntilCompleted];
    if (prep.status != MTLCommandBufferStatusCompleted) {
        return setErr(error, 8, @"GPU preparation failed.", prep.error);
    }

    _renderer = [(GSRenderer *)[NSClassFromString(@"GSRenderer") alloc] initWithDevice:_device
                                                                      colorPixelFormat:MTLPixelFormatRGBA16Float
                                                                      depthPixelFormat:MTLPixelFormatDepth32Float
                                                                                 error:&detail];
    _sorter = [(GSSorter *)[NSClassFromString(@"GSSorter") alloc] initWithDevice:_device forAssets:@[_asset] error:&detail];
    _sortDescriptor = [NSClassFromString(@"GSSorterDescriptor") new];
    _renderDescriptor = [(GSRenderDescriptor *)[NSClassFromString(@"GSRenderDescriptor") alloc] initForMaxCameras:1];
    if (!_renderer || !_sorter || !_sortDescriptor || !_renderDescriptor || !_renderDescriptor.viewports) {
        return setErr(error, 9, @"Failed to initialize Gaussian renderer.", detail);
    }
    _sortDescriptor.cullingMode = 0;
    _renderDescriptor.degree = 0;
    return YES;
}

- (BOOL)setupPipelinesWithError:(NSError **)error {
    if (![self setupGaussianPipelineWithError:error]) return NO;
    NSError *detail = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource:kPointCloudShaderSource options:nil error:&detail];
    id<MTLFunction> vfn = [lib newFunctionWithName:@"point_vertex"];
    id<MTLFunction> ffn = [lib newFunctionWithName:@"point_fragment"];
    if (!lib || !vfn || !ffn) {
        return setErr(error, 9, @"Failed to compile point cloud shaders.", detail);
    }
    MTLRenderPipelineDescriptor *pdesc = [MTLRenderPipelineDescriptor new];
    pdesc.vertexFunction = vfn;
    pdesc.fragmentFunction = ffn;
    pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    _pointPipeline = [_device newRenderPipelineStateWithDescriptor:pdesc error:&detail];
    if (!_pointPipeline) {
        return setErr(error, 9, @"Failed to create point cloud pipeline.", detail);
    }
    MTLDepthStencilDescriptor *ddesc = [MTLDepthStencilDescriptor new];
    ddesc.depthCompareFunction = MTLCompareFunctionGreater;
    ddesc.depthWriteEnabled = YES;
    _pointDepthState = [_device newDepthStencilStateWithDescriptor:ddesc];
    return YES;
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
                                              mode:(SpatialRenderMode)mode
                                         pointSize:(float)pointSize
                                      pointDensity:(float)pointDensity
                                   pointMinOpacity:(float)pointMinOpacity
                                    pointColorMode:(SpatialPointColorMode)pointColorMode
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

        if (mode == SpatialRenderModePointCloud) {
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = _color[slot];
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.01, 0.01, 0.015, 1.0);
            pass.depthAttachment.texture = _depth[slot];
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.storeAction = MTLStoreActionDontCare;
            pass.depthAttachment.clearDepth = 0.0;

            id<MTLRenderCommandEncoder> enc = [commandBuffer renderCommandEncoderWithDescriptor:pass];
            if (!enc) {
                setErr(error, 13, @"Failed to create point cloud render encoder.");
                return nil;
            }
            const float density = std::clamp(pointDensity, 0.05f, 1.0f);
            const uint32_t stride = std::max(1u, (uint32_t)std::lround(1.0f / density));
            const NSUInteger drawCount = (_gaussianCount + stride - 1) / stride;
            PointCloudUniforms u;
            u.viewProj = simd_mul(proj, view);
            u.pointSize = std::clamp(pointSize, 1.0f, 10.0f);
            u.minOpacity = std::clamp(pointMinOpacity, 0.0f, 0.95f);
            u.nearDepth = _nearDepth;
            u.farDepth = _farDepth;
            u.stride = stride;
            u.totalCount = (uint32_t)_gaussianCount;
            u.colorMode = (uint32_t)(pointColorMode == SpatialPointColorModeDepth ? 1 : 0);
            u.pad = 0;

            [enc setViewport:(MTLViewport){0, 0, (double)rw, (double)rh, 0, 1}];
            [enc setRenderPipelineState:_pointPipeline];
            [enc setDepthStencilState:_pointDepthState];
            [enc setVertexBuffer:_buffers[1] offset:0 atIndex:0]; // positions
            [enc setVertexBuffer:_buffers[4] offset:0 atIndex:1]; // colors
            [enc setVertexBuffer:_buffers[0] offset:0 atIndex:2]; // alphas
            [enc setVertexBytes:&u length:sizeof(u) atIndex:3];
            [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:drawCount];
            [enc endEncoding];
        } else {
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
        }

        CIImage *image = [CIImage imageWithMTLTexture:_color[slot] options:@{kCIImageColorSpace: (__bridge id)_linear}];
        if (!image) {
            setErr(error, 14, @"Failed to wrap Metal output as CIImage.");
            return nil;
        }
        image = [image imageByApplyingTransform:CGAffineTransformMake(1, 0, 0, -1, 0, (CGFloat)rh)];
        image = [image imageByApplyingTransform:CGAffineTransformMakeTranslation(((CGFloat)width - rw) / 2.0, ((CGFloat)height - rh) / 2.0)];
        CIImage *bg = [[CIImage imageWithColor:[CIColor colorWithRed:0.01 green:0.01 blue:0.015]] imageByCroppingToRect:CGRectMake(0, 0, width, height)];
        [commandBuffer addCompletedHandler:^(__unused id<MTLCommandBuffer> completed) { (void)[self gaussianCount]; }];
        return [[image imageByCompositingOverImage:bg] imageByCroppingToRect:bg.extent];
    } @catch (NSException *ex) {
        setErr(error, 15, [NSString stringWithFormat:@"Render exception: %@", ex.reason ?: ex.name]);
        return nil;
    }
}

@end
