#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreImage/CoreImage.h>
#import <CoreVideo/CoreVideo.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, SpatialRenderMode) {
    SpatialRenderModeSplats = 0,
    SpatialRenderModePointCloud = 1,
};

typedef NS_ENUM(NSInteger, SpatialPointColorMode) {
    SpatialPointColorModeTrueColor = 0,
    SpatialPointColorModeDepth = 1,
};

/// Minimal read-only adapter over Apple's private CoreRE3DGSFoundation renderer,
/// plus a native Metal point-cloud mode sharing the same GPU buffers in memory.
@interface SpatialGaussianScene : NSObject

+ (BOOL)isAvailable;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             sourceSize:(CGSize)sourceSize
                              positions:(CVPixelBufferRef)positions
                              rotations:(CVPixelBufferRef)rotations
                                 scales:(CVPixelBufferRef)scales
                                 colors:(CVPixelBufferRef)colors
                                 alphas:(CVPixelBufferRef)alphas
                                  error:(NSError * _Nullable * _Nullable)error NS_DESIGNATED_INITIALIZER;

@property(nonatomic, readonly) NSUInteger gaussianCount;
@property(nonatomic, readonly) CGSize sourceSize;
@property(nonatomic, readonly) float travelDepth;
@property(nonatomic, readonly) float focusDepth;

/// Creates an independent renderer instance sharing the same immutable GPU buffers
/// (zero extra model inference or buffer copies), safe to use on a second command queue.
- (nullable instancetype)cloneWithError:(NSError * _Nullable * _Nullable)error;

/// Encodes sorting/splatting or point-cloud rendering into commandBuffer (does not commit).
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
                                             error:(NSError * _Nullable * _Nullable)error;

@end

NS_ASSUME_NONNULL_END
