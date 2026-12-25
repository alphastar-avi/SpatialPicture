#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreImage/CoreImage.h>
#import <CoreVideo/CoreVideo.h>

NS_ASSUME_NONNULL_BEGIN

/// Minimal read-only adapter over Apple's private CoreRE3DGSFoundation renderer.
/// Accepts CVPixelBuffers directly from AlchemistBase in memory (no disk cache).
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

/// Encodes sorting and splatting into commandBuffer (does not commit).
/// offsetX/offsetY/offsetZ are normalized camera offsets in roughly -1...1.
- (nullable CIImage *)encodeFrameWithCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
                                             width:(NSUInteger)width
                                            height:(NSUInteger)height
                                               fit:(BOOL)fit
                                           offsetX:(float)offsetX
                                           offsetY:(float)offsetY
                                           offsetZ:(float)offsetZ
                                              zoom:(float)zoom
                                             error:(NSError * _Nullable * _Nullable)error;

@end

NS_ASSUME_NONNULL_END
