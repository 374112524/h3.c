/*
 * h3_superres.m — optional post-generation HQ 4x super resolution for h3.c.
 *
 * Apple VTFrameProcessor / VTSuperResolutionScalerConfiguration, macOS 26+.
 * The engine stays pure C; this file is the only Objective-C bridge and is
 * linked weakly so a binary built here still launches on older macOS (the
 * --superres option simply reports that it is unavailable there).
 *
 * Pixel contract (validated against outputs/vtsr/vtsr.m, bit-identical):
 *   HQ wants kCVPixelFormatType_64RGBAHalf ('RGhA') with values in [0,1].
 *   The default image backend uses one frame at a time, Random submission and
 *   no retained previous-frame pair. H3_SUPERRES_HQ4_VIDEO=1 opts into the video
 *   backend: it retains one previous source/output pair and submits Sequential
 *   frames, trading one 4x RGBA16F buffer for temporal reprojection.
 *
 * Build: see Makefile (LIB_M, FRAMEWORKS, weak VideoToolbox link).
 */
#import <Foundation/Foundation.h>
#import <VideoToolbox/VTFrameProcessor.h>
#import <VideoToolbox/VTFrameProcessor_SuperResolutionScaler.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>

#include "h3_superres.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H3_SR_FMT kCVPixelFormatType_64RGBAHalf
#define H3_SR_FPS 24                 /* matches H3_FPS in h3.h */
#define H3_SR_MAX_INPUT_SIDE 1920    /* HQ image backend, macOS */

static void h3_sr_set_err(char *err, size_t err_size, const char *msg) {
    if (err && err_size) snprintf(err, err_size, "%s", msg);
}

static const char *h3_sr_error_text(NSError *e, const char *fallback) {
    const char *text = e.description.UTF8String;
    return (text && *text) ? text : fallback;
}

static int h3_sr_runtime_supported(void) {
    if (__builtin_available(macOS 26.0, *)) {
        return [VTSuperResolutionScalerConfiguration isSupported] ? 1 : 0;
    }
    return 0;
}

static CVPixelBufferRef h3_sr_make_pb(size_t w, size_t h) {
    NSDictionary *attrs = @{
        (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef pb = NULL;
    CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, w, h, H3_SR_FMT,
                                     (__bridge CFDictionaryRef)attrs, &pb);
    return (r == kCVReturnSuccess && pb) ? pb : NULL;
}

static int h3_sr_video_mode(void) {
    const char *value = getenv("H3_SUPERRES_HQ4_VIDEO");
    return value && strcmp(value, "0") != 0;
}

static VTSuperResolutionScalerConfigurationInputType h3_sr_input_type(void) {
    return h3_sr_video_mode() ?
        VTSuperResolutionScalerConfigurationInputTypeVideo :
        VTSuperResolutionScalerConfigurationInputTypeImage;
}

/* Packed RGB f32 [0,1] -> RGBA16F [0,1]. */
static int h3_sr_f32_to_rgah(const float *rgb, size_t w, size_t h,
                             CVPixelBufferRef pb) {
    if (CVPixelBufferLockBaseAddress(pb, 0) != kCVReturnSuccess) return 0;
    __fp16 *dst = (__fp16 *)CVPixelBufferGetBaseAddress(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb) / sizeof(__fp16);
    if (!dst) {
        CVPixelBufferUnlockBaseAddress(pb, 0);
        return 0;
    }
    for (size_t y = 0; y < h; y++) {
        const float *s = rgb + y * w * 3;
        __fp16 *d = dst + y * stride;
        for (size_t x = 0; x < w; x++) {
            float r = s[x*3+0], g = s[x*3+1], b = s[x*3+2];
            d[x*4+0] = (__fp16)(r < 0.f ? 0.f : (r > 1.f ? 1.f : r));
            d[x*4+1] = (__fp16)(g < 0.f ? 0.f : (g > 1.f ? 1.f : g));
            d[x*4+2] = (__fp16)(b < 0.f ? 0.f : (b > 1.f ? 1.f : b));
            d[x*4+3] = (__fp16)1.0f;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return 1;
}

/* RGBA16F -> packed RGB f32, unclamped: the encoder's float input keeps the
 * scaler's full range instead of rounding it to 8 bits here. */
static int h3_sr_rgah_to_f32(CVPixelBufferRef pb, float *rgb,
                             size_t w, size_t h) {
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) !=
        kCVReturnSuccess) return 0;
    const __fp16 *src = (const __fp16 *)CVPixelBufferGetBaseAddress(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb) / sizeof(__fp16);
    if (!src) {
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
        return 0;
    }
    for (size_t y = 0; y < h; y++) {
        const __fp16 *s = src + y * stride;
        float *d = rgb + y * w * 3;
        for (size_t x = 0; x < w; x++) {
            d[x*3+0] = (float)s[x*4+0];
            d[x*3+1] = (float)s[x*4+1];
            d[x*3+2] = (float)s[x*4+2];
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    return 1;
}

static inline uint8_t h3_sr_clamp8(float v) {
    if (v < 0.f) return 0;
    if (v > 255.f) return 255;
    return (uint8_t)lroundf(v);
}

int h3_superres_hq4_preflight(int width, int height, char *err,
                              size_t err_size) {
    h3_sr_set_err(err, err_size, "");
    if (!h3_sr_runtime_supported()) {
        h3_sr_set_err(err, err_size,
                      "HQ 4x needs macOS 26+ with VTFrameProcessor "
                      "super-resolution support");
        return 1;
    }
    if (width < 16 || height < 16 ||
        width > H3_SR_MAX_INPUT_SIDE || height > H3_SR_MAX_INPUT_SIDE ||
        (h3_sr_video_mode() && height > 1080)) {
        h3_sr_set_err(err, err_size,
                      h3_sr_video_mode() ?
                          "HQ 4x video input must be within 16..1920 wide "
                          "and 16..1080 high" :
                          "HQ 4x input must be within 16..1920 on each side "
                          "(the 1920 cap applies to the input, not the 4x output)");
        return 2;
    }
    int status = 0;
    @autoreleasepool {
        VTSuperResolutionScalerConfiguration *cfg =
            [[VTSuperResolutionScalerConfiguration alloc]
                initWithFrameWidth:(NSInteger)width
                        frameHeight:(NSInteger)height
                       scaleFactor:H3_SUPERRES_HQ4_SCALE
                         inputType:h3_sr_input_type()
                usePrecomputedFlow:NO
             qualityPrioritization:VTSuperResolutionScalerConfigurationQualityPrioritizationNormal
                          revision:[VTSuperResolutionScalerConfiguration defaultRevision]];
        if (!cfg) {
            h3_sr_set_err(err, err_size,
                          "HQ 4x configuration rejected for this input size");
            status = 3;
        } else if (cfg.configurationModelStatus !=
                   VTSuperResolutionScalerConfigurationModelStatusReady) {
            h3_sr_set_err(err, err_size,
                          "HQ 4x ML model is not downloaded yet; let VideoToolbox "
                          "finish downloading it and retry");
            status = 4;
        }
    }
    return status;
}

int h3_superres_hq4_f32(const float *src, int frames, int width, int height,
                        float **out, char *err, size_t err_size) {
    h3_sr_set_err(err, err_size, "");
    if (out) *out = NULL;
    if (!src || !out || frames < 1) {
        h3_sr_set_err(err, err_size, "invalid super-resolution arguments");
        return 10;
    }
    int preflight = h3_superres_hq4_preflight(width, height, err, err_size);
    if (preflight) return preflight;

    const size_t in_w = (size_t)width, in_h = (size_t)height;
    const size_t out_w = in_w * H3_SUPERRES_HQ4_SCALE;
    const size_t out_h = in_h * H3_SUPERRES_HQ4_SCALE;
    const size_t in_floats = in_w * in_h * 3;
    const size_t out_floats = out_w * out_h * 3;
    if (out_floats == 0 || (size_t)frames > SIZE_MAX / out_floats) {
        h3_sr_set_err(err, err_size, "super-resolution output too large");
        return 11;
    }
    float *pixels = malloc(out_floats * (size_t)frames * sizeof(float));
    if (!pixels) {
        h3_sr_set_err(err, err_size, "out of memory for super-resolution frames");
        return 12;
    }

    int rc = 0;
    @autoreleasepool {
        VTSuperResolutionScalerConfiguration *cfg =
            [[VTSuperResolutionScalerConfiguration alloc]
                initWithFrameWidth:(NSInteger)in_w
                        frameHeight:(NSInteger)in_h
                       scaleFactor:H3_SUPERRES_HQ4_SCALE
                         inputType:h3_sr_input_type()
                usePrecomputedFlow:NO
             qualityPrioritization:VTSuperResolutionScalerConfigurationQualityPrioritizationNormal
                          revision:[VTSuperResolutionScalerConfiguration defaultRevision]];
        VTFrameProcessor *proc = [[VTFrameProcessor alloc] init];
        NSError *session_error = nil;
        if (!cfg || ![proc startSessionWithConfiguration:cfg error:&session_error]) {
            snprintf(err, err_size, "cannot start HQ 4x session: %s",
                     h3_sr_error_text(session_error, "configuration rejected"));
            rc = 13;
        }

        if (!rc) {
            const int video = h3_sr_video_mode();
            VTFrameProcessorFrame *previous_source = nil;
            VTFrameProcessorFrame *previous_output = nil;
            for (int i = 0; i < frames; i++) @autoreleasepool {
                CVPixelBufferRef src_pb = h3_sr_make_pb(in_w, in_h);
                CVPixelBufferRef dst_pb = h3_sr_make_pb(out_w, out_h);
                if (!src_pb || !dst_pb) {
                    h3_sr_set_err(err, err_size,
                                  "cannot allocate HQ 4x pixel buffers");
                    rc = 14;
                } else if (!h3_sr_f32_to_rgah(src + (size_t)i * in_floats,
                                                in_w, in_h, src_pb)) {
                    h3_sr_set_err(err, err_size, "HQ 4x input conversion failed");
                    rc = 15;
                } else {
                    CMTime pts = CMTimeMake(i, H3_SR_FPS);
                    VTFrameProcessorFrame *sf =
                        [[VTFrameProcessorFrame alloc] initWithBuffer:src_pb
                                                  presentationTimeStamp:pts];
                    VTFrameProcessorFrame *df =
                        [[VTFrameProcessorFrame alloc] initWithBuffer:dst_pb
                                                  presentationTimeStamp:pts];
                    VTSuperResolutionScalerParameters *params =
                        [[VTSuperResolutionScalerParameters alloc]
                            initWithSourceFrame:sf
                                  previousFrame:video ? previous_source : nil
                             previousOutputFrame:video ? previous_output : nil
                                    opticalFlow:nil
                                 submissionMode:video ?
                                     VTSuperResolutionScalerParametersSubmissionModeSequential :
                                     VTSuperResolutionScalerParametersSubmissionModeRandom
                               destinationFrame:df];
                    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                    __block NSError *frame_error = nil;
                    [proc processWithParameters:params
                              completionHandler:^(id<VTFrameProcessorParameters> _Nonnull p,
                                                  NSError * _Nullable e) {
                        (void)p;
                        frame_error = e;
                        dispatch_semaphore_signal(sem);
                    }];
                    if (dispatch_semaphore_wait(sem,
                            dispatch_time(DISPATCH_TIME_NOW, 180 * NSEC_PER_SEC)) != 0) {
                        h3_sr_set_err(err, err_size, "HQ 4x frame timed out");
                        rc = 16;
                    } else if (frame_error) {
                        snprintf(err, err_size, "HQ 4x frame %d: %s", i,
                                 h3_sr_error_text(frame_error, "processing failed"));
                        rc = 17;
                    } else if (!h3_sr_rgah_to_f32(dst_pb,
                                   pixels + (size_t)i * out_floats, out_w, out_h)) {
                        h3_sr_set_err(err, err_size,
                                      "HQ 4x output conversion failed");
                        rc = 18;
                    } else if (video) {
                        previous_source = sf;
                        previous_output = df;
                    }
                }
                if (src_pb) CVPixelBufferRelease(src_pb);
                if (dst_pb) CVPixelBufferRelease(dst_pb);
                if (rc) break;
            }
        }
        if (cfg) [proc endSession];
    }

    if (rc) {
        free(pixels);
        return rc;
    }
    *out = pixels;
    return 0;
}

/* RGB24 route: exact u8/255 values through the float core, rounded back the
 * same way as before, so the pixel output stays bit-identical. */
int h3_superres_hq4_rgb24(const uint8_t *src, int frames, int width,
                          int height, uint8_t **out, char *err,
                          size_t err_size) {
    h3_sr_set_err(err, err_size, "");
    if (out) *out = NULL;
    if (!src || frames < 1 || width < 1 || height < 1) {
        h3_sr_set_err(err, err_size, "invalid super-resolution arguments");
        return 10;
    }
    const size_t in_count = (size_t)frames * (size_t)width * (size_t)height * 3;
    const size_t out_w = (size_t)width * H3_SUPERRES_HQ4_SCALE;
    const size_t out_h = (size_t)height * H3_SUPERRES_HQ4_SCALE;
    const size_t out_count = (size_t)frames * out_w * out_h * 3;
    float *in = malloc(in_count * sizeof(float));
    float *extended = NULL;
    uint8_t *pixels = NULL;
    int rc = 12;
    if (!in) goto done;
    for (size_t i = 0; i < in_count; i++) in[i] = src[i] / 255.f;
    rc = h3_superres_hq4_f32(in, frames, width, height, &extended,
                             err, err_size);
    if (rc) goto done;
    pixels = malloc(out_count);
    if (!pixels) {
        rc = 12;
        goto done;
    }
    for (size_t i = 0; i < out_count; i++)
        pixels[i] = h3_sr_clamp8(extended[i] * 255.f);
    *out = pixels;
    pixels = NULL;
done:
    free(in);
    free(extended);
    free(pixels);
    return rc;
}
