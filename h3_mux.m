/* Native MP4 writing without ffmpeg: AVAssetWriter takes the RGB24 frames
 * through a pixel-buffer adaptor (H.264 at the given fps) and the interleaved
 * f32 PCM through an AAC input, then finishes both inputs and the file. Any
 * failure is reported by string and the caller falls back to the ffmpeg
 * writer, so the native path can lag the ffmpeg one without holding a run
 * hostage.
 *
 * Feeding uses requestMediaDataWhenReadyOnQueue, the pattern the framework
 * expects from callers without a run loop: each input gets a serial queue and
 * a block that appends while the input signals readiness, and the calling
 * thread only waits on semaphores. Spin-waiting on isReadyForMoreMediaData
 * from the caller thread deadlocks finishWriting once two tracks interleave
 * (the audio encoder dequeues on its own queue behind the video one). */
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>

#include "h3_mux.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static void mux_fail(char *error, size_t error_size, const char *format, ...)
    __attribute__((format(printf, 3, 4)));

static void mux_fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

/* Records the first failure only; both feed blocks can hit errors and the
 * caller reads the string after both semaphores fire. */
@interface MuxFailure : NSObject
@property(nonatomic) NSString *message;
- (void)record:(NSString *)message;
@end
@implementation MuxFailure
- (void)record:(NSString *)message {
    @synchronized(self) {
        if (!self.message) self.message = message;
    }
}
@end

#define MUX_WAIT_SECONDS 600

int h3_mux_write_mp4(const char *path, const uint8_t *frames, int frame_count,
                     int width, int height, float fps, const float *pcm,
                     int samples, int channels, int sample_rate,
                     char *error, size_t error_size) {
    @autoreleasepool {
        if (!path || !*path || !frames || frame_count < 1 || width < 1 ||
            height < 1 || fps <= 0.0f) {
            mux_fail(error, error_size, "invalid native MP4 arguments");
            return 0;
        }
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        [[NSFileManager defaultManager] removeItemAtURL:url error:NULL];
        AVAssetWriter *writer = nil;
        @try {
            writer = [[AVAssetWriter alloc] initWithURL:url
                                               fileType:AVFileTypeMPEG4
                                                  error:nil];
        } @catch (NSException *exception) {
            mux_fail(error, error_size, "cannot create the MP4 writer: %s",
                     exception.reason.UTF8String);
            return 0;
        }
        if (!writer) {
            mux_fail(error, error_size, "cannot create the MP4 writer");
            return 0;
        }

        /* Video: one input, H.264, quality first. */
        NSDictionary *video_settings = @{
            AVVideoCodecKey: AVVideoCodecTypeH264,
            AVVideoWidthKey: @(width),
            AVVideoHeightKey: @(height),
            AVVideoCompressionPropertiesKey: @{
                AVVideoAverageBitRateKey:
                    @(width * height * (double)fps * 0.18),
                AVVideoProfileLevelKey:
                    AVVideoProfileLevelH264HighAutoLevel,
            },
        };
        AVAssetWriterInput *video_input =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                              outputSettings:video_settings];
        video_input.expectsMediaDataInRealTime = NO;
        AVAssetWriterInputPixelBufferAdaptor *adaptor =
            [AVAssetWriterInputPixelBufferAdaptor
                assetWriterInputPixelBufferAdaptorWithAssetWriterInput:
                    video_input
                sourcePixelBufferAttributes:@{
                    (__bridge id)kCVPixelBufferPixelFormatTypeKey:
                        @(kCVPixelFormatType_32BGRA),
                    (__bridge id)kCVPixelBufferWidthKey: @(width),
                    (__bridge id)kCVPixelBufferHeightKey: @(height),
                }];
        if (![writer canAddInput:video_input]) {
            mux_fail(error, error_size, "the writer rejects video input");
            return 0;
        }
        [writer addInput:video_input];

        /* Audio: AAC 16-bit when there is a soundtrack, no input otherwise. */
        AVAssetWriterInput *audio_input = nil;
        int have_audio =
            pcm && samples > 0 && channels > 0 && sample_rate > 0;
        if (have_audio) {
            audio_input = [AVAssetWriterInput
                assetWriterInputWithMediaType:AVMediaTypeAudio
                outputSettings:@{
                    AVFormatIDKey: @(kAudioFormatMPEG4AAC),
                    AVSampleRateKey: @(sample_rate),
                    AVNumberOfChannelsKey: @(channels),
                    AVEncoderBitRateKey: @(128000),
                }];
            audio_input.expectsMediaDataInRealTime = NO;
            if (![writer canAddInput:audio_input]) {
                audio_input = nil;
            } else {
                [writer addInput:audio_input];
            }
        }

        MuxFailure *failure = [[MuxFailure alloc] init];
        dispatch_semaphore_t video_done = dispatch_semaphore_create(0);
        dispatch_semaphore_t audio_done = dispatch_semaphore_create(0);
        dispatch_queue_t video_queue =
            dispatch_queue_create("h3.mux.video", DISPATCH_QUEUE_SERIAL);
        dispatch_queue_t audio_queue =
            dispatch_queue_create("h3.mux.audio", DISPATCH_QUEUE_SERIAL);

        if (![writer startWriting]) {
            mux_fail(error, error_size, "cannot start writing the MP4: %s",
                     writer.error.localizedDescription.UTF8String);
            return 0;
        }
        [writer startSessionAtSourceTime:kCMTimeZero];

        /* Video feed: the framework calls this block whenever the encoder can
         * take another frame, so the block appends while ready and returns
         * otherwise. Frames convert RGB24 to BGRA one pixel buffer at a
         * time. */
        __block int next_frame = 0;
        __block BOOL video_signaled = NO;
        AVAssetWriterInput *weak_video = video_input;
        AVAssetWriterInputPixelBufferAdaptor *weak_adaptor = adaptor;
        [video_input requestMediaDataWhenReadyOnQueue:video_queue
                                           usingBlock:^{
            AVAssetWriterInput *input = weak_video;
            while (input.isReadyForMoreMediaData &&
                   next_frame < frame_count) {
                int index = next_frame;
                CVPixelBufferRef buffer = NULL;
                CVReturn status = CVPixelBufferCreate(
                    kCFAllocatorDefault, width, height,
                    kCVPixelFormatType_32BGRA, nil, &buffer);
                if (status != kCVReturnSuccess) {
                    [failure record:[NSString stringWithFormat:
                        @"cannot allocate pixel buffer %d", index]];
                    next_frame = frame_count;
                    break;
                }
                CVPixelBufferLockBaseAddress(buffer, 0);
                uint8_t *destination = CVPixelBufferGetBaseAddress(buffer);
                size_t bytes_per_row = CVPixelBufferGetBytesPerRow(buffer);
                const uint8_t *source =
                    frames + (size_t)index * width * height * 3;
                for (int y = 0; y < height; y++) {
                    const uint8_t *row = source + (size_t)y * width * 3;
                    uint8_t *out = destination + (size_t)y * bytes_per_row;
                    for (int x = 0; x < width; x++) {
                        out[x * 4 + 0] = row[x * 3 + 2];
                        out[x * 4 + 1] = row[x * 3 + 1];
                        out[x * 4 + 2] = row[x * 3 + 0];
                        out[x * 4 + 3] = 255;
                    }
                }
                CVPixelBufferUnlockBaseAddress(buffer, 0);
                CMTime time = CMTimeMake(index, (int32_t)(fps + 0.5f));
                if (![weak_adaptor appendPixelBuffer:buffer
                                   withPresentationTime:time]) {
                    CVPixelBufferRelease(buffer);
                    [failure record:[NSString stringWithFormat:
                        @"cannot append frame %d: %@", index,
                        writer.error.localizedDescription ?: @"(no detail)"]];
                    next_frame = frame_count;
                    break;
                }
                CVPixelBufferRelease(buffer);
                next_frame = index + 1;
            }
            if (next_frame >= frame_count && !video_signaled) {
                video_signaled = YES;
                [input markAsFinished];
                dispatch_semaphore_signal(video_done);
            }
        }];

        /* Audio feed: 100 ms of PCM per sample buffer. The block buffer
         * allocates and owns its memory (the encoder may still be reading
         * while this block appends the next chunk), and every buffer carries
         * an explicit duration, without which finishWriting hangs. */
        if (audio_input) {
            const int bytes_per_frame = channels * sizeof(float);
            const int slice = sample_rate / 10;
            AudioStreamBasicDescription stream = {
                .mSampleRate = (Float64)sample_rate,
                .mFormatID = kAudioFormatLinearPCM,
                .mFormatFlags = kAudioFormatFlagIsFloat |
                                kAudioFormatFlagIsPacked,
                .mBytesPerPacket = (UInt32)bytes_per_frame,
                .mFramesPerPacket = 1,
                .mBytesPerFrame = (UInt32)bytes_per_frame,
                .mChannelsPerFrame = (UInt32)channels,
                .mBitsPerChannel = 32,
            };
            CMFormatDescriptionRef format = NULL;
            CMAudioFormatDescriptionCreate(kCFAllocatorDefault, &stream, 0,
                                           NULL, 0, NULL, NULL, &format);
            if (!format) {
                [failure record:@"cannot describe the audio format"];
                dispatch_semaphore_signal(audio_done);
            } else {
                __block int next_offset = 0;
                __block BOOL audio_signaled = NO;
                AVAssetWriterInput *weak_audio = audio_input;
                [audio_input requestMediaDataWhenReadyOnQueue:audio_queue
                                                   usingBlock:^{
                    AVAssetWriterInput *input = weak_audio;
                    while (input.isReadyForMoreMediaData &&
                           next_offset < samples) {
                        int offset = next_offset;
                        int count =
                            samples - offset < slice ? samples - offset : slice;
                        size_t bytes = (size_t)count * bytes_per_frame;
                        CMBlockBufferRef block = NULL;
                        if (CMBlockBufferCreateWithMemoryBlock(
                                kCFAllocatorDefault, NULL, bytes,
                                kCFAllocatorDefault, NULL, 0, bytes, 0,
                                &block) != kCMBlockBufferNoErr ||
                            CMBlockBufferReplaceDataBytes(
                                pcm + (size_t)offset * channels, block, 0,
                                bytes) != kCMBlockBufferNoErr) {
                            if (block) CFRelease(block);
                            [failure record:[NSString stringWithFormat:
                                @"cannot pack audio at %d", offset]];
                            next_offset = samples;
                            break;
                        }
                        CMTime presentation = CMTimeMake(
                            (int64_t)((double)offset / (double)sample_rate *
                                      600.0),
                            600);
                        CMSampleTimingInfo timing = {
                            .duration = CMTimeMake(count, sample_rate),
                            .presentationTimeStamp = presentation,
                            .decodeTimeStamp = kCMTimeInvalid,
                        };
                        CMSampleBufferRef sample = NULL;
                        OSStatus status = CMSampleBufferCreateReady(
                            kCFAllocatorDefault, block, format, count, 1,
                            &timing, 0, NULL, &sample);
                        if (status != noErr) {
                            CFRelease(block);
                            [failure record:[NSString stringWithFormat:
                                @"cannot build audio buffer at %d (%d)",
                                offset, (int)status]];
                            next_offset = samples;
                            break;
                        }
                        if (![input appendSampleBuffer:sample]) {
                            CMSampleBufferInvalidate(sample);
                            CFRelease(sample);
                            CFRelease(block);
                            [failure record:[NSString stringWithFormat:
                                @"cannot append audio at %d/%d: %@",
                                offset, samples,
                                writer.error.localizedDescription ?:
                                    @"(no detail)"]];
                            next_offset = samples;
                            break;
                        }
                        CFRelease(sample);
                        CFRelease(block);
                        next_offset = offset + count;
                    }
                    if (next_offset >= samples && !audio_signaled) {
                        audio_signaled = YES;
                        [input markAsFinished];
                        dispatch_semaphore_signal(audio_done);
                    }
                }];
            }
        } else {
            dispatch_semaphore_signal(audio_done);
        }

        /* Both feeds drain on their own queues; this thread only waits. */
        if (dispatch_semaphore_wait(video_done, dispatch_time(
                DISPATCH_TIME_NOW, MUX_WAIT_SECONDS * NSEC_PER_SEC))) {
            [failure record:@"timed out waiting for the video track"];
        }
        if (dispatch_semaphore_wait(audio_done, dispatch_time(
                DISPATCH_TIME_NOW, MUX_WAIT_SECONDS * NSEC_PER_SEC))) {
            [failure record:@"timed out waiting for the audio track"];
        }

        if (failure.message) {
            [writer cancelWriting];
            mux_fail(error, error_size, "%s", failure.message.UTF8String);
            return 0;
        }

        dispatch_semaphore_t finished = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{
            if (getenv("H3_MUX_DEBUG"))
                fprintf(stderr, "h3: mux finishWriting status %ld\n",
                        (long)writer.status);
            dispatch_semaphore_signal(finished);
        }];
        if (dispatch_semaphore_wait(finished, dispatch_time(
                DISPATCH_TIME_NOW, MUX_WAIT_SECONDS * NSEC_PER_SEC))) {
            mux_fail(error, error_size,
                     "timed out finishing the MP4 (status %ld)",
                     (long)writer.status);
            return 0;
        }
        if (writer.status != AVAssetWriterStatusCompleted) {
            mux_fail(error, error_size, "the MP4 writer did not finish: %s",
                     writer.error.localizedDescription.UTF8String ?
                         writer.error.localizedDescription.UTF8String :
                         [NSString stringWithFormat:@"status %ld",
                          (long)writer.status].UTF8String);
            return 0;
        }
        return 1;
    }
}
