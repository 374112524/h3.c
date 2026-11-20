/*
 * vtfrc — VideoToolbox VTFrameProcessor frame-rate conversion CLI (macOS 15.4+)
 *
 * PNG sequence mode:
 *   vtfrc --indir D --outdir D --size WxH [--phases 0.5] [--limit N] [--q quality|normal]
 *
 * Raw pipe mode (rgba8, stdin -> stdout, 4 bytes/px):
 *   ffmpeg -i in.mp4 -f rawvideo -pix_fmt rgba - \
 *     | vtfrc --raw --size 1080x1920 --frames 4319 --fps 24 \
 *     | ffmpeg -f rawvideo -pix_fmt rgba -s 1080x1920 -r 48 -i - ...
 *
 * Output order: f0, mid(f0,f1), f1, mid(f1,f2), f2, ...  (2N-1 frames for 1 phase)
 *
 * Build:
 *   clang -fobjc-arc -fmodules -mmacosx-version-min=26.0 -O2 vtfrc.m -o vtfrc \
 *     -framework Foundation -framework VideoToolbox -framework CoreVideo \
 *     -framework CoreMedia -framework CoreGraphics -framework ImageIO
 */
#import <Foundation/Foundation.h>
#import <VideoToolbox/VTFrameProcessor.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <signal.h>
#import <unistd.h>

#define PIX_FMT_HALF kCVPixelFormatType_64RGBAHalf

static inline uint8_t clamp8(float v) {
    if (v < 0.f) return 0;
    if (v > 255.f) return 255;
    return (uint8_t)lroundf(v);
}

/* ---------- byte-exact pipe IO ---------- */

static BOOL ReadFull(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r < 0) { if (errno == EINTR) continue; return NO; }
        if (r == 0) return NO;              /* short input = truncated stream */
        got += (size_t)r;
    }
    return YES;
}

static BOOL WriteFull(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = write(fd, p + sent, n - sent);
        if (r < 0) { if (errno == EINTR) continue; return NO; }
        sent += (size_t)r;
    }
    return YES;
}

/* ---------- PNG helpers ---------- */

static CGImageRef LoadImage(NSString *path) {
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:path], NULL);
    if (!src) { fprintf(stderr, "ERR cannot open %s\n", path.UTF8String); return NULL; }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    return img;
}

static BOOL SavePNG(CGImageRef img, NSString *path) {
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)[NSURL fileURLWithPath:path], CFSTR("public.png"), 1, NULL);
    if (!dst) return NO;
    CGImageDestinationAddImage(dst, img, NULL);
    BOOL ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    return ok;
}

static uint8_t *RenderRGBA8(CGImageRef src, size_t w, size_t h, size_t *rbOut) {
    size_t rb = w * 4;
    uint8_t *data = calloc(h, rb);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(data, w, h, 8, rb, cs,
        (CGBitmapInfo)(kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big));
    if (!ctx) { free(data); CGColorSpaceRelease(cs); return NULL; }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), src);
    CGContextFlush(ctx);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    *rbOut = rb;
    return data;
}

static CGImageRef CGImageFromRGBA8(const uint8_t *data, size_t w, size_t h, size_t rb) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate((void *)data, w, h, 8, rb, cs,
        (CGBitmapInfo)(kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big));
    if (!ctx) { CGColorSpaceRelease(cs); return NULL; }
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    return img;
}

/* ---------- pixel buffers ---------- */

static CVPixelBufferRef MakePB(OSType fmt, size_t w, size_t h) {
    NSDictionary *attrs = @{
        (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey : @YES,
        (__bridge NSString *)kCVPixelBufferWidthKey  : @(w),
        (__bridge NSString *)kCVPixelBufferHeightKey : @(h),
        (__bridge NSString *)kCVPixelBufferPixelFormatTypeKey : @(fmt)
    };
    CVPixelBufferRef pb = NULL;
    CVReturn r = CVPixelBufferCreate(kCFAllocatorDefault, w, h, fmt,
                                     (__bridge CFDictionaryRef)attrs, &pb);
    if (r != kCVReturnSuccess || !pb) {
        fprintf(stderr, "ERR CVPixelBufferCreate %zux%zu -> %d\n", w, h, r);
        return NULL;
    }
    return pb;
}

static BOOL RGBA8ToRGBAH(const uint8_t *rgb, size_t rb, CVPixelBufferRef pb, size_t w, size_t h) {
    if (CVPixelBufferLockBaseAddress(pb, 0) != kCVReturnSuccess) return NO;
    __fp16 *dst = (__fp16 *)CVPixelBufferGetBaseAddress(pb);
    size_t stride = CVPixelBufferGetBytesPerRow(pb)/sizeof(__fp16);
    for (size_t y=0;y<h;y++) {
        const uint8_t *s=rgb+y*rb; __fp16 *d=dst+y*stride;
        for (size_t x=0;x<w;x++) {
            d[x*4+0]=(__fp16)(s[x*4+0]/255.f);
            d[x*4+1]=(__fp16)(s[x*4+1]/255.f);
            d[x*4+2]=(__fp16)(s[x*4+2]/255.f);
            d[x*4+3]=(__fp16)1.0f;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return YES;
}

static BOOL RGBAHToRGBA8(CVPixelBufferRef pb, uint8_t *rgb, size_t rb, size_t w, size_t h) {
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return NO;
    const __fp16 *src=(const __fp16 *)CVPixelBufferGetBaseAddress(pb);
    size_t stride=CVPixelBufferGetBytesPerRow(pb)/sizeof(__fp16);
    for (size_t y=0;y<h;y++) {
        const __fp16 *s=src+y*stride; uint8_t *d=rgb+y*rb;
        for (size_t x=0;x<w;x++) {
            d[x*4+0]=clamp8((float)s[x*4+0]*255.f);
            d[x*4+1]=clamp8((float)s[x*4+1]*255.f);
            d[x*4+2]=clamp8((float)s[x*4+2]*255.f);
            d[x*4+3]=255;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    return YES;
}

/* One interpolation request: prev/cur RGBA8 -> k interpolated RGBA8 frames.
 * Returns NO on any failure; `err` carries the VT error when available. */
static BOOL ProcessPair(VTFrameProcessor *proc,
                        size_t w, size_t h, int fps,
                        const uint8_t *prevRGBA, size_t prevRb,
                        const uint8_t *curRGBA, size_t curRb,
                        int64_t prevIdx,
                        NSArray<NSNumber *> *phases,
                        BOOL first,
                        NSError **err,
                        uint8_t **outRGBA, size_t outRb) {
    CVPixelBufferRef spb = MakePB(PIX_FMT_HALF, w, h);
    CVPixelBufferRef npb = MakePB(PIX_FMT_HALF, w, h);
    if (!spb || !npb) { if (spb) CFRelease(spb); if (npb) CFRelease(npb); return NO; }
    BOOL ok = RGBA8ToRGBAH(prevRGBA, prevRb, spb, w, h) &&
              RGBA8ToRGBAH(curRGBA, curRb, npb, w, h);
    if (!ok) { CFRelease(spb); CFRelease(npb); return NO; }

    VTFrameProcessorFrame *sf = [[VTFrameProcessorFrame alloc]
        initWithBuffer:spb presentationTimeStamp:CMTimeMake(prevIdx, (int32_t)fps)];
    VTFrameProcessorFrame *nf = [[VTFrameProcessorFrame alloc]
        initWithBuffer:npb presentationTimeStamp:CMTimeMake(prevIdx + 1, (int32_t)fps)];

    NSUInteger nPh = phases.count;
    NSMutableArray<VTFrameProcessorFrame *> *dests = [NSMutableArray arrayWithCapacity:nPh];
    CVPixelBufferRef dpbs[16]; NSUInteger made = 0;
    for (NSUInteger k = 0; k < nPh && k < 16; k++) {
        CVPixelBufferRef dpb = MakePB(PIX_FMT_HALF, w, h);
        if (!dpb) break;
        dpbs[made++] = dpb;
        double ph = phases[k].doubleValue;
        [dests addObject:[[VTFrameProcessorFrame alloc]
            initWithBuffer:dpb
            presentationTimeStamp:CMTimeMake((int64_t)((prevIdx + ph) * 1000), (int32_t)(fps * 1000))]];
    }
    if (made != nPh) {
        for (NSUInteger k = 0; k < made; k++) CFRelease(dpbs[k]);
        CFRelease(spb); CFRelease(npb);
        return NO;
    }

    VTFrameRateConversionParameters *params = [[VTFrameRateConversionParameters alloc]
        initWithSourceFrame:sf
                  nextFrame:nf
                opticalFlow:nil
         interpolationPhase:phases
             submissionMode:(first ? VTFrameRateConversionParametersSubmissionModeRandom
                                   : VTFrameRateConversionParametersSubmissionModeSequential)
          destinationFrames:dests];
    if (!params) {
        for (NSUInteger k = 0; k < made; k++) CFRelease(dpbs[k]);
        CFRelease(spb); CFRelease(npb);
        return NO;
    }

    ok = [proc processWithParameters:params error:err];
    if (ok) {
        for (NSUInteger k = 0; k < made; k++)
            ok = ok && RGBAHToRGBA8(dpbs[k], outRGBA[k], outRb, w, h);
    }
    for (NSUInteger k = 0; k < made; k++) CFRelease(dpbs[k]);
    CFRelease(spb); CFRelease(npb);
    return ok;
}

static NSString *Usage(void) {
    return @"vtfrc --indir D --outdir D --size WxH [--phases 0.5] [--limit N] [--fps 24] [--q normal|quality]\n"
            "      vtfrc --raw --size WxH --frames N [--fps 24] [--q normal|quality]  (rgba8 via stdin/stdout)\n";
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        signal(SIGPIPE, SIG_IGN);

        NSString *inDir=nil, *outDir=nil, *sizeStr=nil, *phasesStr=@"0.5", *qStr=@"quality";
        NSInteger limit=0, fps=24, rawFrames=0;
        BOOL keepOrig=YES, rawMode=NO;
        for (int i=1;i<argc;i++) {
            NSString *a=[NSString stringWithUTF8String:argv[i]];
            if ([a isEqualToString:@"--indir"] && i+1<argc) inDir=[NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--outdir"] && i+1<argc) outDir=[NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--size"] && i+1<argc) sizeStr=[NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--phases"] && i+1<argc) phasesStr=[NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--frames"] && i+1<argc) rawFrames=atoi(argv[++i]);
            else if ([a isEqualToString:@"--limit"] && i+1<argc) limit=atoi(argv[++i]);
            else if ([a isEqualToString:@"--fps"] && i+1<argc) fps=atoi(argv[++i]);
            else if ([a isEqualToString:@"--q"] && i+1<argc) qStr=[NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--no-orig"]) keepOrig=NO;
            else if ([a isEqualToString:@"--raw"]) rawMode=YES;
            else { fprintf(stderr, "%s\n", Usage().UTF8String); return 2; }
        }
        if (!sizeStr) { fprintf(stderr, "%s\n", Usage().UTF8String); return 2; }
        if (rawMode) {
            if (rawFrames < 2) { fprintf(stderr, "ERR --raw needs --frames >= 2\n"); return 2; }
        } else if (!inDir || !outDir) {
            fprintf(stderr, "%s\n", Usage().UTF8String); return 2;
        }

        size_t inW=0, inH=0;
        sscanf(sizeStr.UTF8String, "%zux%zu", &inW, &inH);
        if (!inW || !inH) { fprintf(stderr, "ERR bad --size\n"); return 2; }
        size_t rb = inW * 4;

        NSMutableArray<NSNumber *> *phases=[NSMutableArray array];
        for (NSString *t in [phasesStr componentsSeparatedByString:@","])
            [phases addObject:@(t.doubleValue)];
        NSUInteger nPh = phases.count;
        if (nPh == 0 || nPh > 16) { fprintf(stderr, "ERR bad --phases\n"); return 2; }

        VTFrameRateConversionConfigurationQualityPrioritization q =
            [qStr isEqualToString:@"normal"] ? VTFrameRateConversionConfigurationQualityPrioritizationNormal
                                             : VTFrameRateConversionConfigurationQualityPrioritizationQuality;
        VTFrameRateConversionConfiguration *cfg =
            [[VTFrameRateConversionConfiguration alloc] initWithFrameWidth:(NSInteger)inW
                                                              frameHeight:(NSInteger)inH
                                                       usePrecomputedFlow:NO
                                                    qualityPrioritization:q
                                                                 revision:VTFrameRateConversionConfigurationRevision1];
        if (!cfg) { fprintf(stderr, "ERR config init failed\n"); return 1; }

        VTFrameProcessor *proc=[[VTFrameProcessor alloc] init];
        NSError *err=nil;
        if (![proc startSessionWithConfiguration:cfg error:&err]) {
            fprintf(stderr, "ERR startSession: %s\n", err.localizedDescription.UTF8String); return 1;
        }

        time_t t0 = time(NULL);
        int64_t outCount = 0;
        BOOL failed = NO;

        /* ---------------- raw pipe mode ---------------- */
        if (rawMode) {
            fprintf(stderr, "raw %zux%zu frames=%ld phases=%s q=%s\n",
                    inW, inH, (long)rawFrames, phasesStr.UTF8String, qStr.UTF8String);

            uint8_t *prev = malloc(rb * inH);
            uint8_t *cur  = malloc(rb * inH);
            uint8_t **outs = malloc(sizeof(uint8_t *) * nPh);
            for (NSUInteger k = 0; k < nPh; k++) outs[k] = malloc(rb * inH);
            if (!prev || !cur || !outs) { fprintf(stderr, "ERR alloc\n"); return 1; }

            if (!ReadFull(STDIN_FILENO, prev, rb * inH)) {
                fprintf(stderr, "ERR cannot read frame 0 from stdin\n"); return 1;
            }
            if (!WriteFull(STDOUT_FILENO, prev, rb * inH)) return 1;
            outCount++;

            for (int64_t i = 1; i < rawFrames; i++) {
                if (!ReadFull(STDIN_FILENO, cur, rb * inH)) {
                    fprintf(stderr, "WARN stdin ended at frame %lld of %ld\n", (long long)i, (long)rawFrames);
                    break;
                }
                if (!ProcessPair(proc, inW, inH, (int)fps, prev, rb, cur, rb, i-1,
                                 phases, (i == 1), &err, outs, rb)) {
                    fprintf(stderr, "ERR process at pair %lld: %s\n",
                            (long long)i, err ? err.localizedDescription.UTF8String : "unknown");
                    failed = YES; break;
                }
                for (NSUInteger k = 0; k < nPh; k++) {
                    if (!WriteFull(STDOUT_FILENO, outs[k], rb * inH)) { failed = YES; break; }
                    outCount++;
                }
                if (failed) break;
                if (!WriteFull(STDOUT_FILENO, cur, rb * inH)) { failed = YES; break; }
                outCount++;
                memcpy(prev, cur, rb * inH);
                if ((i % 200) == 0) {
                    double el = difftime(time(NULL), t0);
                    fprintf(stderr, "  %lld/%ld pairs  %.1f min  %.3f s/pair\n",
                            (long long)i, (long)rawFrames, el/60.0, el / (double)i);
                }
            }
            free(prev); free(cur); free(outs);
            fprintf(stderr, "%s frames_out=%lld in %.1f min\n",
                    failed ? "FAIL" : "OK", (long long)outCount, difftime(time(NULL), t0)/60.0);
            [proc endSession];
            return failed ? 1 : 0;
        }

        /* ---------------- PNG sequence mode ---------------- */
        NSFileManager *fm=[NSFileManager defaultManager];
        [fm createDirectoryAtPath:outDir withIntermediateDirectories:YES attributes:nil error:nil];
        NSArray *all=[[fm contentsOfDirectoryAtPath:inDir error:nil]
            filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"self ENDSWITH[c] '.png'"]];
        NSArray *files=[all sortedArrayUsingSelector:@selector(compare:)];
        if (limit>0 && (NSInteger)files.count>limit) files=[files subarrayWithRange:NSMakeRange(0, limit)];
        if (files.count<2) { fprintf(stderr, "ERR need >=2 frames, got %lu\n",(unsigned long)files.count); return 2; }

        fprintf(stderr, "png %zux%zu q=%s phases=%s frames=%lu\n", inW, inH, qStr.UTF8String,
                phasesStr.UTF8String, (unsigned long)files.count);

        int outIdx=0;
        uint8_t **outs = malloc(sizeof(uint8_t *) * nPh);
        for (NSUInteger k = 0; k < nPh; k++) outs[k] = malloc(rb * inH);
        uint8_t *prevRGBA = NULL;

        for (NSUInteger i=0;i<files.count;i++) {
            @autoreleasepool {
                CGImageRef img=LoadImage([inDir stringByAppendingPathComponent:files[i]]);
                if (!img) { failed=YES; break; }
                size_t prb=0; uint8_t *rgb=RenderRGBA8(img,inW,inH,&prb);
                CGImageRelease(img);
                if (!rgb) { failed=YES; break; }

                if (keepOrig) {
                    CGImageRef oi=CGImageFromRGBA8(rgb,inW,inH,prb);
                    SavePNG(oi, [outDir stringByAppendingPathComponent:
                                 [NSString stringWithFormat:@"%05d.png", outIdx++]]);
                    CGImageRelease(oi);
                }

                if (i > 0) {
                    if (!ProcessPair(proc, inW, inH, (int)fps, prevRGBA, prb, rgb, prb, (int64_t)i-1,
                                     phases, (i == 1), &err, outs, rb)) {
                        fprintf(stderr,"ERR process @%lu: %s\n",(unsigned long)i,
                                err ? err.localizedDescription.UTF8String : "unknown");
                        failed=YES; free(rgb); break;
                    }
                    for (NSUInteger k=0;k<nPh;k++) {
                        CGImageRef oi=CGImageFromRGBA8(outs[k],inW,inH,rb);
                        SavePNG(oi, [outDir stringByAppendingPathComponent:
                                     [NSString stringWithFormat:@"%05d.png", outIdx++]]);
                        CGImageRelease(oi);
                    }
                }
                if (!prevRGBA) prevRGBA = malloc(rb * inH);
                memcpy(prevRGBA, rgb, rb * inH);
                free(rgb);
            }
            if (failed) break;
        }
        free(prevRGBA);
        free(outs);
        [proc endSession];
        double dt=difftime(time(NULL),t0);
        fprintf(stderr, "%s out=%d frames in %.1fs (%.3f s/out, %.3f s/pair)\n",
                failed?"FAIL":"OK", outIdx, dt, dt/(outIdx?outIdx:1), dt/(double)(files.count-1));
        return failed?1:0;
    }
}
