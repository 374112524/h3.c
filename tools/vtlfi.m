/*
 * vtlfi — VideoToolbox VTLowLatencyFrameInterpolation CLI (macOS 26+)
 *
 *   vtlfi --indir D --outdir D --size WxH [--spatial 1|2] [--limit N] [--fps 24]
 *
 * spatial=1 : pure temporal interpolation (1 frame, phase 0.5), NV12 '420v'
 * spatial=2 : 2x spatial upscale + single 0.5-phase temporal interpolation
 *
 * Build:
 *   clang -fobjc-arc -fmodules -mmacosx-version-min=26.0 -O2 vtlfi.m -o vtlfi \
 *     -framework Foundation -framework VideoToolbox -framework CoreVideo \
 *     -framework CoreMedia -framework CoreGraphics -framework ImageIO
 */
#import <Foundation/Foundation.h>
#import <VideoToolbox/VTFrameProcessor.h>
#import <VideoToolbox/VTFrameProcessor_LowLatencyFrameInterpolation.h>
#import <CoreVideo/CoreVideo.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#define FMT_NV12 kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange

static inline uint8_t clamp8(float v){ if(v<0.f)return 0; if(v>255.f)return 255; return (uint8_t)lroundf(v); }

static CGImageRef LoadImage(NSString *p){
    CGImageSourceRef s=CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:p],NULL);
    if(!s) return NULL; CGImageRef i=CGImageSourceCreateImageAtIndex(s,0,NULL); CFRelease(s); return i;
}
static BOOL SavePNG(CGImageRef i, NSString *p){
    CGImageDestinationRef d=CGImageDestinationCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:p],CFSTR("public.png"),1,NULL);
    if(!d) return NO; CGImageDestinationAddImage(d,i,NULL); BOOL ok=CGImageDestinationFinalize(d); CFRelease(d); return ok;
}
static uint8_t *RenderRGBA8(CGImageRef src,size_t w,size_t h,size_t *rbOut){
    size_t rb=w*4; uint8_t *d=calloc(h,rb);
    CGColorSpaceRef cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c=CGBitmapContextCreate(d,w,h,8,rb,cs,(CGBitmapInfo)(kCGImageAlphaNoneSkipLast|kCGBitmapByteOrder32Big));
    if(!c){free(d);CGColorSpaceRelease(cs);return NULL;}
    CGContextSetInterpolationQuality(c,kCGInterpolationHigh);
    CGContextDrawImage(c,CGRectMake(0,0,w,h),src); CGContextFlush(c);
    CGContextRelease(c); CGColorSpaceRelease(cs); *rbOut=rb; return d;
}
static CGImageRef ImgFromRGBA8(const uint8_t *d,size_t w,size_t h,size_t rb){
    CGColorSpaceRef cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c=CGBitmapContextCreate((void*)d,w,h,8,rb,cs,(CGBitmapInfo)(kCGImageAlphaNoneSkipLast|kCGBitmapByteOrder32Big));
    if(!c){CGColorSpaceRelease(cs);return NULL;}
    CGImageRef i=CGBitmapContextCreateImage(c); CGContextRelease(c); CGColorSpaceRelease(cs); return i;
}
static CVPixelBufferRef MakePB(OSType fmt,size_t w,size_t h){
    NSDictionary *a=@{(__bridge NSString*)kCVPixelBufferIOSurfacePropertiesKey:@{},
                      (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey:@YES,
                      (__bridge NSString*)kCVPixelBufferWidthKey:@(w),
                      (__bridge NSString*)kCVPixelBufferHeightKey:@(h),
                      (__bridge NSString*)kCVPixelBufferPixelFormatTypeKey:@(fmt)};
    CVPixelBufferRef pb=NULL;
    if(CVPixelBufferCreate(kCFAllocatorDefault,w,h,fmt,(__bridge CFDictionaryRef)a,&pb)!=kCVReturnSuccess) return NULL;
    return pb;
}
/* BT.709 limited range RGB -> NV12 */
static BOOL RGBA8ToNV12(const uint8_t *rgb,size_t rb,CVPixelBufferRef pb,size_t w,size_t h){
    if(CVPixelBufferLockBaseAddress(pb,0)!=kCVReturnSuccess) return NO;
    uint8_t *yp=(uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb,0);
    uint8_t *uvp=(uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb,1);
    size_t ys=CVPixelBufferGetBytesPerRowOfPlane(pb,0), uvs=CVPixelBufferGetBytesPerRowOfPlane(pb,1);
    if(!yp||!uvp){CVPixelBufferUnlockBaseAddress(pb,0);return NO;}
    const float Kr=0.2126f,Kg=0.7152f,Kb=0.0722f;
    for(size_t y=0;y<h;y++){
        const uint8_t *s=rgb+y*rb; uint8_t *d=yp+y*ys;
        for(size_t x=0;x<w;x++){
            float Y=Kr*s[x*4]+Kg*s[x*4+1]+Kb*s[x*4+2];
            d[x]=clamp8(16.f+219.f*Y/255.f);
        }
    }
    for(size_t y=0;y<h;y+=2){
        uint8_t *d=uvp+(y/2)*uvs;
        for(size_t x=0;x<w;x+=2){
            float r=0,g=0,b=0;
            for(int dy=0;dy<2&&y+dy<h;dy++) for(int dx=0;dx<2&&x+dx<w;dx++){
                const uint8_t *s=rgb+(y+dy)*rb+(x+dx)*4; r+=s[0]; g+=s[1]; b+=s[2];
            }
            r/=4.f; g/=4.f; b/=4.f;
            float Y=Kr*r+Kg*g+Kb*b;
            float U=(b-Y)/1.8556f, V=(r-Y)/1.5748f;
            d[x]=clamp8(128.f+224.f*U/255.f);
            d[x+1]=clamp8(128.f+224.f*V/255.f);
        }
    }
    CVPixelBufferUnlockBaseAddress(pb,0);
    return YES;
}
static BOOL NV12ToRGBA8(CVPixelBufferRef pb,uint8_t *rgb,size_t rb,size_t w,size_t h){
    if(CVPixelBufferLockBaseAddress(pb,kCVPixelBufferLock_ReadOnly)!=kCVReturnSuccess) return NO;
    const uint8_t *yp=(const uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb,0);
    const uint8_t *uvp=(const uint8_t*)CVPixelBufferGetBaseAddressOfPlane(pb,1);
    size_t ys=CVPixelBufferGetBytesPerRowOfPlane(pb,0), uvs=CVPixelBufferGetBytesPerRowOfPlane(pb,1);
    for(size_t y=0;y<h;y++){
        const uint8_t *sy=yp+y*ys; const uint8_t *suv=uvp+(y/2)*uvs;
        uint8_t *d=rgb+y*rb;
        for(size_t x=0;x<w;x++){
            float Y=1.164383f*((float)sy[x]-16.f);
            float U=1.138393f*((float)suv[(x/2)*2]-128.f);
            float V=1.138393f*((float)suv[(x/2)*2+1]-128.f);
            d[x*4+0]=clamp8(Y+1.5748f*V);
            d[x*4+1]=clamp8(Y-0.1873f*U-0.4681f*V);
            d[x*4+2]=clamp8(Y+1.8556f*U);
            d[x*4+3]=255;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb,kCVPixelBufferLock_ReadOnly);
    return YES;
}

int main(int argc,const char *argv[]) {
    @autoreleasepool {
        NSString *inDir=nil,*outDir=nil,*sizeStr=nil;
        NSInteger limit=0,fps=24,spatial=1;
        for(int i=1;i<argc;i++){
            NSString *a=[NSString stringWithUTF8String:argv[i]];
            if([a isEqualToString:@"--indir"]&&i+1<argc) inDir=[NSString stringWithUTF8String:argv[++i]];
            else if([a isEqualToString:@"--outdir"]&&i+1<argc) outDir=[NSString stringWithUTF8String:argv[++i]];
            else if([a isEqualToString:@"--size"]&&i+1<argc) sizeStr=[NSString stringWithUTF8String:argv[++i]];
            else if([a isEqualToString:@"--limit"]&&i+1<argc) limit=atoi(argv[++i]);
            else if([a isEqualToString:@"--fps"]&&i+1<argc) fps=atoi(argv[++i]);
            else if([a isEqualToString:@"--spatial"]&&i+1<argc) spatial=atoi(argv[++i]);
            else { fprintf(stderr,"usage: vtlfi --indir D --outdir D --size WxH [--spatial 1|2]\n"); return 2; }
        }
        if(!inDir||!outDir||!sizeStr) return 2;
        size_t inW=0,inH=0; sscanf(sizeStr.UTF8String,"%zux%zu",&inW,&inH);
        size_t outW=inW*(size_t)spatial, outH=inH*(size_t)spatial;

        NSFileManager *fm=[NSFileManager defaultManager];
        [fm createDirectoryAtPath:outDir withIntermediateDirectories:YES attributes:nil error:nil];
        NSArray *all=[[fm contentsOfDirectoryAtPath:inDir error:nil]
            filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"self ENDSWITH[c] '.png'"]];
        NSArray *files=[all sortedArrayUsingSelector:@selector(compare:)];
        if(limit>0&&(NSInteger)files.count>limit) files=[files subarrayWithRange:NSMakeRange(0,limit)];
        if(files.count<2){fprintf(stderr,"ERR need >=2 frames\n");return 2;}

        VTLowLatencyFrameInterpolationConfiguration *cfg =
            spatial==2 ? [[VTLowLatencyFrameInterpolationConfiguration alloc]
                            initWithFrameWidth:(NSInteger)inW frameHeight:(NSInteger)inH spatialScaleFactor:2]
                       : [[VTLowLatencyFrameInterpolationConfiguration alloc]
                            initWithFrameWidth:(NSInteger)inW frameHeight:(NSInteger)inH numberOfInterpolatedFrames:1];
        if(!cfg){fprintf(stderr,"ERR config nil\n");return 1;}
        fprintf(stderr,"cfg %zux%zu -> %zux%zu spatial=%ld frames=%lu\n",inW,inH,outW,outH,(long)spatial,(unsigned long)files.count);

        VTFrameProcessor *proc=[[VTFrameProcessor alloc] init];
        NSError *err=nil;
        if(![proc startSessionWithConfiguration:cfg error:&err]){
            fprintf(stderr,"ERR startSession: %s (code %ld)\n",err.localizedDescription.UTF8String,(long)err.code); return 1;
        }

        __block int outIdx=0; __block BOOL failed=NO;
        uint8_t *outRGB=calloc(outH,outW*4);
        time_t start=time(NULL);

        /* helper: dump a pixel buffer */
        void (^dumpPB)(CVPixelBufferRef,size_t,size_t) = ^(CVPixelBufferRef pb,size_t w,size_t h){
            uint8_t *tmp=calloc(h,w*4);
            if(NV12ToRGBA8(pb,tmp,w*4,w,h)){
                CGImageRef oi=ImgFromRGBA8(tmp,w,h,w*4);
                NSString *op=[outDir stringByAppendingPathComponent:[NSString stringWithFormat:@"%05d.png",outIdx++]];
                SavePNG(oi,op); CGImageRelease(oi);
            }
            free(tmp);
        };

        /* frame 0: spatial==1 -> straight copy; spatial==2 -> CPU 2x pre-scale */
        if(spatial==1){
            CGImageRef i0=LoadImage([inDir stringByAppendingPathComponent:files[0]]);
            if(i0){ SavePNG(i0,[outDir stringByAppendingPathComponent:[NSString stringWithFormat:@"%05d.png",outIdx++]]); CGImageRelease(i0); }
        } else {
            CGImageRef i0=LoadImage([inDir stringByAppendingPathComponent:files[0]]);
            if(i0){
                size_t rb=0; uint8_t *s=RenderRGBA8(i0,inW,inH,&rb);
                uint8_t *d=calloc(outH,outW*4);
                CGColorSpaceRef cs=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                CGContextRef c=CGBitmapContextCreate(d,outW,outH,8,outW*4,cs,(CGBitmapInfo)(kCGImageAlphaNoneSkipLast|kCGBitmapByteOrder32Big));
                CGContextSetInterpolationQuality(c,kCGInterpolationHigh);
                CGImageRef big=ImgFromRGBA8(s,inW,inH,rb);
                CGContextDrawImage(c,CGRectMake(0,0,outW,outH),big);
                CGContextFlush(c);
                CGImageRef oi=CGBitmapContextCreateImage(c);
                SavePNG(oi,[outDir stringByAppendingPathComponent:[NSString stringWithFormat:@"%05d.png",outIdx++]]);
                CGImageRelease(oi); CGImageRelease(big); CGContextRelease(c); CGColorSpaceRelease(cs);
                free(s); free(d); CGImageRelease(i0);
            }
        }

        CVPixelBufferRef prevPB=nil;
        {   /* seed previous frame from files[0] */
            CGImageRef img=LoadImage([inDir stringByAppendingPathComponent:files[0]]);
            if(img){
                size_t rb=0; uint8_t *rgb=RenderRGBA8(img,inW,inH,&rb); CGImageRelease(img);
                CVPixelBufferRef pb=MakePB(FMT_NV12,inW,inH);
                if(rgb&&pb&&RGBA8ToNV12(rgb,rb,pb,inW,inH)) prevPB=pb;
                free(rgb);
            }
            if(!prevPB){ fprintf(stderr,"ERR seed frame\n"); return 1; }
        }
        for(NSUInteger i=1;i<files.count;i++){
            @autoreleasepool {
                CGImageRef img=LoadImage([inDir stringByAppendingPathComponent:files[i]]);
                if(!img){failed=YES;break;}
                size_t rb=0; uint8_t *rgb=RenderRGBA8(img,inW,inH,&rb); CGImageRelease(img);
                CVPixelBufferRef srcPB=MakePB(FMT_NV12,inW,inH);
                if(!rgb||!srcPB||!RGBA8ToNV12(rgb,rb,srcPB,inW,inH)){failed=YES;break;}
                free(rgb);

                VTFrameProcessorFrame *pf=[[VTFrameProcessorFrame alloc] initWithBuffer:prevPB
                    presentationTimeStamp:CMTimeMake((int64_t)((i-1)*1000),(int32_t)(fps*1000))];
                VTFrameProcessorFrame *sf=[[VTFrameProcessorFrame alloc] initWithBuffer:srcPB
                    presentationTimeStamp:CMTimeMake((int64_t)(i*1000),(int32_t)(fps*1000))];

                NSMutableArray<VTFrameProcessorFrame *> *dests=[NSMutableArray array];
                CVPixelBufferRef dpbs[2]={NULL,NULL};
                NSUInteger nD = (spatial==2)?2:1;
                for(NSUInteger k=0;k<nD;k++) dpbs[k]=MakePB(FMT_NV12,outW,outH);
                if(spatial==2){
                    /* doc: destinationFrames must also carry the scaled source frame */
                    [dests addObject:[[VTFrameProcessorFrame alloc] initWithBuffer:dpbs[1]
                        presentationTimeStamp:CMTimeMake((int64_t)(i*1000),(int32_t)(fps*1000))]];
                    [dests addObject:[[VTFrameProcessorFrame alloc] initWithBuffer:dpbs[0]
                        presentationTimeStamp:CMTimeMake((int64_t)(((double)(i-1)+0.5)*1000),(int32_t)(fps*1000))]];
                } else {
                    [dests addObject:[[VTFrameProcessorFrame alloc] initWithBuffer:dpbs[0]
                        presentationTimeStamp:CMTimeMake((int64_t)(((double)(i-1)+0.5)*1000),(int32_t)(fps*1000))]];
                }
                VTLowLatencyFrameInterpolationParameters *params=[[VTLowLatencyFrameInterpolationParameters alloc]
                    initWithSourceFrame:sf previousFrame:pf interpolationPhase:@[@0.5] destinationFrames:dests];
                if(!params){fprintf(stderr,"ERR params nil @%lu\n",(unsigned long)i);failed=YES;break;}
                if(![proc processWithParameters:params error:&err]){
                    fprintf(stderr,"ERR process @%lu: %s\n",(unsigned long)i,err.localizedDescription.UTF8String);
                    failed=YES;break;
                }
                dumpPB(dpbs[0],outW,outH);              /* interpolated frame */
                if(spatial==2 && dpbs[1]){ dumpPB(dpbs[1],outW,outH); }  /* scaled current frame */
                if(spatial==1){ dumpPB(srcPB,outW,outH); }                /* original current frame */
                for(NSUInteger k=0;k<nD;k++) if(dpbs[k]) CFRelease(dpbs[k]);

                CVPixelBufferRelease(prevPB);
                prevPB = srcPB;                          /* transfer ownership */
            }
            if(failed) break;
        }
        if(prevPB) CVPixelBufferRelease(prevPB);
        [proc endSession];
        free(outRGB);
        double dt=difftime(time(NULL),start);
        fprintf(stderr,"%s out=%d in %.1fs (%.3f s/输出帧, %.3f s/输入对)\n",
                failed?"FAIL":"OK",outIdx,dt,dt/(outIdx?outIdx:1),dt/(double)(files.count-1));
        return failed?1:0;
    }
}
