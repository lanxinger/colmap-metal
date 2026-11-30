//
//  SIFTOrientation.h
//  SkyLight
//
//  Created by Luke Van In on 2023/01/08.
//
#include <simd/simd.h>

#ifndef SIFTOrientation_h
#define SIFTOrientation_h

#define SIFT_ORIENTATION_HISTOGRAM_BINS 36
// Threads per keypoint threadgroup in the siftOrientation kernel.
#define SIFT_ORIENTATION_THREADS 32

struct SIFTOrientationParameters {
    float delta;
    float lambda;
    float orientationThreshold;
    int32_t width;
    int32_t height;
};


struct SIFTOrientationKeypoint {
    int32_t index;
    float absoluteX;
    float absoluteY;
    int32_t scale;
    float sigma;
};


struct SIFTOrientationResult {
    int32_t keypoint;
    int32_t count;
    float orientations[SIFT_ORIENTATION_HISTOGRAM_BINS];
};

#endif /* SIFTOrientation_h */
