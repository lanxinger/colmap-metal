//
//  SIFTDescriptor.metal
//  SkyLight
//
//  Created by Luke Van In on 2023/01/08.
//

#include <metal_stdlib>

#include "Common.hpp"
#include "../include/SIFTDescriptor.h"

using namespace metal;


// One SIMD group (32 threads) per descriptor: two threads per spatial
// histogram cell (cellIdx = tid >> 1, halfIdx = tid & 1). Each cell scans only
// the tight conservative bounding box intersecting its support, merges the two
// halves with simd_shuffle_xor, and all 32 threads run two-pass L2/root-clamp
// normalization in parallel using simd_sum / simd_all.
kernel void siftDescriptors(
    device SIFTDescriptorResult * results [[buffer(0)]],
    device SIFTDescriptorInput * inputs [[buffer(1)]],
    constant SIFTDescriptorParameters & parameters [[buffer(2)]],
    texture2d_array<float, access::read> gaussianTextures [[texture(0)]],
    uint groupId [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int d = SIFT_DESCRIPTOR_HISTOGRAM_WIDTH; // 4
    const int bins = SIFT_DESCRIPTOR_ORIENTATION_BINS; // 8
    const float tau = 2 * M_PI_F;

    threadgroup float features[SIFT_DESCRIPTOR_FEATURE_COUNT];

    const SIFTDescriptorInput input = inputs[groupId];

    const float px = float(input.absoluteX) / parameters.delta;
    const float py = float(input.absoluteY) / parameters.delta;
    const int maxScale = parameters.scalesPerOctave + 2;

    // Keep the descriptor bounds check here so descriptor sampling never
    // reads outside the gradient source texture. All inputs are uniform
    // across the threadgroup, so this branch is uniform.
    const bool valid = isfinite(input.theta) &&
                       px >= 0.0f && py >= 0.0f &&
                       px < (float)parameters.width &&
                       py < (float)parameters.height &&
                       input.scale >= 0 && input.scale <= maxScale;
    if (!valid) {
        if (tid == 0) {
            device SIFTDescriptorResult & result = results[groupId];
            result.valid = 0;
            result.keypoint = input.keypoint;
            result.theta = input.theta;
        }
        return;
    }

    const float cosT = cos(input.theta);
    const float sinT = sin(input.theta);
    const float binsPerRadian = (float)bins / tau;
    const float exponentDenominator = (float)(d * d) * 0.5;
    const float interval = (float)input.scale + input.subScale;
    const float intervals = (float)parameters.scalesPerOctave;
    const float sigma = 1.6;
    const float scale = sigma * pow(2.0, interval / intervals);
    const float histogramWidth = 3.0 * scale; // 3.0 constant from Whess (OpenSIFT)
    const int radius = histogramWidth * sqrt(2.0) * ((float)d + 1.0) * 0.5 + 0.5;

    const int cellIdx = int(tid >> 1);
    const int halfIdx = int(tid & 1u);
    const int cellX = cellIdx & 3;
    const int cellY = cellIdx >> 2;

    float localBins[SIFT_DESCRIPTOR_ORIENTATION_BINS];
    for (int b = 0; b < bins; b++) {
        localBins[b] = 0.0f;
    }

    const int cx = int(round(px));
    const int cy = int(round(py));

    const float rx0 = (float)cellX - 1.5f;
    const float ry0 = (float)cellY - 1.5f;
    const float centerDx = histogramWidth * (cosT * rx0 - sinT * ry0);
    const float centerDy = histogramWidth * (sinT * rx0 + cosT * ry0);
    const float halfExtent = histogramWidth * (abs(cosT) + abs(sinT)) + 1.0f;

    const int minX = max(max(1, cx - radius), int(floor(px + centerDx - halfExtent)));
    const int maxX = min(min(parameters.width - 2, cx + radius),
                         int(ceil(px + centerDx + halfExtent)));
    const int minY = max(max(1, cy - radius), int(floor(py + centerDy - halfExtent)));
    const int maxY = min(min(parameters.height - 2, cy + radius),
                         int(ceil(py + centerDy + halfExtent)));

    if (minX <= maxX && minY <= maxY) {
        const int boxW = maxX - minX + 1;
        const int boxH = maxY - minY + 1;
        const int boxCount = boxW * boxH;

        for (int idx = halfIdx; idx < boxCount; idx += 2) {
            const int sampleX = minX + (idx % boxW);
            const int sampleY = minY + (idx / boxW);

            const float dx = (float)sampleX - px;
            const float dy = (float)sampleY - py;
            const float rx = (cosT * dx + sinT * dy) / histogramWidth;
            const float ry = (-sinT * dx + cosT * dy) / histogramWidth;
            const float bx = rx + 1.5f;
            const float by = ry + 1.5f;
            if (!isfinite(bx) || !isfinite(by)) {
                continue;
            }

            const float wx = 1.0f - abs(bx - (float)cellX);
            const float wy = 1.0f - abs(by - (float)cellY);
            if (wx <= 0.0f || wy <= 0.0f) {
                continue;
            }

            const float2 g = siftGradientAt(
                gaussianTextures, sampleX, sampleY, uint(input.scale),
                parameters.width, parameters.height);
            if (!all(isfinite(g)) || g.g <= 0.0f) {
                continue;
            }
            // Use UBC / SiftGPU relative orientation (angle0 - angle) so
            // descriptors match CPU TransformVLFeatToUBCFeatureDescriptors.
            float orientation = input.theta - g.r;
            const float magnitude = g.g;
            while (orientation < 0) {
                orientation += tau;
            }
            while (orientation >= tau) {
                orientation -= tau;
            }

            const float bin = orientation * binsPerRadian;
            if (!isfinite(bin)) {
                continue;
            }

            const float exponentNumerator = rx * rx + ry * ry;
            const float w = exp(-exponentNumerator / exponentDenominator);
            const float value = magnitude * w;
            if (!isfinite(value) || value <= 0.0f) {
                continue;
            }
            const float wxy = wx * wy * value;

            const float binFloor = floor(bin);
            int ba = int(binFloor);
            int bb = int(ceil(bin));
            const float bMax = bin - binFloor;
            const float bMin = 1.0f - bMax;
            if (ba < 0) {
                ba += bins;
            }
            if (ba >= bins) {
                ba -= bins;
            }
            if (bb < 0) {
                bb += bins;
            }
            if (bb >= bins) {
                bb -= bins;
            }
            localBins[ba] += wxy * bMin;
            localBins[bb] += wxy * bMax;
        }
    }

    // Merge the two threads sharing each spatial cell.
    for (int b = 0; b < bins; b++) {
        const float combined =
            localBins[b] + simd_shuffle_xor(localBins[b], 1);
        if (halfIdx == 0) {
            features[cellIdx * bins + b] = combined;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 32 threads normalize 4 elements each in parallel.
    const uint base = tid * 4u;
    float4 v = float4(features[base + 0],
                      features[base + 1],
                      features[base + 2],
                      features[base + 3]);

    if (!simd_all(all(isfinite(v)))) {
        if (tid == 0) {
            device SIFTDescriptorResult & result = results[groupId];
            result.keypoint = input.keypoint;
            result.theta = input.theta;
            result.valid = 0;
        }
        return;
    }

    float mag = simd_sum(dot(v, v));
    if (!isfinite(mag) || !(mag > 0.0f)) {
        if (tid == 0) {
            device SIFTDescriptorResult & result = results[groupId];
            result.keypoint = input.keypoint;
            result.theta = input.theta;
            result.valid = 0;
        }
        return;
    }
    v *= rsqrt(mag);
    v = min(v, 0.2f);

    mag = simd_sum(dot(v, v));
    if (!isfinite(mag) || !(mag > 0.0f)) {
        if (tid == 0) {
            device SIFTDescriptorResult & result = results[groupId];
            result.keypoint = input.keypoint;
            result.theta = input.theta;
            result.valid = 0;
        }
        return;
    }
    v *= rsqrt(mag);

    if (!simd_all(all(isfinite(v)))) {
        if (tid == 0) {
            device SIFTDescriptorResult & result = results[groupId];
            result.keypoint = input.keypoint;
            result.theta = input.theta;
            result.valid = 0;
        }
        return;
    }

    device SIFTDescriptorResult & result = results[groupId];
    result.features[base + 0] = v.x;
    result.features[base + 1] = v.y;
    result.features[base + 2] = v.z;
    result.features[base + 3] = v.w;
    if (tid == 0) {
        result.keypoint = input.keypoint;
        result.theta = input.theta;
        result.valid = 1;
    }
}
