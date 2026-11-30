//
//  siftInterpolate.metal
//  SkyLight
//
//  Created by Luke Van In on 2023/01/07.
//

#include <metal_stdlib>

#include "Common.hpp"

#include "../include/SIFTInterpolate.h"

using namespace metal;

static inline uint2 textureCoord(int x, int y) {
    return uint2(uint(x), uint(y));
}

struct DoGStencil {
    float zzz;
    float pzz;
    float nzz;
    float zpz;
    float znz;
    float zzp;
    float zzn;
    float ppz;
    float nnz;
    float npz;
    float pnz;
    float pzp;
    float nzp;
    float zpp;
    float znp;
    float pzn;
    float nzn;
    float zpn;
    float znn;
};

static inline DoGStencil loadStencil(
    texture2d_array<float, access::read> t [[texture(0)]],
    int x,
    int y,
    int s
) {
    DoGStencil st;
    st.zzz = t.read(textureCoord(x, y), s).r;

    st.pzz = t.read(textureCoord(x + 1, y), s).r;
    st.nzz = t.read(textureCoord(x - 1, y), s).r;
    st.zpz = t.read(textureCoord(x, y + 1), s).r;
    st.znz = t.read(textureCoord(x, y - 1), s).r;
    st.ppz = t.read(textureCoord(x + 1, y + 1), s).r;
    st.nnz = t.read(textureCoord(x - 1, y - 1), s).r;
    st.npz = t.read(textureCoord(x - 1, y + 1), s).r;
    st.pnz = t.read(textureCoord(x + 1, y - 1), s).r;

    st.zzp = t.read(textureCoord(x, y), s + 1).r;
    st.pzp = t.read(textureCoord(x + 1, y), s + 1).r;
    st.nzp = t.read(textureCoord(x - 1, y), s + 1).r;
    st.zpp = t.read(textureCoord(x, y + 1), s + 1).r;
    st.znp = t.read(textureCoord(x, y - 1), s + 1).r;

    st.zzn = t.read(textureCoord(x, y), s - 1).r;
    st.pzn = t.read(textureCoord(x + 1, y), s - 1).r;
    st.nzn = t.read(textureCoord(x - 1, y), s - 1).r;
    st.zpn = t.read(textureCoord(x, y + 1), s - 1).r;
    st.znn = t.read(textureCoord(x, y - 1), s - 1).r;
    return st;
}

static inline float3 derivativesFromStencil(thread const DoGStencil& st) {
    return float3(
        (st.pzz - st.nzz) * 0.5f,
        (st.zpz - st.znz) * 0.5f,
        (st.zzp - st.zzn) * 0.5f
    );
}

static inline float3x3 hessianFromStencil(thread const DoGStencil& st) {
    const float dxx = st.pzz + st.nzz - 2.0f * st.zzz;
    const float dyy = st.zpz + st.znz - 2.0f * st.zzz;
    const float dss = st.zzp + st.zzn - 2.0f * st.zzz;

    const float dxy = (st.ppz - st.npz - st.pnz + st.nnz) * 0.25f;
    const float dxs = (st.pzp - st.nzp - st.pzn + st.nzn) * 0.25f;
    const float dys = (st.zpp - st.znp - st.zpn + st.znn) * 0.25f;

    return float3x3(
        float3(dxx, dxy, dxs),
        float3(dxy, dyy, dys),
        float3(dxs, dys, dss)
    );
}

static inline bool isOnEdgeFromStencil(thread const DoGStencil& st,
                                       float edgeThreshold) {
    // IPOL implementation uses hxx for y axis, and hyy for x axis.
    const float hxx = st.znz + st.zpz - 2.0f * st.zzz;
    const float hyy = st.pzz + st.nzz - 2.0f * st.zzz;
    const float hxy = ((st.ppz - st.npz) - (st.pnz - st.nnz)) * 0.25f;

    const float trace = hxx + hyy;
    const float determinant = (hxx * hyy) - (hxy * hxy);
    if (determinant <= 0.0f) {
        return true;
    }

    const float threshold =
        ((edgeThreshold + 1.0f) * (edgeThreshold + 1.0f)) / edgeThreshold;
    const float curvature = (trace * trace) / determinant;
    return curvature >= threshold;
}

bool outOfBounds(int x, int y, int scale, int width, int height, int scales) {
    // Match SiftGPU: minimal border (just enough for Hessian computation).
    const int border = 1;
    const int minX = border;
    const int maxX = width - border - 1;
    const int minY = border;
    const int maxY = height - border - 1;
    const int minS = 1;
    const int maxS = scales;
    return x < minX || x > maxX || y < minY || y > maxY || scale < minS || scale > maxS;
}


kernel void siftInterpolate(
    device SIFTInterpolateOutputKeypoint * outputKeypoints [[buffer(0)]],
    device SIFTInterpolateInputKeypoint * inputKeypoints [[buffer(1)]],
    constant SIFTInterpolateParameters & parameters [[buffer(2)]],
    texture2d_array<float, access::read> dogTextures [[texture(0)]],
    uint gid [[thread_position_in_grid]]
) {
    SIFTInterpolateInputKeypoint input = inputKeypoints[gid];
    SIFTInterpolateOutputKeypoint output;
    output.converged = 0;
    outputKeypoints[gid] = output;

    const int maxIterations = parameters.maxIterations;
    const float maxOffset = parameters.maxOffset;
    const int width = parameters.width;
    const int height = parameters.height;
    const int scales = parameters.numberOfScales;
    const float delta = parameters.octaveDelta;

    int x = input.x;
    int y = input.y;
    int scale = input.scale;

    if (outOfBounds(x, y, scale, width, height, scales)) {
        return;
    }

    float3 alpha = float3(0);
    DoGStencil stencil;
    float3 dD = float3(0);

    for (int i = 0; i < maxIterations; ++i) {
        stencil = loadStencil(dogTextures, x, y, scale);
        const float3x3 H = hessianFromStencil(stencil);
        float3x3 Hi;
        if (!invertSymmetric(H, Hi)) {
            return;
        }
        dD = derivativesFromStencil(stencil);
        alpha = (-1.0f * Hi) * dD;
        if (!all(isfinite(alpha))) {
            return;
        }

        // Match VLFeat's localization: relocate only in image space. The
        // scale offset remains continuous and is validated after refinement.
        const int dx = (alpha.x > maxOffset && x < width - 2) ? 1 :
                       (alpha.x < -maxOffset && x > 1) ? -1 : 0;
        const int dy = (alpha.y > maxOffset && y < height - 2) ? 1 :
                       (alpha.y < -maxOffset && y > 1) ? -1 : 0;
        if (dx == 0 && dy == 0) {
            break;
        }

        // Do not apply a relocation computed by the final iteration because
        // there is no subsequent Hessian evaluation at the new position.
        if (i + 1 == maxIterations) {
            break;
        }
        x += dx;
        y += dy;
        if (outOfBounds(x, y, scale, width, height, scales)) {
            return;
        }
    }

    // VLFeat accepts a localized offset up to 1.5 samples in all three
    // dimensions, even when the 0.6 relocation loop reaches its limit.
    if (any(abs(alpha) >= 1.5f)) {
        return;
    }
    const float refinedX = (float)x + alpha.x;
    const float refinedY = (float)y + alpha.y;
    const float refinedScale = (float)scale + alpha.z;
    if (refinedX < 0.0f || refinedX > (float)(width - 1) ||
        refinedY < 0.0f || refinedY > (float)(height - 1) ||
        refinedScale < 0.0f || refinedScale > (float)(scales + 2)) {
        return;
    }

    const float value = stencil.zzz + 0.5f * dot(dD, alpha);
    if (!isfinite(value)) {
        return;
    }

    if (abs(value) <= parameters.dogThreshold) {
        return;
    }

    // Discard keypoint with high edge response using the already-loaded slice.
    if (isOnEdgeFromStencil(stencil, parameters.edgeThreshold)) {
        return;
    }

    // Return keypoint
    output.converged = 1;
    output.scale = scale;
    output.subScale = alpha.z;
    output.relativeX = x;
    output.relativeY = y;
    output.absoluteX = ((float)x + alpha.x) * delta;
    output.absoluteY = ((float)y + alpha.y) * delta;
    output.value = value;
    output.alphaX = alpha.x;
    output.alphaY = alpha.y;
    output.alphaZ = alpha.z;
    outputKeypoints[gid] = output;
}
