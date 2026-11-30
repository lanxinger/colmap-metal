// SIFTMatcher.metal - brute-force SIFT descriptor matching.

#include <metal_simdgroup_matrix>
#include <metal_stdlib>

#include "../include/SIFTMatcher.h"

using namespace metal;

constant int kGuidedGeometry [[function_constant(0)]];
constant bool kReverseGuided [[function_constant(1)]];

constant float kSqSiftDescriptorNorm = 512.0f * 512.0f;
constant float kInvSqSiftDescriptorNorm = 1.0f / kSqSiftDescriptorNorm;

static float3 Transform3x3Vector(constant SIFTMatcherParameters& params,
                                 float3 vector) {
  return float3(params.matrix[0] * vector.x + params.matrix[1] * vector.y +
                    params.matrix[2] * vector.z,
                params.matrix[3] * vector.x + params.matrix[4] * vector.y +
                    params.matrix[5] * vector.z,
                params.matrix[6] * vector.x + params.matrix[7] * vector.y +
                    params.matrix[8] * vector.z);
}

static float3 Transform3x3TransposeVector(
    constant SIFTMatcherParameters& params, float3 vector) {
  return float3(params.matrix[0] * vector.x + params.matrix[3] * vector.y +
                    params.matrix[6] * vector.z,
                params.matrix[1] * vector.x + params.matrix[4] * vector.y +
                    params.matrix[7] * vector.z,
                params.matrix[2] * vector.x + params.matrix[5] * vector.y +
                    params.matrix[8] * vector.z);
}

static float3 Transform3x3(constant SIFTMatcherParameters& params,
                           float x,
                           float y) {
  return Transform3x3Vector(params, float3(x, y, 1.0f));
}

static bool RejectByGuidedGeometry(
    constant SIFTMatcherParameters& params,
    const device SIFTMatcherKeypoint* keypoints1,
    const device SIFTMatcherKeypoint* keypoints2,
    const device SIFTMatcherCamRayWithJac* camRays1,
    const device SIFTMatcherCamRayWithJac* camRays2,
    uint idx1,
    uint idx2) {
  if (kGuidedGeometry == SIFT_MATCHER_GUIDED_NONE) {
    return false;
  }

  if (kGuidedGeometry == SIFT_MATCHER_GUIDED_TANGENT_EPIPOLAR) {
    const SIFTMatcherCamRayWithJac camRay1 =
        kReverseGuided ? camRays2[idx2] : camRays1[idx1];
    const SIFTMatcherCamRayWithJac camRay2 =
        kReverseGuided ? camRays1[idx1] : camRays2[idx2];
    const float3 ray1 = float3(camRay1.x, camRay1.y, camRay1.z);
    const float3 ray2 = float3(camRay2.x, camRay2.y, camRay2.z);
    const float3 jacobian1Col0 = float3(camRay1.jacobian_col0_x,
                                       camRay1.jacobian_col0_y,
                                       camRay1.jacobian_col0_z);
    const float3 jacobian1Col1 = float3(camRay1.jacobian_col1_x,
                                       camRay1.jacobian_col1_y,
                                       camRay1.jacobian_col1_z);
    const float3 jacobian2Col0 = float3(camRay2.jacobian_col0_x,
                                       camRay2.jacobian_col0_y,
                                       camRay2.jacobian_col0_z);
    const float3 jacobian2Col1 = float3(camRay2.jacobian_col1_x,
                                       camRay2.jacobian_col1_y,
                                       camRay2.jacobian_col1_z);

    const float3 eRay1 = Transform3x3Vector(params, ray1);
    const float3 etRay2 = Transform3x3TransposeVector(params, ray2);
    const float numerator = dot(ray2, eRay1);
    const float4 pixelGradient =
        float4(dot(jacobian1Col0, etRay2),
               dot(jacobian1Col1, etRay2),
               dot(jacobian2Col0, eRay1),
               dot(jacobian2Col1, eRay1));
    const float denominator = dot(pixelGradient, pixelGradient);
    return !(denominator > 0.0f) ||
           !(numerator * numerator <= params.maxResidual * denominator);
  }

  const SIFTMatcherKeypoint kp1 =
      kReverseGuided ? keypoints2[idx2] : keypoints1[idx1];
  const SIFTMatcherKeypoint kp2 =
      kReverseGuided ? keypoints1[idx1] : keypoints2[idx2];

  if (kGuidedGeometry == SIFT_MATCHER_GUIDED_EPIPOLAR) {
    const float3 p2 = float3(kp2.x, kp2.y, 1.0f);

    const float3 line1 = Transform3x3(params, kp1.x, kp1.y);
    const float3 line2 =
        float3(params.matrix[0] * p2.x + params.matrix[3] * p2.y +
                   params.matrix[6],
               params.matrix[1] * p2.x + params.matrix[4] * p2.y +
                   params.matrix[7],
               params.matrix[2] * p2.x + params.matrix[5] * p2.y +
                   params.matrix[8]);
    const float nom = dot(p2, line1);
    const float denomSq = line1.x * line1.x + line1.y * line1.y +
                          line2.x * line2.x + line2.y * line2.y;
    return !(denomSq > 0.0f) || !(nom * nom <= params.maxResidual * denomSq);
  }

  if (kGuidedGeometry == SIFT_MATCHER_GUIDED_HOMOGRAPHY) {
    const float3 projected = Transform3x3(params, kp1.x, kp1.y);
    if (!(abs(projected.z) > 1e-12f)) {
      return true;
    }
    const float2 reproj = projected.xy / projected.z;
    const float2 delta = reproj - float2(kp2.x, kp2.y);
    return !(dot(delta, delta) <= params.maxResidual);
  }

  return true;
}

static inline void UpdateTop2L2(float score,
                                int index,
                                thread float& bestScore,
                                thread int& bestIdx,
                                thread float& secondBestScore,
                                thread int& secondBestIdx) {
  if (index < 0) {
    return;
  }
  if (score < bestScore ||
      (score == bestScore && (bestIdx < 0 || index < bestIdx))) {
    if (bestIdx != index) {
      secondBestIdx = bestIdx;
      secondBestScore = bestScore;
    }
    bestIdx = index;
    bestScore = score;
  } else if (index != bestIdx &&
             (score < secondBestScore ||
              (score == secondBestScore &&
               (secondBestIdx < 0 || index < secondBestIdx)))) {
    secondBestIdx = index;
    secondBestScore = score;
  }
}

static inline void UpdateTop2Dot(float score,
                                 int index,
                                 thread float& bestScore,
                                 thread int& bestIdx,
                                 thread float& secondBestScore,
                                 thread int& secondBestIdx) {
  if (index < 0) {
    return;
  }
  if (score > bestScore ||
      (score == bestScore && (bestIdx < 0 || index < bestIdx))) {
    if (bestIdx != index) {
      secondBestIdx = bestIdx;
      secondBestScore = bestScore;
    }
    bestIdx = index;
    bestScore = score;
  } else if (index != bestIdx &&
             (score > secondBestScore ||
              (score == secondBestScore &&
               (secondBestIdx < 0 || index < secondBestIdx)))) {
    secondBestIdx = index;
    secondBestScore = score;
  }
}

static bool AcceptDotProductMatch(float bestScore,
                                  float secondBestScore,
                                  constant SIFTMatcherParameters& params) {
  const float bestDist =
      acos(min(bestScore * kInvSqSiftDescriptorNorm, 1.0f));
  if (bestDist > params.maxDistance) {
    return false;
  }

  const float secondBestDist =
      acos(min(secondBestScore * kInvSqSiftDescriptorNorm, 1.0f));
  return bestDist < params.maxRatio * secondBestDist;
}

kernel void siftMatchBest(
    const device uchar* descriptors1 [[buffer(0)]],
    const device uchar* descriptors2 [[buffer(1)]],
    const device SIFTMatcherKeypoint* keypoints1 [[buffer(2)]],
    const device SIFTMatcherKeypoint* keypoints2 [[buffer(3)]],
    constant SIFTMatcherParameters& params [[buffer(4)]],
    device SIFTMatcherResult* results [[buffer(5)]],
    const device SIFTMatcherCamRayWithJac* camRays1 [[buffer(6)]],
    const device SIFTMatcherCamRayWithJac* camRays2 [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threadsPerThreadgroup [[threads_per_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint numSimdGroups [[simdgroups_per_threadgroup]]) {
  // Guided L2 matching: specialize geometry mode via function constants and
  // reduce per-thread top-2 pairs across SIMD groups.
  const uint block = SIFT_MATCHER_DOT_BLOCK;
  const uint vecPerDesc = SIFT_MATCHER_DESCRIPTOR_DIM / 4;
  const uint rowBase = gid * block;
  if (rowBase >= params.numDescriptors1) {
    return;
  }
  const uint rowCount = min(block, params.numDescriptors1 - rowBase);

  threadgroup float sgBestScores[8];
  threadgroup float sgSecondBestScores[8];
  threadgroup int sgBestIndices[8];
  threadgroup int sgSecondBestIndices[8];
  threadgroup uchar4 descriptorBlock[SIFT_MATCHER_DOT_BLOCK]
                                    [SIFT_MATCHER_DESCRIPTOR_DIM / 4];

  for (uint k = tid; k < block * vecPerDesc; k += threadsPerThreadgroup) {
    const uint row = k / vecPerDesc;
    const uint vec = k % vecPerDesc;
    uchar4 value = uchar4(0);
    if (row < rowCount) {
      value = ((const device uchar4*)(
          descriptors1 + (rowBase + row) * SIFT_MATCHER_DESCRIPTOR_DIM))[vec];
    }
    descriptorBlock[row][vec] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float localBestScore[SIFT_MATCHER_DOT_BLOCK];
  float localSecondBestScore[SIFT_MATCHER_DOT_BLOCK];
  int localBestIdx[SIFT_MATCHER_DOT_BLOCK];
  int localSecondBestIdx[SIFT_MATCHER_DOT_BLOCK];
  for (uint b = 0; b < block; ++b) {
    localBestScore[b] = FLT_MAX;
    localSecondBestScore[b] = FLT_MAX;
    localBestIdx[b] = -1;
    localSecondBestIdx[b] = -1;
  }

  for (uint idx2 = tid; idx2 < params.numDescriptors2;
       idx2 += threadsPerThreadgroup) {
    const device uchar4* desc2 = (const device uchar4*)(
        descriptors2 + idx2 * SIFT_MATCHER_DESCRIPTOR_DIM);
    for (uint b = 0; b < rowCount; ++b) {
      if (RejectByGuidedGeometry(
              params,
              keypoints1,
              keypoints2,
              camRays1,
              camRays2,
              rowBase + b,
              idx2)) {
        continue;
      }

      int4 acc = int4(0);
      for (uint k = 0; k < vecPerDesc; ++k) {
        const int4 diff = int4(descriptorBlock[b][k]) - int4(desc2[k]);
        acc += diff * diff;
      }
      const float scoref = float(acc.x + acc.y + acc.z + acc.w);
      UpdateTop2L2(scoref,
                   int(idx2),
                   localBestScore[b],
                   localBestIdx[b],
                   localSecondBestScore[b],
                   localSecondBestIdx[b]);
    }
  }

  for (uint b = 0; b < rowCount; ++b) {
    float bScore = localBestScore[b];
    float sbScore = localSecondBestScore[b];
    int bIdx = localBestIdx[b];
    int sbIdx = localSecondBestIdx[b];

    for (ushort offset = 16; offset >= 1; offset >>= 1) {
      const float oBest = simd_shuffle_down(bScore, offset);
      const int oBestIdx = simd_shuffle_down(bIdx, offset);
      const float oSecond = simd_shuffle_down(sbScore, offset);
      const int oSecondIdx = simd_shuffle_down(sbIdx, offset);
      UpdateTop2L2(oBest, oBestIdx, bScore, bIdx, sbScore, sbIdx);
      UpdateTop2L2(oSecond, oSecondIdx, bScore, bIdx, sbScore, sbIdx);
    }

    if (simdLane == 0 && simdGroupId < 8) {
      sgBestScores[simdGroupId] = bScore;
      sgSecondBestScores[simdGroupId] = sbScore;
      sgBestIndices[simdGroupId] = bIdx;
      sgSecondBestIndices[simdGroupId] = sbIdx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdGroupId == 0) {
      float fBest = (tid < numSimdGroups && tid < 8) ? sgBestScores[tid] : FLT_MAX;
      float fSecond =
          (tid < numSimdGroups && tid < 8) ? sgSecondBestScores[tid] : FLT_MAX;
      int fBestIdx = (tid < numSimdGroups && tid < 8) ? sgBestIndices[tid] : -1;
      int fSecondIdx =
          (tid < numSimdGroups && tid < 8) ? sgSecondBestIndices[tid] : -1;

      for (ushort offset = 4; offset >= 1; offset >>= 1) {
        const float oBest = simd_shuffle_down(fBest, offset);
        const int oBestIdx = simd_shuffle_down(fBestIdx, offset);
        const float oSecond = simd_shuffle_down(fSecond, offset);
        const int oSecondIdx = simd_shuffle_down(fSecondIdx, offset);
        UpdateTop2L2(oBest, oBestIdx, fBest, fBestIdx, fSecond, fSecondIdx);
        UpdateTop2L2(oSecond, oSecondIdx, fBest, fBestIdx, fSecond, fSecondIdx);
      }

      if (tid == 0) {
        if (params.numDescriptors2 >= 2 && fSecondIdx < 0) {
          fSecond = kSqSiftDescriptorNorm;
        }
        const bool accepted = fBestIdx >= 0 &&
                              fBest <= params.maxL2Distance &&
                              fBest < params.maxRatioSquared * fSecond;
        results[rowBase + b].index = accepted ? fBestIdx : -1;
        results[rowBase + b].bestScore = fBest;
        results[rowBase + b].secondBestScore = fSecond;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void siftMatchBestDotSimdgroup(
    const device uchar* descriptors1 [[buffer(0)]],
    const device uchar* descriptors2 [[buffer(1)]],
    constant SIFTMatcherParameters& params [[buffer(4)]],
    device SIFTMatcherResult* results [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]]) {
  // 128 threads (4 SIMD groups): processes 32 query descriptors across tiles of
  // 32 candidate descriptors using simdgroup_float8x8 matrix multiply-accumulate.
  constexpr uint kTile = 32;
  constexpr uint kVecPerDesc = SIFT_MATCHER_DESCRIPTOR_DIM / 4;
  const uint rowBase = gid * kTile;
  if (rowBase >= params.numDescriptors1) {
    return;
  }
  const uint rowCount = min(kTile, params.numDescriptors1 - rowBase);

  threadgroup half A_tile[32][128];
  threadgroup half B_tile[32][128];
  threadgroup float C_tile[32][32];

  for (uint k = tid; k < kTile * kVecPerDesc; k += 128u) {
    const uint row = k >> 5;
    const uint vec = k & 31u;
    uchar4 val = uchar4(0);
    if (row < rowCount) {
      val = ((const device uchar4*)(
          descriptors1 + (rowBase + row) * SIFT_MATCHER_DESCRIPTOR_DIM))[vec];
    }
    const uint col = vec * 4u;
    A_tile[row][col + 0] = half(val.x);
    A_tile[row][col + 1] = half(val.y);
    A_tile[row][col + 2] = half(val.z);
    A_tile[row][col + 3] = half(val.w);
  }

  float bestScore = 0.0f;
  float secondBestScore = 0.0f;
  int bestIdx = -1;
  int secondBestIdx = -1;

  const uint myRow = tid >> 2;
  const uint mySub = tid & 3u;
  const uint sgr = (simdGroupId >> 1) * 16u;
  const uint sgc = (simdGroupId & 1u) * 16u;

  for (uint colBase = 0; colBase < params.numDescriptors2; colBase += kTile) {
    const uint colCount = min(kTile, params.numDescriptors2 - colBase);
    for (uint k = tid; k < kTile * kVecPerDesc; k += 128u) {
      const uint col = k >> 5;
      const uint vec = k & 31u;
      uchar4 val = uchar4(0);
      if (col < colCount) {
        val = ((const device uchar4*)(
            descriptors2 + (colBase + col) * SIFT_MATCHER_DESCRIPTOR_DIM))[vec];
      }
      const uint d = vec * 4u;
      B_tile[col][d + 0] = half(val.x);
      B_tile[col][d + 1] = half(val.y);
      B_tile[col][d + 2] = half(val.z);
      B_tile[col][d + 3] = half(val.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < SIFT_MATCHER_DESCRIPTOR_DIM; k += 8u) {
      simdgroup_half8x8 a0;
      simdgroup_half8x8 a1;
      simdgroup_half8x8 b0;
      simdgroup_half8x8 b1;
      simdgroup_load(a0, &A_tile[sgr + 0][k], SIFT_MATCHER_DESCRIPTOR_DIM);
      simdgroup_load(a1, &A_tile[sgr + 8][k], SIFT_MATCHER_DESCRIPTOR_DIM);
      simdgroup_load(b0,
                     &B_tile[sgc + 0][k],
                     SIFT_MATCHER_DESCRIPTOR_DIM,
                     ulong2(0, 0),
                     true);
      simdgroup_load(b1,
                     &B_tile[sgc + 8][k],
                     SIFT_MATCHER_DESCRIPTOR_DIM,
                     ulong2(0, 0),
                     true);
      simdgroup_multiply_accumulate(c00, a0, b0, c00);
      simdgroup_multiply_accumulate(c01, a0, b1, c01);
      simdgroup_multiply_accumulate(c10, a1, b0, c10);
      simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }

    simdgroup_store(c00, &C_tile[sgr + 0][sgc + 0], kTile);
    simdgroup_store(c01, &C_tile[sgr + 0][sgc + 8], kTile);
    simdgroup_store(c10, &C_tile[sgr + 8][sgc + 0], kTile);
    simdgroup_store(c11, &C_tile[sgr + 8][sgc + 8], kTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (myRow < rowCount) {
      const uint tileColBase = mySub * 8u;
      for (uint j = 0; j < 8u; ++j) {
        const uint colIdx = colBase + tileColBase + j;
        if (colIdx < params.numDescriptors2) {
          UpdateTop2Dot(C_tile[myRow][tileColBase + j],
                        int(colIdx),
                        bestScore,
                        bestIdx,
                        secondBestScore,
                        secondBestIdx);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Reduce the 4 adjacent lanes per query row within the same SIMD group.
  for (ushort offset = 2; offset >= 1; offset >>= 1) {
    const float oBest = simd_shuffle_down(bestScore, offset);
    const int oBestIdx = simd_shuffle_down(bestIdx, offset);
    const float oSecond = simd_shuffle_down(secondBestScore, offset);
    const int oSecondIdx = simd_shuffle_down(secondBestIdx, offset);
    UpdateTop2Dot(oBest, oBestIdx, bestScore, bestIdx, secondBestScore, secondBestIdx);
    UpdateTop2Dot(
        oSecond, oSecondIdx, bestScore, bestIdx, secondBestScore, secondBestIdx);
  }

  if (mySub == 0 && myRow < rowCount) {
    bool accepted = bestIdx >= 0;
    if (accepted) {
      accepted = AcceptDotProductMatch(bestScore, secondBestScore, params);
    }
    results[rowBase + myRow].index = accepted ? bestIdx : -1;
    results[rowBase + myRow].bestScore = bestScore;
    results[rowBase + myRow].secondBestScore = secondBestScore;
  }
}

kernel void siftMatchBestDotParallel(
    const device uchar* descriptors1 [[buffer(0)]],
    const device uchar* descriptors2 [[buffer(1)]],
    const device SIFTMatcherKeypoint* keypoints1 [[buffer(2)]],
    const device SIFTMatcherKeypoint* keypoints2 [[buffer(3)]],
    constant SIFTMatcherParameters& params [[buffer(4)]],
    device SIFTMatcherResult* results [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threadsPerThreadgroup [[threads_per_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint numSimdGroups [[simdgroups_per_threadgroup]]) {
  (void)keypoints1;
  (void)keypoints2;

  const uint block = SIFT_MATCHER_DOT_BLOCK;
  const uint vecPerDesc = SIFT_MATCHER_DESCRIPTOR_DIM / 4;
  const uint rowBase = gid * block;
  if (rowBase >= params.numDescriptors1) {
    return;
  }
  const uint rowCount = min(block, params.numDescriptors1 - rowBase);

  threadgroup float sgBestScores[8];
  threadgroup float sgSecondBestScores[8];
  threadgroup int sgBestIndices[8];
  threadgroup int sgSecondBestIndices[8];
  threadgroup uchar4 descriptorBlock[SIFT_MATCHER_DOT_BLOCK]
                                    [SIFT_MATCHER_DESCRIPTOR_DIM / 4];

  for (uint k = tid; k < block * vecPerDesc; k += threadsPerThreadgroup) {
    const uint row = k / vecPerDesc;
    const uint vec = k % vecPerDesc;
    uchar4 value = uchar4(0);
    if (row < rowCount) {
      value = ((const device uchar4*)(
          descriptors1 + (rowBase + row) * SIFT_MATCHER_DESCRIPTOR_DIM))[vec];
    }
    descriptorBlock[row][vec] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float localBestScore[SIFT_MATCHER_DOT_BLOCK];
  float localSecondBestScore[SIFT_MATCHER_DOT_BLOCK];
  int localBestIdx[SIFT_MATCHER_DOT_BLOCK];
  int localSecondBestIdx[SIFT_MATCHER_DOT_BLOCK];
  for (uint b = 0; b < block; ++b) {
    localBestScore[b] = 0.0f;
    localSecondBestScore[b] = 0.0f;
    localBestIdx[b] = -1;
    localSecondBestIdx[b] = -1;
  }

  for (uint idx2 = tid; idx2 < params.numDescriptors2;
       idx2 += threadsPerThreadgroup) {
    const device uchar4* desc2 = (const device uchar4*)(
        descriptors2 + idx2 * SIFT_MATCHER_DESCRIPTOR_DIM);
    int4 acc[SIFT_MATCHER_DOT_BLOCK];
    for (uint b = 0; b < block; ++b) {
      acc[b] = int4(0);
    }
    for (uint k = 0; k < vecPerDesc; ++k) {
      const int4 c2 = int4(desc2[k]);
      for (uint b = 0; b < block; ++b) {
        acc[b] += int4(descriptorBlock[b][k]) * c2;
      }
    }
    for (uint b = 0; b < block; ++b) {
      const float scoref = float(acc[b].x + acc[b].y + acc[b].z + acc[b].w);
      UpdateTop2Dot(scoref,
                    int(idx2),
                    localBestScore[b],
                    localBestIdx[b],
                    localSecondBestScore[b],
                    localSecondBestIdx[b]);
    }
  }

  for (uint b = 0; b < rowCount; ++b) {
    float bScore = localBestScore[b];
    float sbScore = localSecondBestScore[b];
    int bIdx = localBestIdx[b];
    int sbIdx = localSecondBestIdx[b];

    for (ushort offset = 16; offset >= 1; offset >>= 1) {
      const float oBest = simd_shuffle_down(bScore, offset);
      const int oBestIdx = simd_shuffle_down(bIdx, offset);
      const float oSecond = simd_shuffle_down(sbScore, offset);
      const int oSecondIdx = simd_shuffle_down(sbIdx, offset);
      UpdateTop2Dot(oBest, oBestIdx, bScore, bIdx, sbScore, sbIdx);
      UpdateTop2Dot(oSecond, oSecondIdx, bScore, bIdx, sbScore, sbIdx);
    }

    if (simdLane == 0 && simdGroupId < 8) {
      sgBestScores[simdGroupId] = bScore;
      sgSecondBestScores[simdGroupId] = sbScore;
      sgBestIndices[simdGroupId] = bIdx;
      sgSecondBestIndices[simdGroupId] = sbIdx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdGroupId == 0) {
      float fBest = (tid < numSimdGroups && tid < 8) ? sgBestScores[tid] : 0.0f;
      float fSecond =
          (tid < numSimdGroups && tid < 8) ? sgSecondBestScores[tid] : 0.0f;
      int fBestIdx = (tid < numSimdGroups && tid < 8) ? sgBestIndices[tid] : -1;
      int fSecondIdx =
          (tid < numSimdGroups && tid < 8) ? sgSecondBestIndices[tid] : -1;

      for (ushort offset = 4; offset >= 1; offset >>= 1) {
        const float oBest = simd_shuffle_down(fBest, offset);
        const int oBestIdx = simd_shuffle_down(fBestIdx, offset);
        const float oSecond = simd_shuffle_down(fSecond, offset);
        const int oSecondIdx = simd_shuffle_down(fSecondIdx, offset);
        UpdateTop2Dot(oBest, oBestIdx, fBest, fBestIdx, fSecond, fSecondIdx);
        UpdateTop2Dot(oSecond, oSecondIdx, fBest, fBestIdx, fSecond, fSecondIdx);
      }

      if (tid == 0) {
        bool accepted = fBestIdx >= 0;
        if (accepted) {
          accepted = AcceptDotProductMatch(fBest, fSecond, params);
        }
        results[rowBase + b].index = accepted ? fBestIdx : -1;
        results[rowBase + b].bestScore = fBest;
        results[rowBase + b].secondBestScore = fSecond;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
