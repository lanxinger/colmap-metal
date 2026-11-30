// SiftMetal.mm - Metal-accelerated SIFT feature extraction.
// Objective-C++ port of SIFTMetal Swift library by Luke Van In.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include "SiftMetal.h"

// Shared C headers for Metal shader parameter structs.
#include "include/ConvolutionSeries.h"
#include "include/NearestNeighbor.h"
#include "include/SeedStage.h"
#include "include/SIFTDescriptor.h"
#include "include/SIFTExtrema.h"
#include "include/SIFTInterpolate.h"
#include "include/SIFTMatcher.h"
#include "include/SIFTOrientation.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

// Path to compiled metallib is set by CMake and embedded here.
#ifndef SIFT_METAL_METALLIB_PATH
#define SIFT_METAL_METALLIB_PATH ""
#endif

namespace sift_metal {

static constexpr int kMinExtremaCapacity = 65536;
static constexpr int kMinKeypointCapacity = 4096;
static constexpr int kMinDescriptorCapacity = 8192;

// ---------------------------------------------------------------------------
// Helper: compute 1D Gaussian kernel weights.
// ---------------------------------------------------------------------------
static std::vector<float> GaussianWeights(float sigma) {
  int radius = static_cast<int>(std::ceil(4.0f * sigma));
  int size = radius * 2 + 1;
  std::vector<float> weights(size);
  float sum = 0.0f;
  float ss = sigma * sigma;
  for (int k = -radius; k <= radius; ++k) {
    float w = std::exp(-0.5f * (float(k * k) / ss));
    weights[k + radius] = w;
    sum += w;
  }
  for (auto& w : weights) w /= sum;
  return weights;
}

// ---------------------------------------------------------------------------
// Octave: manages textures and pipelines for one octave of the pyramid.
// ---------------------------------------------------------------------------
struct Octave {
  int o = 0;                 // octave index
  float delta = 0.0f;        // sampling distance
  // Logical dimensions of the current image at this octave. Textures are
  // reused while the current image fits within the bounded pixel capacity.
  int width = 0, height = 0;
  int num_scales = 0;        // scales per octave (typically 3)
  std::vector<float> sigmas;  // sigma values for each gaussian

  id<MTLTexture> gaussianTextures = nil;   // 2DArray [num_scales+3]
  id<MTLTexture> differenceTextures = nil; // 2DArray [num_scales+2]
  id<MTLBuffer> downscaleParamsBuffer = nil;

  // Buffers for extrema detection
  id<MTLBuffer> extremaOutputBuffer = nil;
  id<MTLBuffer> extremaIndexBuffer = nil;
  id<MTLBuffer> extremaParamsBuffer = nil;

  // Buffers for interpolation
  id<MTLBuffer> interpolateOutputBuffer = nil;
  id<MTLBuffer> interpolateParamsBuffer = nil;

  // Buffers for orientation
  id<MTLBuffer> orientationInputBuffer = nil;
  id<MTLBuffer> orientationOutputBuffer = nil;
  id<MTLBuffer> orientationParamsBuffer = nil;

  // Buffers for descriptors
  id<MTLBuffer> descriptorInputBuffer = nil;
  id<MTLBuffer> descriptorOutputBuffer = nil;
  id<MTLBuffer> descriptorParamsBuffer = nil;

  // Convolution kernel weights buffers for Gaussian series blur
  struct ConvPair {
    id<MTLBuffer> paramsX = nil;
    id<MTLBuffer> paramsY = nil;
  };
  std::vector<ConvPair> convPairs;
  id<MTLTexture> convWorkTexture = nil; // private storage 2DArray[1]
};

struct DetectedKeypoint {
  Keypoint keypoint;
  int scale = 0;
  float sub_scale = 0.0f;
};

static bool OctaveResourcesReady(const Octave& oct) {
  if (!oct.gaussianTextures || !oct.differenceTextures ||
      !oct.downscaleParamsBuffer || !oct.convWorkTexture ||
      !oct.extremaOutputBuffer || !oct.extremaIndexBuffer ||
      !oct.extremaParamsBuffer ||
      !oct.interpolateOutputBuffer || !oct.interpolateParamsBuffer ||
      !oct.orientationInputBuffer || !oct.orientationOutputBuffer ||
      !oct.orientationParamsBuffer || !oct.descriptorInputBuffer ||
      !oct.descriptorOutputBuffer || !oct.descriptorParamsBuffer) {
    return false;
  }
  for (const auto& pair : oct.convPairs) {
    if (!pair.paramsX || !pair.paramsY) {
      return false;
    }
  }
  return true;
}

static bool OctavesResourcesReady(const std::vector<Octave>& octaves) {
  for (const auto& oct : octaves) {
    if (!OctaveResourcesReady(oct)) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// SiftMetalExtractorImpl
// ---------------------------------------------------------------------------
class SiftMetalExtractorImpl {
 public:
  bool Init(const Options& opts, int initial_w, int initial_h,
            const std::string& metallib_path);
  bool Extract(const uint8_t* data, int w, int h, ExtractResult* result);

 private:
  void SetupOctaves(int w, int h);
  void ResetSizeDependentResources();
  // Updates logical dimensions and shader parameters for a new image size
  // without reallocating textures. Requires w <= alloc_w_ and h <= alloc_h_.
  void ConfigureForSize(int w, int h);
  void SetupOctave(Octave& oct, int o, float delta, int w, int h,
                   int num_scales, const std::vector<float>& sigmas);

  // Pipeline encoding helpers. All dispatches of a phase share one compute
  // encoder; the encoder's serial dispatch type orders dependent dispatches.
  void EncodeSeedTexture(id<MTLComputeCommandEncoder> enc,
                         id<MTLTexture> outputTexture);
  // inputTexture is the previous octave's Gaussian array, or nil when the
  // caller has already populated this octave's Gaussian slice 0.
  void EncodeOctave(id<MTLComputeCommandEncoder> enc, Octave& oct,
                    id<MTLTexture> inputTexture);
  void EncodeGaussianSeries(id<MTLComputeCommandEncoder> enc, Octave& oct);
  void EncodeDifferences(id<MTLComputeCommandEncoder> enc, Octave& oct);
  void EncodeExtrema(id<MTLComputeCommandEncoder> enc, Octave& oct);

  // Per-octave extraction. Each stage encodes its GPU work for all octaves
  // into one shared command buffer, so Extract synchronizes with the GPU
  // once per stage instead of once per octave and stage.
  int ReadExtremaCount(Octave& oct);
  void EncodeInterpolateKeypoints(id<MTLComputeCommandEncoder> enc,
                                  Octave& oct, int extrema_count);
  void ReadInterpolatedKeypoints(Octave& oct, int extrema_count,
                                 std::vector<DetectedKeypoint>* keypoints);
  int PrepareOrientationInputs(Octave& oct,
                               const std::vector<DetectedKeypoint>& keypoints);
  void EncodeOrientations(id<MTLComputeCommandEncoder> enc, Octave& oct,
                          int count);
  void ReadOrientations(Octave& oct, int count,
                        const std::vector<DetectedKeypoint>& keypoints,
                        std::vector<std::pair<int, float>>* oriented);
  int PrepareDescriptorInputs(
      Octave& oct, const std::vector<DetectedKeypoint>& keypoints,
      const std::vector<std::pair<int, float>>& oriented);
  void EncodeDescriptors(id<MTLComputeCommandEncoder> enc, Octave& oct,
                         int count);
  void ReadDescriptors(Octave& oct, int count,
                       const std::vector<DetectedKeypoint>& keypoints,
                       const std::vector<std::pair<int, float>>& oriented,
                       ExtractResult* result);

  // Metal objects
  id<MTLDevice> device_;
  id<MTLCommandQueue> commandQueue_;
  id<MTLLibrary> library_;

  // Compute pipelines
  id<MTLComputePipelineState> bilinearUpScalePipeline_;
  id<MTLComputePipelineState> nearestNeighborDownScalePipeline_;
  id<MTLComputePipelineState> convolutionXPipeline_;
  id<MTLComputePipelineState> convolutionYPipeline_;
  id<MTLComputePipelineState> convolutionSeriesXPipeline_;
  id<MTLComputePipelineState> convolutionSeriesYPipeline_;
  id<MTLComputePipelineState> subtractPipeline_;
  id<MTLComputePipelineState> siftExtremaListPipeline_;
  id<MTLComputePipelineState> siftInterpolatePipeline_;
  id<MTLComputePipelineState> siftOrientationPipeline_;
  id<MTLComputePipelineState> siftDescriptorsPipeline_;

  // Seed textures
  id<MTLTexture> luminosityTexture_;  // R8Unorm, input size
  id<MTLTexture> scaledTexture_;       // R32Float, seed size (2x)
  id<MTLTexture> seedConvWorkTexture_; // R32Float, seed size, private

  // Seed-stage parameter buffers
  id<MTLBuffer> seedConvWeightsBuffer_;
  id<MTLBuffer> seedConvParamsBuffer_;
  id<MTLBuffer> bilinearParamsBuffer_;
  int seed_conv_weight_count_ = 0;

  // Octaves
  std::vector<Octave> octaves_;

  // Options
  Options options_;
  int extrema_capacity_ = kMinExtremaCapacity;
  int keypoint_capacity_ = kMinKeypointCapacity;
  int descriptor_capacity_ = kMinDescriptorCapacity;
  float sigma_min_ = 0.8f;
  float delta_min_ = 0.5f;
  float sigma_input_ = 0.5f;
  int input_w_ = 0, input_h_ = 0;
  int seed_w_ = 0, seed_h_ = 0;
  // Allocated (physical) texture dimensions; logical sizes never exceed them.
  int alloc_w_ = 0, alloc_h_ = 0;
  // Octaves in use for the current image size; octaves_ holds the physical
  // maximum.
  size_t num_active_octaves_ = 0;
};

// ---------------------------------------------------------------------------
// Pipeline creation helper
// ---------------------------------------------------------------------------
static id<MTLComputePipelineState> MakePipeline(id<MTLDevice> device,
                                                 id<MTLLibrary> library,
                                                 const char* name) {
  NSString* nsName = [NSString stringWithUTF8String:name];
  id<MTLFunction> func = [library newFunctionWithName:nsName];
  if (!func) {
    NSLog(@"SiftMetal: Failed to find function '%s'", name);
    return nil;
  }
  NSError* error = nil;
  id<MTLComputePipelineState> ps =
      [device newComputePipelineStateWithFunction:func error:&error];
  if (error) {
    NSLog(@"SiftMetal: Pipeline creation error for '%s': %@", name, error);
  }
  return ps;
}

static id<MTLTexture> MakeTexture2D(id<MTLDevice> device, int w, int h,
                                     MTLPixelFormat fmt,
                                     MTLStorageMode storage) {
  MTLTextureDescriptor* desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                        width:w
                                                       height:h
                                                    mipmapped:NO];
  desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  desc.storageMode = storage;
  return [device newTextureWithDescriptor:desc];
}

static id<MTLTexture> MakeTexture2DArray(id<MTLDevice> device, int w, int h,
                                          int arrayLen, MTLPixelFormat fmt,
                                          MTLStorageMode storage) {
  MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
  desc.textureType = MTLTextureType2DArray;
  desc.pixelFormat = fmt;
  desc.width = w;
  desc.height = h;
  desc.arrayLength = arrayLen;
  desc.mipmapLevelCount = 1;
  desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  desc.storageMode = storage;
  return [device newTextureWithDescriptor:desc];
}

static bool CommitAndWait(id<MTLCommandBuffer> commandBuffer,
                          NSString* label) {
  if (!commandBuffer) {
    NSLog(@"SiftMetal: Failed to create command buffer for %@", label);
    return false;
  }
  [commandBuffer commit];
  [commandBuffer waitUntilCompleted];
  if (commandBuffer.error) {
    NSLog(@"SiftMetal: %@ command buffer failed: %@",
          label,
          commandBuffer.error);
    return false;
  }
  return true;
}

// Content hash for the descriptor buffer cache. This runs over both full
// descriptor sets on every Match call to detect in-place mutation, so it is
// hot during exhaustive matching; mix 8-byte chunks (splitmix64-style)
// instead of hashing byte-wise.
static uint64_t HashDescriptorBytes(const uint8_t* bytes, size_t size) {
  uint64_t hash = 0x9E3779B97F4A7C15ull ^ size;
  size_t i = 0;
  for (; i + 8 <= size; i += 8) {
    uint64_t chunk;
    std::memcpy(&chunk, bytes + i, 8);
    chunk *= 0xBF58476D1CE4E5B9ull;
    chunk ^= chunk >> 31;
    hash = (hash ^ chunk) * 0x94D049BB133111EBull;
  }
  if (i < size) {
    uint64_t tail = 0;
    std::memcpy(&tail, bytes + i, size - i);
    tail *= 0xBF58476D1CE4E5B9ull;
    tail ^= tail >> 31;
    hash = (hash ^ tail) * 0x94D049BB133111EBull;
  }
  hash ^= hash >> 32;
  hash *= 0xD6E8FEB86659FD93ull;
  hash ^= hash >> 32;
  return hash;
}

static id<MTLLibrary> LoadMetalLibrary(id<MTLDevice> device,
                                      const std::string& metallib_path);

// ---------------------------------------------------------------------------
// SiftMetalMatcherImpl
// ---------------------------------------------------------------------------
class SiftMetalMatcherImpl {
 public:
  bool Init(const std::string& metallib_path,
            size_t descriptor_cache_max_bytes);
  bool Match(const uint8_t* descriptors1, int num_descriptors1,
             const void* keypoints1, const uint8_t* descriptors2,
             int num_descriptors2, const void* keypoints2,
             const MatchOptions& options,
             MatchGuidedGeometry guided_geometry,
             size_t keypoint_stride, const float matrix[9], float max_residual,
             std::vector<MatchResult>* matches,
             uint64_t cache_key1, uint64_t cache_key2);

 private:
  // Encodes one matching direction into the shared command buffer, using
  // per-direction params/results buffers so forward and cross-check reverse
  // passes can run in a single commit.
  bool EncodeOneWay(id<MTLComputeCommandEncoder> encoder,
                    id<MTLBuffer> descriptors1Buffer, int num_descriptors1,
                    id<MTLBuffer> keypoints1Buffer,
                    id<MTLBuffer> descriptors2Buffer, int num_descriptors2,
                    id<MTLBuffer> keypoints2Buffer,
                    const MatchOptions& options,
                    MatchGuidedGeometry guided_geometry,
                    const float matrix[9], float max_residual,
                    bool reverse_guided, int direction);

  id<MTLBuffer> GetDescriptorBuffer(const uint8_t* descriptors,
                                    int num_descriptors,
                                    uint64_t cache_key);
  id<MTLBuffer> GetKeypointBuffer(bool first_buffer,
                                  const void* keypoints,
                                  int num_keypoints,
                                  size_t keypoint_stride);
  void EvictDescriptorBuffers();

  struct DescriptorBufferCacheEntry {
    uint64_t cache_key = 0;
    const uint8_t* descriptors = nullptr;
    int num_descriptors = 0;
    size_t byte_size = 0;
    uint64_t content_hash = 0;
    uint64_t last_used = 0;
    id<MTLBuffer> buffer = nil;
  };

  id<MTLDevice> device_;
  id<MTLCommandQueue> commandQueue_;
  id<MTLLibrary> library_;
  id<MTLComputePipelineState> siftMatchBestPipelines_[3][2];
  id<MTLComputePipelineState> siftMatchBestDotSimdgroupPipeline_;
  id<MTLComputePipelineState> siftMatchBestDotParallelPipeline_;
  id<MTLBuffer> dummyKeypointBuffer_;
  struct DirectionResources {
    id<MTLBuffer> paramsBuffer = nil;
    id<MTLBuffer> resultsBuffer = nil;
    size_t resultsCapacity = 0;
  };
  DirectionResources directions_[2];
  id<MTLBuffer> keypoints1Buffer_;
  id<MTLBuffer> keypoints2Buffer_;
  size_t keypoints1BufferCapacity_ = 0;
  size_t keypoints2BufferCapacity_ = 0;
  std::vector<SIFTMatcherResult> matches_1to2_;
  std::vector<SIFTMatcherResult> matches_2to1_;
  std::vector<DescriptorBufferCacheEntry> descriptor_buffer_cache_;
  size_t descriptor_buffer_cache_bytes_ = 0;
  size_t descriptor_buffer_cache_max_bytes_ = 0;
  uint64_t descriptor_buffer_cache_tick_ = 0;
};

static id<MTLComputePipelineState> MakeSpecializedMatchPipeline(
    id<MTLDevice> device,
    id<MTLLibrary> library,
    int32_t guided_geometry,
    bool reverse_guided) {
  MTLFunctionConstantValues* constants =
      [[MTLFunctionConstantValues alloc] init];
  [constants setConstantValue:&guided_geometry type:MTLDataTypeInt atIndex:0];
  [constants setConstantValue:&reverse_guided type:MTLDataTypeBool atIndex:1];
  NSError* error = nil;
  id<MTLFunction> func = [library newFunctionWithName:@"siftMatchBest"
                                       constantValues:constants
                                                error:&error];
  if (!func) {
    NSLog(@"SiftMetal: Failed to specialize siftMatchBest: %@", error);
    return nil;
  }
  id<MTLComputePipelineState> ps =
      [device newComputePipelineStateWithFunction:func error:&error];
  if (error) {
    NSLog(@"SiftMetal: Pipeline creation error for siftMatchBest: %@", error);
  }
  return ps;
}

bool SiftMetalMatcherImpl::Init(const std::string& metallib_path,
                                size_t descriptor_cache_max_bytes) {
  static_assert(sizeof(MatchKeypoint) == sizeof(SIFTMatcherKeypoint),
                "Match keypoint ABI mismatch");
  static_assert(offsetof(MatchKeypoint, x) == offsetof(SIFTMatcherKeypoint, x),
                "Match keypoint x offset mismatch");
  static_assert(offsetof(MatchKeypoint, y) == offsetof(SIFTMatcherKeypoint, y),
                "Match keypoint y offset mismatch");
  static_assert(sizeof(MatchCamRayWithJac) ==
                    sizeof(SIFTMatcherCamRayWithJac),
                "Match bearing-plus-Jacobian ABI mismatch");
  static_assert(offsetof(MatchCamRayWithJac, x) ==
                    offsetof(SIFTMatcherCamRayWithJac, x),
                "Match bearing x offset mismatch");
  static_assert(offsetof(MatchCamRayWithJac, jacobian_col0_x) ==
                    offsetof(SIFTMatcherCamRayWithJac, jacobian_col0_x),
                "Match Jacobian column 0 offset mismatch");
  static_assert(offsetof(MatchCamRayWithJac, jacobian_col1_z) ==
                    offsetof(SIFTMatcherCamRayWithJac, jacobian_col1_z),
                "Match Jacobian column 1 offset mismatch");

  device_ = MTLCreateSystemDefaultDevice();
  if (!device_) return false;

  commandQueue_ = [device_ newCommandQueue];
  if (!commandQueue_) return false;

  library_ = LoadMetalLibrary(device_, metallib_path);
  if (!library_) return false;

  descriptor_buffer_cache_max_bytes_ = descriptor_cache_max_bytes;
  descriptor_buffer_cache_.clear();
  descriptor_buffer_cache_bytes_ = 0;
  descriptor_buffer_cache_tick_ = 0;

  for (int mode = 1; mode <= 3; ++mode) {
    for (int rev = 0; rev < 2; ++rev) {
      siftMatchBestPipelines_[mode - 1][rev] =
          MakeSpecializedMatchPipeline(device_, library_, mode, rev != 0);
      if (!siftMatchBestPipelines_[mode - 1][rev]) {
        return false;
      }
    }
  }
  siftMatchBestDotParallelPipeline_ =
      MakePipeline(device_, library_, "siftMatchBestDotParallel");
  siftMatchBestDotSimdgroupPipeline_ = nil;
  if (@available(macOS 11.0, iOS 14.0, *)) {
    if ([device_ supportsFamily:MTLGPUFamilyApple7]) {
      id<MTLComputePipelineState> simdgroup_ps =
          MakePipeline(device_, library_, "siftMatchBestDotSimdgroup");
      if (simdgroup_ps && simdgroup_ps.maxTotalThreadsPerThreadgroup >= 128) {
        siftMatchBestDotSimdgroupPipeline_ = simdgroup_ps;
      }
    }
  }
  const SIFTMatcherCamRayWithJac dummy_keypoint = {};
  dummyKeypointBuffer_ =
      [device_ newBufferWithBytes:&dummy_keypoint
                           length:sizeof(dummy_keypoint)
                          options:MTLResourceStorageModeShared];
  return siftMatchBestDotParallelPipeline_ != nil &&
         dummyKeypointBuffer_ != nil;
}

id<MTLBuffer> SiftMetalMatcherImpl::GetDescriptorBuffer(
    const uint8_t* descriptors, int num_descriptors, uint64_t cache_key) {
  if (!descriptors || num_descriptors <= 0) {
    return nil;
  }

  const size_t descriptor_bytes =
      static_cast<size_t>(num_descriptors) * SIFT_MATCHER_DESCRIPTOR_DIM;
  ++descriptor_buffer_cache_tick_;

  if (cache_key != 0) {
    for (const auto& entry : descriptor_buffer_cache_) {
      if (entry.cache_key == cache_key &&
          entry.num_descriptors == num_descriptors) {
        const_cast<DescriptorBufferCacheEntry&>(entry).last_used =
            descriptor_buffer_cache_tick_;
        return entry.buffer;
      }
    }
  } else {
    uint64_t content_hash = 0;
    bool has_content_hash = false;
    const auto get_content_hash = [&]() {
      if (!has_content_hash) {
        content_hash = HashDescriptorBytes(descriptors, descriptor_bytes);
        has_content_hash = true;
      }
      return content_hash;
    };

    for (auto it = descriptor_buffer_cache_.begin();
         it != descriptor_buffer_cache_.end();
         ++it) {
      auto& entry = *it;
      if (entry.cache_key == 0 && entry.descriptors == descriptors &&
          entry.num_descriptors == num_descriptors) {
        if (entry.content_hash != get_content_hash()) {
          descriptor_buffer_cache_bytes_ -= entry.byte_size;
          descriptor_buffer_cache_.erase(it);
          break;
        }
        entry.last_used = descriptor_buffer_cache_tick_;
        return entry.buffer;
      }
    }
  }

  id<MTLBuffer> buffer =
      [device_ newBufferWithBytes:descriptors
                           length:descriptor_bytes
                          options:MTLResourceStorageModeShared];
  if (!buffer) {
    return nil;
  }

  if (descriptor_bytes > descriptor_buffer_cache_max_bytes_ / 2) {
    return buffer;
  }

  const uint64_t content_hash =
      cache_key != 0 ? 0 : HashDescriptorBytes(descriptors, descriptor_bytes);
  descriptor_buffer_cache_.push_back(DescriptorBufferCacheEntry{
      cache_key,
      descriptors,
      num_descriptors,
      descriptor_bytes,
      content_hash,
      descriptor_buffer_cache_tick_,
      buffer});
  descriptor_buffer_cache_bytes_ += descriptor_bytes;
  EvictDescriptorBuffers();
  return buffer;
}

void SiftMetalMatcherImpl::EvictDescriptorBuffers() {
  while (descriptor_buffer_cache_bytes_ > descriptor_buffer_cache_max_bytes_ &&
         !descriptor_buffer_cache_.empty()) {
    auto lru = descriptor_buffer_cache_.begin();
    for (auto it = descriptor_buffer_cache_.begin();
         it != descriptor_buffer_cache_.end();
         ++it) {
      if (it->last_used < lru->last_used) {
        lru = it;
      }
    }
    descriptor_buffer_cache_bytes_ -= lru->byte_size;
    descriptor_buffer_cache_.erase(lru);
  }
}

id<MTLBuffer> SiftMetalMatcherImpl::GetKeypointBuffer(
    bool first_buffer,
    const void* keypoints,
    int num_keypoints,
    size_t keypoint_stride) {
  if (!keypoints || num_keypoints <= 0) {
    return nil;
  }

  id<MTLBuffer> buffer =
      first_buffer ? keypoints1Buffer_ : keypoints2Buffer_;
  size_t capacity =
      first_buffer ? keypoints1BufferCapacity_ : keypoints2BufferCapacity_;
  const size_t keypoint_bytes =
      static_cast<size_t>(num_keypoints) * keypoint_stride;
  if (!buffer || capacity < keypoint_bytes) {
    buffer = [device_ newBufferWithLength:keypoint_bytes
                                  options:MTLResourceStorageModeShared];
    capacity = buffer ? keypoint_bytes : 0;
    if (first_buffer) {
      keypoints1Buffer_ = buffer;
      keypoints1BufferCapacity_ = capacity;
    } else {
      keypoints2Buffer_ = buffer;
      keypoints2BufferCapacity_ = capacity;
    }
  }
  if (!buffer) {
    return nil;
  }

  std::memcpy(buffer.contents, keypoints, keypoint_bytes);
  return buffer;
}

bool SiftMetalMatcherImpl::EncodeOneWay(
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> descriptors1Buffer, int num_descriptors1,
    id<MTLBuffer> keypoints1Buffer,
    id<MTLBuffer> descriptors2Buffer, int num_descriptors2,
    id<MTLBuffer> keypoints2Buffer,
    const MatchOptions& options, MatchGuidedGeometry guided_geometry,
    const float matrix[9], float max_residual, bool reverse_guided,
    int direction) {
  const bool use_parallel_dot_pipeline =
      guided_geometry == MatchGuidedGeometry::NONE;
  const bool use_simdgroup_dot =
      use_parallel_dot_pipeline && siftMatchBestDotSimdgroupPipeline_ != nil;
  id<MTLComputePipelineState> pipeline = nil;
  if (use_simdgroup_dot) {
    pipeline = siftMatchBestDotSimdgroupPipeline_;
  } else if (use_parallel_dot_pipeline) {
    pipeline = siftMatchBestDotParallelPipeline_;
  } else {
    pipeline =
        siftMatchBestPipelines_[static_cast<int>(guided_geometry) - 1]
                               [reverse_guided ? 1 : 0];
  }
  if (!pipeline) {
    return false;
  }

  const bool guided = guided_geometry != MatchGuidedGeometry::NONE;

  SIFTMatcherParameters params = {};
  params.numDescriptors1 = static_cast<uint32_t>(num_descriptors1);
  params.numDescriptors2 = static_cast<uint32_t>(num_descriptors2);
  params.maxRatio = options.max_ratio;
  params.maxDistance = options.max_distance;
  params.maxL2Distance =
      512.0f * 512.0f * options.max_distance * options.max_distance;
  params.maxRatioSquared = options.max_ratio * options.max_ratio;
  params.maxResidual = max_residual;
  params.distanceType = guided ? SIFT_MATCHER_DISTANCE_L2
                               : SIFT_MATCHER_DISTANCE_DOT_PRODUCT;
  params.guidedGeometry = static_cast<int32_t>(guided_geometry);
  params.reverseGuided = reverse_guided ? 1 : 0;
  if (matrix) {
    std::memcpy(params.matrix, matrix, 9 * sizeof(float));
  }

  DirectionResources& dir = directions_[direction];
  if (!dir.paramsBuffer) {
    dir.paramsBuffer =
        [device_ newBufferWithLength:sizeof(params)
                             options:MTLResourceStorageModeShared];
  }
  const size_t result_bytes =
      static_cast<size_t>(num_descriptors1) * sizeof(SIFTMatcherResult);
  if (!dir.resultsBuffer || dir.resultsCapacity < result_bytes) {
    dir.resultsBuffer =
        [device_ newBufferWithLength:result_bytes
                             options:MTLResourceStorageModeShared];
    dir.resultsCapacity = dir.resultsBuffer ? result_bytes : 0;
  }
  if (!dir.paramsBuffer || !dir.resultsBuffer) {
    return false;
  }
  std::memcpy(dir.paramsBuffer.contents, &params, sizeof(params));

  [encoder setComputePipelineState:pipeline];
  [encoder setBuffer:descriptors1Buffer offset:0 atIndex:0];
  [encoder setBuffer:descriptors2Buffer offset:0 atIndex:1];
  if (!use_simdgroup_dot) {
    [encoder setBuffer:keypoints1Buffer offset:0 atIndex:2];
    [encoder setBuffer:keypoints2Buffer offset:0 atIndex:3];
  }
  [encoder setBuffer:dir.paramsBuffer offset:0 atIndex:4];
  [encoder setBuffer:dir.resultsBuffer offset:0 atIndex:5];
  if (guided) {
    [encoder setBuffer:keypoints1Buffer offset:0 atIndex:6];
    [encoder setBuffer:keypoints2Buffer offset:0 atIndex:7];
  }
  if (use_simdgroup_dot) {
    constexpr NSUInteger kSimdgroupTile = 32;
    const NSUInteger numBlocks =
        (static_cast<NSUInteger>(num_descriptors1) + kSimdgroupTile - 1) /
        kSimdgroupTile;
    [encoder dispatchThreadgroups:MTLSizeMake(numBlocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    // Blocked threadgroup structure: one group per SIFT_MATCHER_DOT_BLOCK
    // query descriptors.
    const NSUInteger threadsPerThreadgroup = std::min<NSUInteger>(
        pipeline.maxTotalThreadsPerThreadgroup, SIFT_MATCHER_DOT_THREADS);
    const NSUInteger numBlocks =
        (static_cast<NSUInteger>(num_descriptors1) + SIFT_MATCHER_DOT_BLOCK -
         1) /
        SIFT_MATCHER_DOT_BLOCK;
    [encoder dispatchThreadgroups:MTLSizeMake(numBlocks, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(threadsPerThreadgroup, 1, 1)];
  }
  return true;
}

bool SiftMetalMatcherImpl::Match(
    const uint8_t* descriptors1, int num_descriptors1,
    const void* keypoints1, const uint8_t* descriptors2,
    int num_descriptors2, const void* keypoints2,
    const MatchOptions& options, MatchGuidedGeometry guided_geometry,
    size_t keypoint_stride, const float matrix[9], float max_residual,
    std::vector<MatchResult>* matches,
    uint64_t cache_key1, uint64_t cache_key2) {
  const bool valid_guided_geometry =
      guided_geometry == MatchGuidedGeometry::NONE ||
      guided_geometry == MatchGuidedGeometry::EPIPOLAR ||
      guided_geometry == MatchGuidedGeometry::HOMOGRAPHY ||
      guided_geometry == MatchGuidedGeometry::TANGENT_EPIPOLAR;
  if (!matches) {
    return false;
  }
  matches->clear();

  if (num_descriptors1 < 0 || num_descriptors2 < 0 ||
      (num_descriptors1 > 0 && !descriptors1) ||
      (num_descriptors2 > 0 && !descriptors2) ||
      !valid_guided_geometry || !std::isfinite(options.max_ratio) ||
      !std::isfinite(options.max_distance) || options.max_ratio <= 0.0f ||
      options.max_distance <= 0.0f ||
      (guided_geometry != MatchGuidedGeometry::NONE &&
       (!matrix || !std::isfinite(max_residual) || max_residual < 0.0f)) ||
      (guided_geometry == MatchGuidedGeometry::TANGENT_EPIPOLAR &&
       keypoint_stride != sizeof(MatchCamRayWithJac)) ||
      (guided_geometry != MatchGuidedGeometry::NONE &&
       guided_geometry != MatchGuidedGeometry::TANGENT_EPIPOLAR &&
       keypoint_stride != sizeof(MatchKeypoint))) {
    return false;
  }
  if (guided_geometry != MatchGuidedGeometry::NONE) {
    if (num_descriptors1 > 0 && num_descriptors2 > 0 &&
        (!keypoints1 || !keypoints2)) {
      return false;
    }
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(matrix[i])) {
        return false;
      }
    }
  }

  if (num_descriptors1 <= 0 || num_descriptors2 <= 0) {
    return true;
  }

  id<MTLBuffer> descriptors1Buffer =
      GetDescriptorBuffer(descriptors1, num_descriptors1, cache_key1);
  id<MTLBuffer> descriptors2Buffer =
      GetDescriptorBuffer(descriptors2, num_descriptors2, cache_key2);
  if (!descriptors1Buffer || !descriptors2Buffer) {
    return false;
  }

  // Upload each keypoint set once; the reverse pass binds the same buffers
  // swapped instead of re-uploading into shared storage while the forward
  // dispatch may still consume it.
  id<MTLBuffer> keypoints1Buffer = dummyKeypointBuffer_;
  id<MTLBuffer> keypoints2Buffer = dummyKeypointBuffer_;
  if (guided_geometry != MatchGuidedGeometry::NONE) {
    keypoints1Buffer =
        GetKeypointBuffer(/*first_buffer=*/true,
                          keypoints1,
                          num_descriptors1,
                          keypoint_stride);
    keypoints2Buffer =
        GetKeypointBuffer(/*first_buffer=*/false,
                          keypoints2,
                          num_descriptors2,
                          keypoint_stride);
  }
  if (!keypoints1Buffer || !keypoints2Buffer) {
    return false;
  }

  // Both directions are encoded into one command buffer with per-direction
  // params/results buffers, so cross-checked matching costs a single
  // synchronization instead of two.
  id<MTLCommandBuffer> commandBuffer = [commandQueue_ commandBuffer];
  if (!commandBuffer) {
    return false;
  }
  id<MTLComputeCommandEncoder> encoder = [commandBuffer computeCommandEncoder];
  if (!encoder) {
    return false;
  }
  bool encode_ok =
      EncodeOneWay(encoder,
                   descriptors1Buffer, num_descriptors1, keypoints1Buffer,
                   descriptors2Buffer, num_descriptors2, keypoints2Buffer,
                   options, guided_geometry, matrix, max_residual,
                   /*reverse_guided=*/false, /*direction=*/0);
  if (encode_ok && options.cross_check) {
    encode_ok =
        EncodeOneWay(encoder,
                     descriptors2Buffer, num_descriptors2, keypoints2Buffer,
                     descriptors1Buffer, num_descriptors1, keypoints1Buffer,
                     options, guided_geometry, matrix, max_residual,
                     /*reverse_guided=*/true, /*direction=*/1);
  }
  [encoder endEncoding];
  if (!encode_ok || !CommitAndWait(commandBuffer, @"matching")) {
    return false;
  }

  matches_1to2_.resize(num_descriptors1);
  std::memcpy(matches_1to2_.data(), directions_[0].resultsBuffer.contents,
              static_cast<size_t>(num_descriptors1) * sizeof(SIFTMatcherResult));
  if (options.cross_check) {
    matches_2to1_.resize(num_descriptors2);
    std::memcpy(matches_2to1_.data(), directions_[1].resultsBuffer.contents,
                static_cast<size_t>(num_descriptors2) *
                    sizeof(SIFTMatcherResult));
  }

  matches->reserve(num_descriptors1);
  for (int i1 = 0; i1 < num_descriptors1; ++i1) {
    const int i2 = matches_1to2_[i1].index;
    if (i2 < 0 || i2 >= num_descriptors2) {
      continue;
    }
    if (options.cross_check &&
        (i2 >= static_cast<int>(matches_2to1_.size()) ||
         matches_2to1_[i2].index != i1)) {
      continue;
    }
    matches->push_back(
        MatchResult{static_cast<uint32_t>(i1), static_cast<uint32_t>(i2)});
  }
  return true;
}

static void AddMetalLibraryCandidate(NSMutableArray<NSString*>* paths,
                                     NSString* path) {
  if (path.length == 0) return;
  if (![paths containsObject:path]) {
    [paths addObject:path];
  }
}

static NSArray<NSString*>* MetalLibraryCandidatePaths() {
  NSMutableArray<NSString*>* paths = [NSMutableArray array];

  NSString* mainBundlePath =
      [[NSBundle mainBundle] pathForResource:@"sift" ofType:@"metallib"];
  AddMetalLibraryCandidate(paths, mainBundlePath);

  Dl_info imageInfo;
  if (dladdr(reinterpret_cast<const void*>(&MetalLibraryCandidatePaths),
             &imageInfo) != 0 &&
      imageInfo.dli_fname != nullptr) {
    NSString* imagePath = [[NSString stringWithUTF8String:imageInfo.dli_fname]
        stringByResolvingSymlinksInPath];
    NSString* imageDir = [imagePath stringByDeletingLastPathComponent];
    AddMetalLibraryCandidate(
        paths, [imageDir stringByAppendingPathComponent:@"sift.metallib"]);
    AddMetalLibraryCandidate(
        paths, [imageDir stringByAppendingPathComponent:@"Resources/sift.metallib"]);
    AddMetalLibraryCandidate(
        paths,
        [imageDir stringByAppendingPathComponent:@"../Resources/sift.metallib"]);
    AddMetalLibraryCandidate(
        paths, [imageDir stringByAppendingPathComponent:@"../lib/sift.metallib"]);
  }

  NSString* configuredPath =
      [NSString stringWithUTF8String:SIFT_METAL_METALLIB_PATH];
  AddMetalLibraryCandidate(paths, configuredPath);

  return paths;
}

static id<MTLLibrary> LoadMetalLibrary(id<MTLDevice> device,
                                      const std::string& metallib_path) {
  NSError* error = nil;
  if (!metallib_path.empty()) {
    NSString* path = [[NSString alloc] initWithBytes:metallib_path.data()
                                           length:metallib_path.size()
                                         encoding:NSUTF8StringEncoding];
    if (!path) return nil;
    id<MTLLibrary> library =
        [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!library) {
      NSLog(@"SiftMetal: Failed to load explicit Metal library: %@", error);
    }
    return library;
  }

  NSFileManager* fileManager = [NSFileManager defaultManager];
  for (NSString* path in MetalLibraryCandidatePaths()) {
    if (![fileManager fileExistsAtPath:path]) continue;
    id<MTLLibrary> library =
        [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (library) return library;
  }
  id<MTLLibrary> library = [device newDefaultLibrary];
  if (!library) {
    NSLog(@"SiftMetal: Failed to load Metal library: %@", error);
  }
  return library;
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
bool SiftMetalExtractorImpl::Init(const Options& opts,
                                  int initial_w,
                                  int initial_h,
                                  const std::string& metallib_path) {
  if (initial_w <= 0 || initial_h <= 0 ||
      (opts.first_octave != -1 && opts.first_octave != 0) ||
      opts.scales_per_octave <= 0 || opts.max_num_features <= 0 ||
      !std::isfinite(opts.peak_threshold) || opts.peak_threshold <= 0.0f ||
      !std::isfinite(opts.edge_threshold) || opts.edge_threshold <= 0.0f ||
      (!opts.upright && opts.max_num_orientations <= 0)) {
    return false;
  }

  options_ = opts;
  const int max_num_features = options_.max_num_features;
  const int max_num_orientations =
      options_.upright ? 1 : std::max(1, options_.max_num_orientations);
  const int64_t requested_descriptors =
      static_cast<int64_t>(max_num_features) * max_num_orientations;
  if (requested_descriptors > std::numeric_limits<int>::max()) {
    return false;
  }

  const int requested_descriptor_capacity =
      static_cast<int>(requested_descriptors);
  extrema_capacity_ = static_cast<int>(std::min<int64_t>(
      std::max<int64_t>(kMinExtremaCapacity,
                        static_cast<int64_t>(max_num_features) * 8LL),
      std::numeric_limits<int>::max() /
          static_cast<int64_t>(sizeof(SIFTInterpolateOutputKeypoint))));
  keypoint_capacity_ =
      std::max(kMinKeypointCapacity, max_num_features);
  descriptor_capacity_ =
      std::max(kMinDescriptorCapacity, requested_descriptor_capacity);

  // Get the default Metal device.
  device_ = MTLCreateSystemDefaultDevice();
  if (!device_) return false;

  commandQueue_ = [device_ newCommandQueue];
  if (!commandQueue_) return false;

  library_ = LoadMetalLibrary(device_, metallib_path);
  if (!library_) return false;

  // Create all compute pipelines.
  bilinearUpScalePipeline_ = MakePipeline(device_, library_, "bilinearUpScale");
  nearestNeighborDownScalePipeline_ =
      MakePipeline(device_, library_, "nearestNeighborDownScale");
  convolutionXPipeline_ = MakePipeline(device_, library_, "convolutionX");
  convolutionYPipeline_ = MakePipeline(device_, library_, "convolutionY");
  convolutionSeriesXPipeline_ =
      MakePipeline(device_, library_, "convolutionSeriesX");
  convolutionSeriesYPipeline_ =
      MakePipeline(device_, library_, "convolutionSeriesY");
  subtractPipeline_ = MakePipeline(device_, library_, "subtract");
  siftExtremaListPipeline_ =
      MakePipeline(device_, library_, "siftExtremaList");
  siftInterpolatePipeline_ =
      MakePipeline(device_, library_, "siftInterpolate");
  siftOrientationPipeline_ =
      MakePipeline(device_, library_, "siftOrientation");
  siftDescriptorsPipeline_ =
      MakePipeline(device_, library_, "siftDescriptors");

  if (!bilinearUpScalePipeline_ || !nearestNeighborDownScalePipeline_ ||
      !convolutionXPipeline_ || !convolutionYPipeline_ ||
      !convolutionSeriesXPipeline_ || !convolutionSeriesYPipeline_ ||
      !subtractPipeline_ ||
      !siftExtremaListPipeline_ || !siftInterpolatePipeline_ ||
      !siftOrientationPipeline_ || !siftDescriptorsPipeline_) {
    return false;
  }

  // Determine seed size based on first_octave.
  if (opts.first_octave == -1) {
    delta_min_ = 0.5f;
  } else {
    delta_min_ = 1.0f;
  }
  // VLFeat and the descriptor shader use a base sigma of 1.6 octave texels.
  // Store sigma in input-image coordinates, including without 2x upscaling.
  sigma_min_ = 1.6f * delta_min_;

  input_w_ = initial_w;
  input_h_ = initial_h;
  alloc_w_ = initial_w;
  alloc_h_ = initial_h;
  seed_w_ = static_cast<int>(float(initial_w) / delta_min_);
  seed_h_ = static_cast<int>(float(initial_h) / delta_min_);

  // Create textures for the seed stage. The grayscale input is uploaded
  // directly as R8Unorm; texture reads return the pixel value / 255.
  luminosityTexture_ = MakeTexture2D(device_, initial_w, initial_h,
                                      MTLPixelFormatR8Unorm,
                                      MTLStorageModeShared);
  scaledTexture_ = MakeTexture2D(device_, seed_w_, seed_h_,
                                  MTLPixelFormatR32Float,
                                  MTLStorageModePrivate);
  seedConvWorkTexture_ = MakeTexture2D(device_, seed_w_, seed_h_,
                                        MTLPixelFormatR32Float,
                                        MTLStorageModePrivate);

  // Compute seed Gaussian blur kernel.
  float sigma_seed = std::sqrt(sigma_min_ * sigma_min_ -
                                sigma_input_ * sigma_input_) / delta_min_;
  auto seedWeights = GaussianWeights(sigma_seed);
  seedConvWeightsBuffer_ =
      [device_ newBufferWithBytes:seedWeights.data()
                           length:seedWeights.size() * sizeof(float)
                          options:MTLResourceStorageModeShared];
  seed_conv_weight_count_ = static_cast<int>(seedWeights.size());
  // Contents are set per image size by ConfigureForSize.
  seedConvParamsBuffer_ =
      [device_ newBufferWithLength:sizeof(SeedConvolutionParameters)
                           options:MTLResourceStorageModeShared];
  bilinearParamsBuffer_ =
      [device_ newBufferWithLength:sizeof(BilinearUpScaleParameters)
                           options:MTLResourceStorageModeShared];

  if (!luminosityTexture_ || !scaledTexture_ ||
      !seedConvWorkTexture_ || !seedConvWeightsBuffer_ ||
      !seedConvParamsBuffer_ || !bilinearParamsBuffer_) {
    return false;
  }

  // Setup octaves at the initial allocated size, then configure the
  // logical size, which starts out equal to the allocation.
  SetupOctaves(initial_w, initial_h);
  if (!OctavesResourcesReady(octaves_)) {
    return false;
  }
  ConfigureForSize(initial_w, initial_h);

  return true;
}

// ---------------------------------------------------------------------------
// SetupOctaves
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::SetupOctaves(int w, int h) {
  int num_octaves = options_.num_octaves;
  const int seed_w = static_cast<int>(float(w) / delta_min_);
  const int seed_h = static_cast<int>(float(h) / delta_min_);
  int max_usable_octaves = 0;
  for (int ow = seed_w, oh = seed_h; ow >= 8 && oh >= 8; ow /= 2, oh /= 2) {
    ++max_usable_octaves;
  }

  if (num_octaves <= 0) {
    // Match SiftGPU's octave count: floor(log2(min(w,h))) - 3
    // But applied to the seed image dimensions (after upscaling).
    int seed_min = std::min(seed_w, seed_h);
    num_octaves = static_cast<int>(
        std::floor(std::log2(float(seed_min)))) - 3;
    num_octaves = std::max(1, num_octaves);
  } else {
    num_octaves = std::min(num_octaves, max_usable_octaves);
  }

  octaves_.clear();
  octaves_.reserve(num_octaves);
  for (int o = 0; o < num_octaves; ++o) {
    float delta = delta_min_ * std::pow(2.0f, float(o));
    int ow = static_cast<int>(float(w) / delta);
    int oh = static_cast<int>(float(h) / delta);
    if (ow < 8 || oh < 8) {
      break;
    }

    int ns = options_.scales_per_octave;
    std::vector<float> sigmas;
    for (int s = 0; s < ns + 3; ++s) {
      float ratio = delta / delta_min_;
      float scale = std::pow(2.0f, float(s) / float(ns));
      sigmas.push_back(ratio * sigma_min_ * scale);
    }

    octaves_.emplace_back();
    SetupOctave(octaves_.back(), o, delta, ow, oh, ns, sigmas);
  }
}

void SiftMetalExtractorImpl::ResetSizeDependentResources() {
  luminosityTexture_ = nil;
  scaledTexture_ = nil;
  seedConvWorkTexture_ = nil;
  octaves_.clear();
  input_w_ = 0;
  input_h_ = 0;
  seed_w_ = 0;
  seed_h_ = 0;
  alloc_w_ = 0;
  alloc_h_ = 0;
  num_active_octaves_ = 0;
}

void SiftMetalExtractorImpl::SetupOctave(Octave& oct, int o, float delta,
                                          int w, int h, int num_scales,
                                          const std::vector<float>& sigmas) {
  oct.o = o;
  oct.delta = delta;
  oct.width = w;
  oct.height = h;
  oct.num_scales = num_scales;
  oct.sigmas = sigmas;

  int numGaussians = num_scales + 3;
  int numDifferences = num_scales + 2;

  // Keep the Gaussian pyramid in fp32. DoG extrema and interpolation depend on
  // small differences between adjacent scales, so rounding either source to
  // fp16 before subtraction can change detected keypoints near the threshold.
  oct.gaussianTextures = MakeTexture2DArray(
      device_, w, h, numGaussians, MTLPixelFormatR32Float,
      MTLStorageModePrivate);
  oct.differenceTextures = MakeTexture2DArray(
      device_, w, h, numDifferences, MTLPixelFormatR32Float,
      MTLStorageModePrivate);
  NearestNeighborScaleParameters downscale_params = {};
  downscale_params.inputSlice = static_cast<int32_t>(num_scales);
  downscale_params.outputSlice = 0;
  downscale_params.inputWidth = static_cast<int32_t>(w * 2);
  downscale_params.inputHeight = static_cast<int32_t>(h * 2);
  downscale_params.outputWidth = static_cast<int32_t>(w);
  downscale_params.outputHeight = static_cast<int32_t>(h);
  oct.downscaleParamsBuffer =
      [device_ newBufferWithBytes:&downscale_params
                           length:sizeof(NearestNeighborScaleParameters)
                          options:MTLResourceStorageModeShared];

  // Convolution work texture (single-slice private).
  oct.convWorkTexture = MakeTexture2DArray(
      device_, w, h, 1, MTLPixelFormatR32Float, MTLStorageModePrivate);

  // Build convolution parameter buffers for Gaussian series.
  oct.convPairs.resize(numGaussians - 1);
  for (int s = 1; s < numGaussians; ++s) {
    float sa = sigmas[s - 1];
    float sb = sigmas[s];
    float rho = std::sqrt(sb * sb - sa * sa) / delta;
    auto weights = GaussianWeights(rho);
    constexpr size_t kMaxOddWeights =
        CONVOLUTION_WEIGHTS_LENGTH -
        ((CONVOLUTION_WEIGHTS_LENGTH % 2 == 0) ? 1 : 0);
    size_t weight_offset = 0;
    size_t weight_count = weights.size();
    if (weight_count > kMaxOddWeights) {
      weight_offset = (weight_count - kMaxOddWeights) / 2;
      weight_count = kMaxOddWeights;
      float weight_sum = 0.0f;
      for (size_t k = 0; k < weight_count; ++k) {
        weight_sum += weights[weight_offset + k];
      }
      if (weight_sum > 0.0f) {
        for (size_t k = 0; k < weight_count; ++k) {
          weights[weight_offset + k] /= weight_sum;
        }
      }
    }

    // X pass: read from slice [s-1], write to work slice [0]
    ConvolutionParameters paramsX = {};
    paramsX.inputDepth = static_cast<int32_t>(s - 1);
    paramsX.outputDepth = 0;
    paramsX.count = static_cast<int32_t>(weight_count);
    paramsX.width = static_cast<int32_t>(w);
    paramsX.height = static_cast<int32_t>(h);
    std::memcpy(paramsX.weights,
                weights.data() + weight_offset,
                weight_count * sizeof(float));
    oct.convPairs[s - 1].paramsX =
        [device_ newBufferWithBytes:&paramsX
                             length:sizeof(ConvolutionParameters)
                            options:MTLResourceStorageModeShared];

    // Y pass: read from work slice [0], write to slice [s]
    ConvolutionParameters paramsY = {};
    paramsY.inputDepth = 0;
    paramsY.outputDepth = static_cast<int32_t>(s);
    paramsY.count = static_cast<int32_t>(weight_count);
    paramsY.width = static_cast<int32_t>(w);
    paramsY.height = static_cast<int32_t>(h);
    std::memcpy(paramsY.weights,
                weights.data() + weight_offset,
                weight_count * sizeof(float));
    oct.convPairs[s - 1].paramsY =
        [device_ newBufferWithBytes:&paramsY
                             length:sizeof(ConvolutionParameters)
                            options:MTLResourceStorageModeShared];
  }

  // Extrema buffers
  oct.extremaOutputBuffer =
      [device_ newBufferWithLength:extrema_capacity_ *
                                    sizeof(SIFTExtremaResult)
                           options:MTLResourceStorageModeShared];
  oct.extremaIndexBuffer =
      [device_ newBufferWithLength:sizeof(uint32_t)
                           options:MTLResourceStorageModeShared];
  SIFTExtremaParameters extrema_params = {};
  extrema_params.capacity = static_cast<uint32_t>(extrema_capacity_);
  extrema_params.peakThreshold = options_.peak_threshold;
  oct.extremaParamsBuffer =
      [device_ newBufferWithBytes:&extrema_params
                           length:sizeof(SIFTExtremaParameters)
                          options:MTLResourceStorageModeShared];

  // Interpolation buffers
  oct.interpolateOutputBuffer =
      [device_ newBufferWithLength:extrema_capacity_ *
                                       sizeof(SIFTInterpolateOutputKeypoint)
                           options:MTLResourceStorageModeShared];
  oct.interpolateParamsBuffer =
      [device_ newBufferWithLength:sizeof(SIFTInterpolateParameters)
                           options:MTLResourceStorageModeShared];

  // Orientation buffers
  oct.orientationInputBuffer =
      [device_ newBufferWithLength:keypoint_capacity_ *
                                       sizeof(SIFTOrientationKeypoint)
                           options:MTLResourceStorageModeShared];
  oct.orientationOutputBuffer =
      [device_ newBufferWithLength:keypoint_capacity_ *
                                       sizeof(SIFTOrientationResult)
                           options:MTLResourceStorageModeShared];
  oct.orientationParamsBuffer =
      [device_ newBufferWithLength:sizeof(SIFTOrientationParameters)
                           options:MTLResourceStorageModeShared];

  // Descriptor buffers
  oct.descriptorInputBuffer =
      [device_ newBufferWithLength:descriptor_capacity_ *
                                    sizeof(SIFTDescriptorInput)
                           options:MTLResourceStorageModeShared];
  oct.descriptorOutputBuffer =
      [device_ newBufferWithLength:descriptor_capacity_ *
                                       sizeof(SIFTDescriptorResult)
                           options:MTLResourceStorageModeShared];
  oct.descriptorParamsBuffer =
      [device_ newBufferWithLength:sizeof(SIFTDescriptorParameters)
                           options:MTLResourceStorageModeShared];
}

// ---------------------------------------------------------------------------
// ConfigureForSize: adjust logical dimensions for a new image size. Textures
// stay at their allocated size; only shader parameters and dispatch extents
// change. Extract reallocates first when the shape or retained area requires it.
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::ConfigureForSize(int w, int h) {
  input_w_ = w;
  input_h_ = h;
  seed_w_ = static_cast<int>(float(w) / delta_min_);
  seed_h_ = static_cast<int>(float(h) / delta_min_);

  auto* bilinear = static_cast<BilinearUpScaleParameters*>(
      bilinearParamsBuffer_.contents);
  bilinear->inputWidth = static_cast<int32_t>(w);
  bilinear->inputHeight = static_cast<int32_t>(h);
  bilinear->outputWidth = static_cast<int32_t>(seed_w_);
  bilinear->outputHeight = static_cast<int32_t>(seed_h_);

  auto* seedConv = static_cast<SeedConvolutionParameters*>(
      seedConvParamsBuffer_.contents);
  seedConv->count = static_cast<int32_t>(seed_conv_weight_count_);
  seedConv->width = static_cast<int32_t>(seed_w_);
  seedConv->height = static_cast<int32_t>(seed_h_);

  // Number of usable octaves for these dimensions; mirrors SetupOctaves.
  int num_octaves = options_.num_octaves;
  if (num_octaves <= 0) {
    const int seed_min = std::min(seed_w_, seed_h_);
    num_octaves =
        static_cast<int>(std::floor(std::log2(float(seed_min)))) - 3;
    num_octaves = std::max(1, num_octaves);
  } else {
    int max_usable_octaves = 0;
    for (int ow = seed_w_, oh = seed_h_; ow >= 8 && oh >= 8;
         ow /= 2, oh /= 2) {
      ++max_usable_octaves;
    }
    num_octaves = std::min(num_octaves, max_usable_octaves);
  }
  num_octaves = std::min<int>(num_octaves, static_cast<int>(octaves_.size()));

  num_active_octaves_ = 0;
  int prev_w = seed_w_;
  int prev_h = seed_h_;
  for (int o = 0; o < num_octaves; ++o) {
    const float delta = delta_min_ * std::pow(2.0f, float(o));
    const int ow = static_cast<int>(float(w) / delta);
    const int oh = static_cast<int>(float(h) / delta);
    if (ow < 8 || oh < 8) {
      break;
    }

    Octave& oct = octaves_[o];
    oct.width = ow;
    oct.height = oh;
    for (auto& pair : oct.convPairs) {
      auto* px = static_cast<ConvolutionParameters*>(pair.paramsX.contents);
      px->width = static_cast<int32_t>(ow);
      px->height = static_cast<int32_t>(oh);
      auto* py = static_cast<ConvolutionParameters*>(pair.paramsY.contents);
      py->width = static_cast<int32_t>(ow);
      py->height = static_cast<int32_t>(oh);
    }
    auto* downscale = static_cast<NearestNeighborScaleParameters*>(
        oct.downscaleParamsBuffer.contents);
    downscale->inputWidth = static_cast<int32_t>(prev_w);
    downscale->inputHeight = static_cast<int32_t>(prev_h);
    downscale->outputWidth = static_cast<int32_t>(ow);
    downscale->outputHeight = static_cast<int32_t>(oh);

    prev_w = ow;
    prev_h = oh;
    ++num_active_octaves_;
  }
}

// ---------------------------------------------------------------------------
// Extract
// ---------------------------------------------------------------------------
bool SiftMetalExtractorImpl::Extract(const uint8_t* data, int w, int h,
                                      ExtractResult* result) {
  if (!result) {
    return false;
  }

  result->keypoints.clear();
  result->descriptors.clear();

  if (!data || w <= 0 || h <= 0) {
    return false;
  }

  // Reuse a fitting pyramid unless its retained pixel area is more than twice
  // the input area. When growing, use the new shape: independent axis maxima
  // would retain a square pyramid after a landscape/portrait switch.
  if (w != input_w_ || h != input_h_) {
    const int64_t input_area = static_cast<int64_t>(w) * h;
    const int64_t allocated_area = static_cast<int64_t>(alloc_w_) * alloc_h_;
    if (w > alloc_w_ || h > alloc_h_ || allocated_area > 2 * input_area) {
      ResetSizeDependentResources();
      alloc_w_ = w;
      alloc_h_ = h;
      const int seed_alloc_w = static_cast<int>(float(alloc_w_) / delta_min_);
      const int seed_alloc_h = static_cast<int>(float(alloc_h_) / delta_min_);

      luminosityTexture_ = MakeTexture2D(device_, alloc_w_, alloc_h_,
                                          MTLPixelFormatR8Unorm,
                                          MTLStorageModeShared);
      scaledTexture_ = MakeTexture2D(device_, seed_alloc_w, seed_alloc_h,
                                      MTLPixelFormatR32Float,
                                      MTLStorageModePrivate);
      seedConvWorkTexture_ = MakeTexture2D(device_, seed_alloc_w,
                                            seed_alloc_h,
                                            MTLPixelFormatR32Float,
                                            MTLStorageModePrivate);
      if (!luminosityTexture_ || !scaledTexture_ || !seedConvWorkTexture_) {
        ResetSizeDependentResources();
        return false;
      }

      SetupOctaves(alloc_w_, alloc_h_);
      if (!OctavesResourcesReady(octaves_)) {
        ResetSizeDependentResources();
        return false;
      }
    }

    ConfigureForSize(w, h);
  }

  if (num_active_octaves_ == 0) {
    return true;
  }

  // Upload uint8 grayscale directly; R8Unorm reads yield value / 255.
  MTLRegion region = MTLRegionMake2D(0, 0, w, h);
  [luminosityTexture_ replaceRegion:region
                        mipmapLevel:0
                          withBytes:data
                        bytesPerRow:w];

  // Phase 1: Build scale-space pyramid (DoG + extrema). Seed convolution writes
  // directly into octave 0's Gaussian slice 0, so the entire phase runs inside
  // a single serial compute encoder without an intermediate blit pass.
  {
    if (seed_w_ != octaves_[0].width || seed_h_ != octaves_[0].height) {
      return false;
    }

    id<MTLCommandBuffer> cb = [commandQueue_ commandBuffer];
    if (!cb) {
      return false;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
      return false;
    }
    EncodeSeedTexture(enc, octaves_[0].gaussianTextures);
    EncodeOctave(enc, octaves_[0], nil);
    // Subsequent octaves read from previous octave's Gaussian textures.
    for (size_t i = 1; i < num_active_octaves_; ++i) {
      EncodeOctave(enc, octaves_[i], octaves_[i - 1].gaussianTextures);
    }
    [enc endEncoding];

    if (!CommitAndWait(cb, @"scale-space")) {
      return false;
    }
  }

  // Phase 2: interpolate, orientate, and describe keypoints. Every stage
  // encodes the dispatches for all octaves into one command buffer and waits
  // once, instead of synchronizing per octave and stage.
  const size_t num_octaves = num_active_octaves_;
  std::vector<int> extrema_counts(num_octaves, 0);
  std::vector<int> orientation_counts(num_octaves, 0);
  std::vector<int> descriptor_counts(num_octaves, 0);
  std::vector<std::vector<DetectedKeypoint>> oct_keypoints(num_octaves);
  // Per octave: (keypoint_index, theta) pairs.
  std::vector<std::vector<std::pair<int, float>>> oct_oriented(num_octaves);

  // Stage 1: interpolate extrema.
  {
    id<MTLCommandBuffer> cb = [commandQueue_ commandBuffer];
    if (!cb) {
      return false;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
      return false;
    }
    bool encoded = false;
    for (size_t i = 0; i < num_octaves; ++i) {
      const int extremaCount = ReadExtremaCount(octaves_[i]);
      extrema_counts[i] = extremaCount;
      if (extremaCount <= 0) continue;
      EncodeInterpolateKeypoints(enc, octaves_[i], extremaCount);
      encoded = true;
    }
    [enc endEncoding];
    if (encoded && !CommitAndWait(cb, @"keypoint interpolation")) {
      return false;
    }
  }

  // Read converged keypoints and keep at most max_num_features unique
  // keypoints (largest scale first) before orientation/descriptor stages.
  size_t total_keypoints = 0;
  for (size_t i = 0; i < num_octaves; ++i) {
    if (extrema_counts[i] <= 0) continue;
    ReadInterpolatedKeypoints(octaves_[i], extrema_counts[i],
                              &oct_keypoints[i]);
    total_keypoints += oct_keypoints[i].size();
  }
  if (options_.max_num_features > 0 &&
      total_keypoints > static_cast<size_t>(options_.max_num_features)) {
    struct Candidate {
      float sigma;
      size_t oct_idx;
      size_t kp_idx;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(total_keypoints);
    for (size_t i = 0; i < num_octaves; ++i) {
      for (size_t j = 0; j < oct_keypoints[i].size(); ++j) {
        candidates.push_back({oct_keypoints[i][j].keypoint.sigma, i, j});
      }
    }
    const size_t limit = static_cast<size_t>(options_.max_num_features);
    std::nth_element(candidates.begin(),
                     candidates.begin() + limit,
                     candidates.end(),
                     [](const Candidate& a, const Candidate& b) {
                       return a.sigma > b.sigma;
                     });
    std::vector<std::vector<size_t>> keep_indices(num_octaves);
    for (size_t k = 0; k < limit; ++k) {
      keep_indices[candidates[k].oct_idx].push_back(candidates[k].kp_idx);
    }
    for (size_t i = 0; i < num_octaves; ++i) {
      std::sort(keep_indices[i].begin(), keep_indices[i].end());
      std::vector<DetectedKeypoint> kept;
      kept.reserve(keep_indices[i].size());
      for (const size_t idx : keep_indices[i]) {
        kept.push_back(oct_keypoints[i][idx]);
      }
      oct_keypoints[i] = std::move(kept);
    }
  }

  // Stage 2: compute orientations (skipped when upright=true).
  if (options_.upright) {
    for (size_t i = 0; i < num_octaves; ++i) {
      oct_oriented[i].reserve(oct_keypoints[i].size());
      for (int k = 0; k < static_cast<int>(oct_keypoints[i].size()); ++k) {
        oct_oriented[i].emplace_back(k, 0.0f);
      }
    }
  } else {
    {
      id<MTLCommandBuffer> cb = [commandQueue_ commandBuffer];
      if (!cb) {
        return false;
      }
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (!enc) {
        return false;
      }
      bool encoded = false;
      for (size_t i = 0; i < num_octaves; ++i) {
        if (oct_keypoints[i].empty()) continue;
        const int count = PrepareOrientationInputs(octaves_[i], oct_keypoints[i]);
        orientation_counts[i] = count;
        if (count <= 0) continue;
        EncodeOrientations(enc, octaves_[i], count);
        encoded = true;
      }
      [enc endEncoding];
      if (encoded && !CommitAndWait(cb, @"orientation")) {
        return false;
      }
    }
    for (size_t i = 0; i < num_octaves; ++i) {
      if (orientation_counts[i] <= 0) continue;
      ReadOrientations(octaves_[i], orientation_counts[i], oct_keypoints[i],
                       &oct_oriented[i]);
    }
  }

  // Stage 3: expand orientations and compute descriptors.
  {
    id<MTLCommandBuffer> cb = [commandQueue_ commandBuffer];
    if (!cb) {
      return false;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) {
      return false;
    }
    bool encoded = false;
    for (size_t i = 0; i < num_octaves; ++i) {
      if (oct_oriented[i].empty()) continue;
      const int count = PrepareDescriptorInputs(octaves_[i], oct_keypoints[i],
                                                oct_oriented[i]);
      descriptor_counts[i] = count;
      if (count <= 0) continue;
      EncodeDescriptors(enc, octaves_[i], count);
      encoded = true;
    }
    [enc endEncoding];
    if (encoded && !CommitAndWait(cb, @"descriptor")) {
      return false;
    }
  }

  // Stage 4: read back descriptors.
  size_t total_descriptors = 0;
  for (size_t i = 0; i < num_octaves; ++i) {
    total_descriptors += static_cast<size_t>(std::max(0, descriptor_counts[i]));
  }
  result->keypoints.reserve(total_descriptors);
  result->descriptors.reserve(total_descriptors * 128);
  for (size_t i = 0; i < num_octaves; ++i) {
    if (descriptor_counts[i] <= 0) continue;
    ReadDescriptors(octaves_[i], descriptor_counts[i], oct_keypoints[i],
                    oct_oriented[i], result);
  }

  return true;
}

// ---------------------------------------------------------------------------
// EncodeSeedTexture: upscale grayscale input + Gaussian blur.
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::EncodeSeedTexture(
    id<MTLComputeCommandEncoder> enc, id<MTLTexture> outputTexture) {
  MTLSize tg = {16, 16, 1};
  MTLSize grid = {(NSUInteger)(seed_w_ + 15) / 16,
                  (NSUInteger)(seed_h_ + 15) / 16, 1};

  // Bilinear upscale luminosity → scaled. Also converts R8Unorm → R32Float;
  // at equal sizes the kernel samples exact texel centers, i.e. a plain copy.
  [enc setComputePipelineState:bilinearUpScalePipeline_];
  [enc setTexture:scaledTexture_ atIndex:0];
  [enc setTexture:luminosityTexture_ atIndex:1];
  [enc setBuffer:bilinearParamsBuffer_ offset:0 atIndex:0];
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

  // Gaussian blur scaled → octave[0].gaussianTextures[0] (separable 1D convolution).
  [enc setComputePipelineState:convolutionXPipeline_];
  [enc setTexture:seedConvWorkTexture_ atIndex:0];
  [enc setTexture:scaledTexture_ atIndex:1];
  [enc setBuffer:seedConvWeightsBuffer_ offset:0 atIndex:0];
  [enc setBuffer:seedConvParamsBuffer_ offset:0 atIndex:1];
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

  [enc setComputePipelineState:convolutionYPipeline_];
  [enc setTexture:outputTexture atIndex:0];
  [enc setTexture:seedConvWorkTexture_ atIndex:1];
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

// ---------------------------------------------------------------------------
// EncodeOctave
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::EncodeOctave(id<MTLComputeCommandEncoder> enc,
                                          Octave& oct,
                                          id<MTLTexture> inputTexture) {
  int w = oct.width;
  int h = oct.height;

  if (inputTexture) {
    // Nearest-neighbor downscale from previous octave's gaussian[num_scales].
    [enc setComputePipelineState:nearestNeighborDownScalePipeline_];
    [enc setTexture:oct.gaussianTextures atIndex:0];
    [enc setTexture:inputTexture atIndex:1];
    [enc setBuffer:oct.downscaleParamsBuffer offset:0 atIndex:0];
    MTLSize tg = {16, 16, 1};
    MTLSize grid = {(NSUInteger)(w + 15) / 16,
                    (NSUInteger)(h + 15) / 16, 1};
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
  }

  // Gaussian series blur.
  EncodeGaussianSeries(enc, oct);
  // Differences.
  EncodeDifferences(enc, oct);
  // Extrema detection. Gradients are computed on the fly by the orientation
  // and descriptor kernels from the Gaussian textures.
  EncodeExtrema(enc, oct);
}

void SiftMetalExtractorImpl::EncodeGaussianSeries(
    id<MTLComputeCommandEncoder> enc, Octave& oct) {
  int w = oct.width;
  int h = oct.height;
  MTLSize tg = {16, 16, 1};
  // Each thread produces CONVOLUTION_OUTPUTS_PER_THREAD outputs along the
  // filter axis, so that axis needs proportionally fewer threadgroups.
  constexpr NSUInteger kBlock = 16 * CONVOLUTION_OUTPUTS_PER_THREAD;
  MTLSize gridX = {((NSUInteger)w + kBlock - 1) / kBlock,
                   (NSUInteger)(h + 15) / 16, 1};
  MTLSize gridY = {(NSUInteger)(w + 15) / 16,
                   ((NSUInteger)h + kBlock - 1) / kBlock, 1};

  for (auto& pair : oct.convPairs) {
    // X pass: gaussian → work
    [enc setComputePipelineState:convolutionSeriesXPipeline_];
    [enc setTexture:oct.convWorkTexture atIndex:0];
    [enc setTexture:oct.gaussianTextures atIndex:1];
    [enc setBuffer:pair.paramsX offset:0 atIndex:0];
    [enc dispatchThreadgroups:gridX threadsPerThreadgroup:tg];

    // Y pass: work → gaussian
    [enc setComputePipelineState:convolutionSeriesYPipeline_];
    [enc setTexture:oct.gaussianTextures atIndex:0];
    [enc setTexture:oct.convWorkTexture atIndex:1];
    [enc setBuffer:pair.paramsY offset:0 atIndex:0];
    [enc dispatchThreadgroups:gridY threadsPerThreadgroup:tg];
  }
}

void SiftMetalExtractorImpl::EncodeDifferences(
    id<MTLComputeCommandEncoder> enc, Octave& oct) {
  int w = oct.width;
  int h = oct.height;
  int numDiff = oct.num_scales + 2;

  [enc setComputePipelineState:subtractPipeline_];
  [enc setTexture:oct.differenceTextures atIndex:0];
  [enc setTexture:oct.gaussianTextures atIndex:1];
  MTLSize tg = {16, 16, 1};
  MTLSize grid = {(NSUInteger)(w + 15) / 16,
                  (NSUInteger)(h + 15) / 16,
                  (NSUInteger)numDiff};
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void SiftMetalExtractorImpl::EncodeExtrema(id<MTLComputeCommandEncoder> enc,
                                           Octave& oct) {
  int w = oct.width;
  int h = oct.height;
  int numDiff = oct.num_scales + 2;

  // Reset index counter.
  auto* idx = static_cast<uint32_t*>(oct.extremaIndexBuffer.contents);
  *idx = 0;

  [enc setComputePipelineState:siftExtremaListPipeline_];
  [enc setBuffer:oct.extremaOutputBuffer offset:0 atIndex:0];
  [enc setBuffer:oct.extremaIndexBuffer offset:0 atIndex:1];
  [enc setBuffer:oct.extremaParamsBuffer offset:0 atIndex:2];
  [enc setTexture:oct.differenceTextures atIndex:0];

  // SIMD-width-aligned 2D threadgroups; the z extent is only a few scales.
  const NSUInteger maxThreads =
      siftExtremaListPipeline_.maxTotalThreadsPerThreadgroup;
  const NSUInteger tgWidth = std::min<NSUInteger>(
      siftExtremaListPipeline_.threadExecutionWidth, maxThreads);
  const NSUInteger tgHeight =
      std::max<NSUInteger>(std::min<NSUInteger>(8, maxThreads / tgWidth), 1);
  MTLSize tg = {tgWidth, tgHeight, 1};
  MTLSize gridSize = {(NSUInteger)(w - 2),
                      (NSUInteger)(h - 2),
                      (NSUInteger)(numDiff - 2)};
  [enc dispatchThreads:gridSize threadsPerThreadgroup:tg];
}

// ---------------------------------------------------------------------------
// ReadExtremaCount
// ---------------------------------------------------------------------------
int SiftMetalExtractorImpl::ReadExtremaCount(Octave& oct) {
  auto* idx = static_cast<uint32_t*>(oct.extremaIndexBuffer.contents);
  const uint32_t count = *idx;
  *idx = 0;
  return static_cast<int>(
      std::min<uint32_t>(count, static_cast<uint32_t>(extrema_capacity_)));
}

// ---------------------------------------------------------------------------
// EncodeInterpolateKeypoints
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::EncodeInterpolateKeypoints(
    id<MTLComputeCommandEncoder> enc, Octave& oct, int extremaCount) {
  // The extrema output buffer doubles as the interpolation input buffer.
  static_assert(sizeof(SIFTExtremaResult) ==
                    sizeof(SIFTInterpolateInputKeypoint),
                "Extrema/interpolate keypoint ABI mismatch");
  static_assert(offsetof(SIFTExtremaResult, x) ==
                        offsetof(SIFTInterpolateInputKeypoint, x) &&
                    offsetof(SIFTExtremaResult, y) ==
                        offsetof(SIFTInterpolateInputKeypoint, y) &&
                    offsetof(SIFTExtremaResult, scale) ==
                        offsetof(SIFTInterpolateInputKeypoint, scale),
                "Extrema/interpolate keypoint field offset mismatch");

  // Set interpolation parameters.
  auto* params = static_cast<SIFTInterpolateParameters*>(
      oct.interpolateParamsBuffer.contents);
  params->dogThreshold = options_.peak_threshold;
  params->maxIterations = 5;
  params->maxOffset = 0.6f;
  params->width = static_cast<int32_t>(oct.width);
  params->height = static_cast<int32_t>(oct.height);
  params->octaveDelta = oct.delta;
  params->edgeThreshold = options_.edge_threshold;
  params->numberOfScales = static_cast<int32_t>(oct.num_scales);

  [enc setComputePipelineState:siftInterpolatePipeline_];
  [enc setBuffer:oct.interpolateOutputBuffer offset:0 atIndex:0];
  [enc setBuffer:oct.extremaOutputBuffer offset:0 atIndex:1];
  [enc setBuffer:oct.interpolateParamsBuffer offset:0 atIndex:2];
  [enc setTexture:oct.differenceTextures atIndex:0];

  NSUInteger maxThreads =
      siftInterpolatePipeline_.maxTotalThreadsPerThreadgroup;
  MTLSize tg = {maxThreads, 1, 1};
  MTLSize gridSize = {(NSUInteger)extremaCount, 1, 1};
  [enc dispatchThreads:gridSize threadsPerThreadgroup:tg];
}

// ---------------------------------------------------------------------------
// ReadInterpolatedKeypoints
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::ReadInterpolatedKeypoints(
    Octave& oct, int extremaCount, std::vector<DetectedKeypoint>* keypoints) {
  keypoints->clear();
  auto* interpOut = static_cast<SIFTInterpolateOutputKeypoint*>(
      oct.interpolateOutputBuffer.contents);
  const float sigmaRatio = oct.sigmas[1] / oct.sigmas[0];

  for (int k = 0; k < extremaCount; ++k) {
    auto& p = interpOut[k];
    if (!p.converged) continue;
    if (p.scale < 0 || p.scale >= static_cast<int32_t>(oct.sigmas.size()) ||
        !std::isfinite(p.absoluteX) || !std::isfinite(p.absoluteY) ||
        !std::isfinite(p.subScale)) {
      continue;
    }

    DetectedKeypoint detected;
    detected.keypoint.x = p.absoluteX;
    detected.keypoint.y = p.absoluteY;
    detected.keypoint.sigma =
        oct.sigmas[p.scale] * std::pow(sigmaRatio, p.subScale);
    if (!std::isfinite(detected.keypoint.sigma) ||
        detected.keypoint.sigma <= 0.0f) {
      continue;
    }
    detected.keypoint.orientation = 0; // Set during orientation pass.
    detected.scale = p.scale;
    detected.sub_scale = p.subScale;
    keypoints->push_back(detected);
  }
}

// ---------------------------------------------------------------------------
// PrepareOrientationInputs
// ---------------------------------------------------------------------------
int SiftMetalExtractorImpl::PrepareOrientationInputs(
    Octave& oct, const std::vector<DetectedKeypoint>& keypoints) {
  float delta = oct.delta;
  float lambda = 1.5f;
  float orientThreshold = 0.8f;

  auto* params =
      static_cast<SIFTOrientationParameters*>(oct.orientationParamsBuffer.contents);
  params->delta = delta;
  params->lambda = lambda;
  params->orientationThreshold = orientThreshold;
  params->width = static_cast<int32_t>(oct.width);
  params->height = static_cast<int32_t>(oct.height);

  auto* orientIn = static_cast<SIFTOrientationKeypoint*>(
      oct.orientationInputBuffer.contents);

  int validCount = 0;
  const int num_keypoints = static_cast<int>(keypoints.size());
  for (int k = 0; k < num_keypoints && validCount < keypoint_capacity_; ++k) {
    const auto& detected = keypoints[k];
    const auto& kp = detected.keypoint;
    const int x = static_cast<int>(std::round(kp.x / delta));
    const int y = static_cast<int>(std::round(kp.y / delta));
    if (x < 1 || y < 1 || x >= oct.width - 1 || y >= oct.height - 1) {
      continue;
    }

    orientIn[validCount].index = static_cast<int32_t>(k);
    orientIn[validCount].absoluteX = kp.x;
    orientIn[validCount].absoluteY = kp.y;
    orientIn[validCount].scale = static_cast<int32_t>(detected.scale);
    orientIn[validCount].sigma = kp.sigma;
    ++validCount;
  }
  return validCount;
}

// ---------------------------------------------------------------------------
// EncodeOrientations
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::EncodeOrientations(
    id<MTLComputeCommandEncoder> enc, Octave& oct, int count) {
  [enc setComputePipelineState:siftOrientationPipeline_];
  [enc setBuffer:oct.orientationOutputBuffer offset:0 atIndex:0];
  [enc setBuffer:oct.orientationInputBuffer offset:0 atIndex:1];
  [enc setBuffer:oct.orientationParamsBuffer offset:0 atIndex:2];
  [enc setTexture:oct.gaussianTextures atIndex:0];

  // One threadgroup per keypoint; threads split the sampling window.
  MTLSize tg = {SIFT_ORIENTATION_THREADS, 1, 1};
  MTLSize grid = {(NSUInteger)count, 1, 1};
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

// ---------------------------------------------------------------------------
// ReadOrientations
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::ReadOrientations(
    Octave& oct, int validCount,
    const std::vector<DetectedKeypoint>& keypoints,
    std::vector<std::pair<int, float>>* oriented) {
  oriented->clear();
  auto* orientOut = static_cast<SIFTOrientationResult*>(
      oct.orientationOutputBuffer.contents);
  for (int k = 0; k < validCount; ++k) {
    auto& res = orientOut[k];
    int kpIdx = static_cast<int>(res.keypoint);
    if (kpIdx < 0 || kpIdx >= static_cast<int>(keypoints.size())) {
      continue;
    }
    int count = static_cast<int>(res.count);
    int maxOrient = options_.upright ? 1 : options_.max_num_orientations;
    count = std::min({std::max(count, 0),
                      maxOrient,
                      SIFT_ORIENTATION_HISTOGRAM_BINS});
    float* oris = reinterpret_cast<float*>(&res.orientations);
    for (int i = 0; i < count; ++i) {
      float theta = options_.upright ? 0.0f : oris[i];
      if (!std::isfinite(theta)) {
        continue;
      }
      oriented->emplace_back(kpIdx, theta);
    }
  }
}

// ---------------------------------------------------------------------------
// PrepareDescriptorInputs
// ---------------------------------------------------------------------------
int SiftMetalExtractorImpl::PrepareDescriptorInputs(
    Octave& oct, const std::vector<DetectedKeypoint>& keypoints,
    const std::vector<std::pair<int, float>>& oriented) {
  const int count = std::min((int)oriented.size(), descriptor_capacity_);
  if (count == 0) return 0;

  auto* params =
      static_cast<SIFTDescriptorParameters*>(oct.descriptorParamsBuffer.contents);
  params->delta = oct.delta;
  params->scalesPerOctave = static_cast<int32_t>(oct.num_scales);
  params->width = static_cast<int32_t>(oct.width);
  params->height = static_cast<int32_t>(oct.height);

  auto* descIn =
      static_cast<SIFTDescriptorInput*>(oct.descriptorInputBuffer.contents);
  for (int i = 0; i < count; ++i) {
    int kpIdx = oriented[i].first;
    float theta = oriented[i].second;
    const auto& detected = keypoints[kpIdx];
    const auto& kp = detected.keypoint;

    descIn[i].keypoint = static_cast<int32_t>(kpIdx);
    descIn[i].absoluteX = kp.x;
    descIn[i].absoluteY = kp.y;
    descIn[i].scale = static_cast<int32_t>(detected.scale);
    descIn[i].subScale = detected.sub_scale;
    descIn[i].theta = theta;
  }
  return count;
}

// ---------------------------------------------------------------------------
// EncodeDescriptors
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::EncodeDescriptors(
    id<MTLComputeCommandEncoder> enc, Octave& oct, int count) {
  [enc setComputePipelineState:siftDescriptorsPipeline_];
  [enc setBuffer:oct.descriptorOutputBuffer offset:0 atIndex:0];
  [enc setBuffer:oct.descriptorInputBuffer offset:0 atIndex:1];
  [enc setBuffer:oct.descriptorParamsBuffer offset:0 atIndex:2];
  [enc setTexture:oct.gaussianTextures atIndex:0];

  // One threadgroup per descriptor; one thread per spatial histogram cell.
  MTLSize tg = {SIFT_DESCRIPTOR_THREADS, 1, 1};
  MTLSize grid = {(NSUInteger)count, 1, 1};
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

// ---------------------------------------------------------------------------
// ReadDescriptors
// ---------------------------------------------------------------------------
void SiftMetalExtractorImpl::ReadDescriptors(
    Octave& oct, int count, const std::vector<DetectedKeypoint>& keypoints,
    const std::vector<std::pair<int, float>>& oriented,
    ExtractResult* result) {
  auto* descOut = static_cast<SIFTDescriptorResult*>(
      oct.descriptorOutputBuffer.contents);
  for (int i = 0; i < count; ++i) {
    auto& dr = descOut[i];
    if (!dr.valid) continue;

    int kpIdx = oriented[i].first;
    if (kpIdx < 0 || kpIdx >= static_cast<int>(keypoints.size()) ||
        dr.keypoint != kpIdx || !std::isfinite(dr.theta)) {
      continue;
    }

    bool valid_descriptor = true;
    for (int j = 0; j < 128; ++j) {
      if (!std::isfinite(dr.features[j]) || dr.features[j] < 0.0f) {
        valid_descriptor = false;
        break;
      }
    }
    if (!valid_descriptor) {
      continue;
    }

    const auto& kp = keypoints[kpIdx].keypoint;

    Keypoint finalKp;
    finalKp.x = kp.x + 0.5f;
    finalKp.y = kp.y + 0.5f;
    finalKp.sigma = kp.sigma;
    finalKp.orientation = dr.theta;
    result->keypoints.push_back(finalKp);

    result->descriptors.insert(
        result->descriptors.end(), dr.features, dr.features + 128);
  }
}

// ===========================================================================
// Public API
// ===========================================================================

SiftMetalExtractor::SiftMetalExtractor()
    : impl_(std::make_unique<SiftMetalExtractorImpl>()) {}

SiftMetalExtractor::~SiftMetalExtractor() = default;

bool SiftMetalExtractor::Init(const Options& options,
                              int initial_w,
                              int initial_h,
                              const std::string& metallib_path) {
  @autoreleasepool {
    return impl_->Init(options, initial_w, initial_h, metallib_path);
  }
}

bool SiftMetalExtractor::Extract(const uint8_t* data, int w, int h,
                                  ExtractResult* result) {
  @autoreleasepool {
    return impl_->Extract(data, w, h, result);
  }
}

SiftMetalMatcher::SiftMetalMatcher()
    : impl_(std::make_unique<SiftMetalMatcherImpl>()) {}

SiftMetalMatcher::~SiftMetalMatcher() = default;

bool SiftMetalMatcher::Init(const std::string& metallib_path,
                            size_t descriptor_cache_max_bytes) {
  @autoreleasepool {
    return impl_->Init(metallib_path, descriptor_cache_max_bytes);
  }
}

bool SiftMetalMatcher::Match(const uint8_t* descriptors1,
                             int num_descriptors1,
                             const uint8_t* descriptors2,
                             int num_descriptors2,
                             const MatchOptions& options,
                             std::vector<MatchResult>* matches,
                             uint64_t cache_key1,
                             uint64_t cache_key2) {
  @autoreleasepool {
    return impl_->Match(descriptors1,
                        num_descriptors1,
                        nullptr,
                        descriptors2,
                        num_descriptors2,
                        nullptr,
                        options,
                        MatchGuidedGeometry::NONE,
                        /*keypoint_stride=*/0,
                        nullptr,
                        0.0f,
                        matches,
                        cache_key1,
                        cache_key2);
  }
}

bool SiftMetalMatcher::MatchGuided(const uint8_t* descriptors1,
                                   int num_descriptors1,
                                   const MatchKeypoint* keypoints1,
                                   const uint8_t* descriptors2,
                                   int num_descriptors2,
                                   const MatchKeypoint* keypoints2,
                                   const MatchOptions& options,
                                   MatchGuidedGeometry guided_geometry,
                                   const float matrix[9],
                                   float max_residual,
                                   std::vector<MatchResult>* matches,
                                   uint64_t cache_key1,
                                   uint64_t cache_key2) {
  @autoreleasepool {
    return impl_->Match(descriptors1,
                        num_descriptors1,
                        keypoints1,
                        descriptors2,
                        num_descriptors2,
                        keypoints2,
                        options,
                        guided_geometry,
                        sizeof(MatchKeypoint),
                        matrix,
                        max_residual,
                        matches,
                        cache_key1,
                        cache_key2);
  }
}

bool SiftMetalMatcher::MatchGuidedTangent(
    const uint8_t* descriptors1,
    int num_descriptors1,
    const MatchCamRayWithJac* cam_rays1,
    const uint8_t* descriptors2,
    int num_descriptors2,
    const MatchCamRayWithJac* cam_rays2,
    const MatchOptions& options,
    const float essential_matrix[9],
    float max_residual,
    std::vector<MatchResult>* matches,
    uint64_t cache_key1,
    uint64_t cache_key2) {
  @autoreleasepool {
    return impl_->Match(descriptors1,
                        num_descriptors1,
                        cam_rays1,
                        descriptors2,
                        num_descriptors2,
                        cam_rays2,
                        options,
                        MatchGuidedGeometry::TANGENT_EPIPOLAR,
                        sizeof(MatchCamRayWithJac),
                        essential_matrix,
                        max_residual,
                        matches,
                        cache_key1,
                        cache_key2);
  }
}

}  // namespace sift_metal
