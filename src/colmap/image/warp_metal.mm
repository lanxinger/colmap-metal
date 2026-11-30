// Copyright (c), ETH Zurich and UNC Chapel Hill.
// All rights reserved.

#include "colmap/image/warp_metal.h"

#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>

#ifndef IMAGE_WARP_METALLIB_PATH
#define IMAGE_WARP_METALLIB_PATH ""
#endif

namespace colmap::internal {
namespace {

constexpr size_t kMaxRemapCacheEntries = 8;
constexpr size_t kMaxRemapCacheBytes = 160 * 1024 * 1024;
constexpr size_t kMaxWeightCacheEntries = 16;
constexpr size_t kNumExecutionSlots = 3;

bool MetalResizeDisabled() {
  // Diagnostic escape hatch for quality comparisons and driver workarounds.
  const char* value = std::getenv("COLMAP_DISABLE_METAL_RESIZE");
  return value != nullptr && std::string_view(value) != "0";
}

struct SourceCoordinate {
  float x;
  float y;
};

static_assert(sizeof(SourceCoordinate) == 2 * sizeof(float));

struct WarpImageParameters {
  uint32_t source_width;
  uint32_t source_height;
  uint32_t target_width;
  uint32_t target_height;
};

static_assert(sizeof(WarpImageParameters) == 4 * sizeof(uint32_t));

struct AnalyticToPinholeParameters {
  float target_inv_fx;
  float target_inv_fy;
  float target_cx;
  float target_cy;
  float source_fx;
  float source_fy;
  float source_cx;
  float source_cy;
  float d[8];
  uint32_t model_type;
};

static_assert(sizeof(AnalyticToPinholeParameters) == 17 * sizeof(float));

struct ResizeImageParameters {
  uint32_t source_width;
  uint32_t source_height;
  uint32_t target_width;
  uint32_t target_height;
  uint32_t radius;
};

static_assert(sizeof(ResizeImageParameters) == 5 * sizeof(uint32_t));

const char* ErrorDescription(NSError* error) {
  return error != nil && error.localizedDescription != nil
             ? error.localizedDescription.UTF8String
             : "unknown error";
}

bool CheckedMultiplySize(size_t a, size_t b, size_t* out) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
    return false;
  }
  *out = a * b;
  return true;
}

void AddMetalLibraryCandidate(NSMutableArray<NSString*>* paths, NSString* path) {
  if (path.length > 0 && ![paths containsObject:path]) {
    [paths addObject:path];
  }
}

NSArray<NSString*>* MetalLibraryCandidatePaths() {
  NSMutableArray<NSString*>* paths = [NSMutableArray array];
  AddMetalLibraryCandidate(
      paths, [[NSBundle mainBundle] pathForResource:@"image_warp" ofType:@"metallib"]);

  Dl_info image_info;
  if (dladdr(reinterpret_cast<const void*>(&MetalLibraryCandidatePaths), &image_info) != 0 &&
      image_info.dli_fname != nullptr) {
    NSString* image_path = [[NSString stringWithUTF8String:image_info.dli_fname]
        stringByResolvingSymlinksInPath];
    NSString* image_dir = [image_path stringByDeletingLastPathComponent];
    AddMetalLibraryCandidate(paths,
                             [image_dir stringByAppendingPathComponent:@"image_warp.metallib"]);
    AddMetalLibraryCandidate(
        paths, [image_dir stringByAppendingPathComponent:@"Resources/image_warp.metallib"]);
    AddMetalLibraryCandidate(
        paths, [image_dir stringByAppendingPathComponent:@"../Resources/image_warp.metallib"]);
    AddMetalLibraryCandidate(
        paths, [image_dir stringByAppendingPathComponent:@"../lib/image_warp.metallib"]);
  }

  AddMetalLibraryCandidate(paths, [NSString stringWithUTF8String:IMAGE_WARP_METALLIB_PATH]);
  return paths;
}

std::string RemapCacheKey(const Camera& source_camera, const Camera& scaled_target_camera) {
  std::string key;
  const auto append_bytes = [&key](const auto& value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  const auto append_camera = [&key, &append_bytes](const Camera& camera) {
    append_bytes(camera.model_id);
    append_bytes(camera.width);
    append_bytes(camera.height);
    const size_t num_params = camera.params.size();
    append_bytes(num_params);
    for (const double param : camera.params) {
      const double normalized = (param == 0.0) ? 0.0 : param;
      append_bytes(normalized);
    }
  };
  append_camera(source_camera);
  append_camera(scaled_target_camera);
  return key;
}

bool AllFiniteParams(const std::vector<double>& params) {
  return std::all_of(
      params.begin(), params.end(), [](double v) { return std::isfinite(v); });
}

bool TryBuildAnalyticToPinholeParams(const Camera& source_camera,
                                    const Camera& target_camera,
                                    AnalyticToPinholeParameters* out) {
  if (!AllFiniteParams(source_camera.params) || !AllFiniteParams(target_camera.params)) {
    return false;
  }

  double target_fx = 0.0;
  double target_fy = 0.0;
  double target_cx = 0.0;
  double target_cy = 0.0;
  if (target_camera.model_id == CameraModelId::kSimplePinhole) {
    target_fx = target_camera.params[0];
    target_fy = target_camera.params[0];
    target_cx = target_camera.params[1];
    target_cy = target_camera.params[2];
  } else if (target_camera.model_id == CameraModelId::kPinhole) {
    target_fx = target_camera.params[0];
    target_fy = target_camera.params[1];
    target_cx = target_camera.params[2];
    target_cy = target_camera.params[3];
  } else {
    return false;
  }
  if (target_fx == 0.0 || target_fy == 0.0) {
    return false;
  }

  std::memset(out, 0, sizeof(*out));
  out->target_inv_fx = static_cast<float>(1.0 / target_fx);
  out->target_inv_fy = static_cast<float>(1.0 / target_fy);
  out->target_cx = static_cast<float>(target_cx);
  out->target_cy = static_cast<float>(target_cy);

  const auto& sp = source_camera.params;
  switch (source_camera.model_id) {
    case CameraModelId::kSimplePinhole:
      out->model_type = 0;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[0]);
      out->source_cx = static_cast<float>(sp[1]);
      out->source_cy = static_cast<float>(sp[2]);
      return true;
    case CameraModelId::kPinhole:
      out->model_type = 0;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[1]);
      out->source_cx = static_cast<float>(sp[2]);
      out->source_cy = static_cast<float>(sp[3]);
      return true;
    case CameraModelId::kSimpleRadial:
      out->model_type = 1;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[0]);
      out->source_cx = static_cast<float>(sp[1]);
      out->source_cy = static_cast<float>(sp[2]);
      out->d[0] = static_cast<float>(sp[3]);
      return true;
    case CameraModelId::kRadial:
      out->model_type = 1;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[0]);
      out->source_cx = static_cast<float>(sp[1]);
      out->source_cy = static_cast<float>(sp[2]);
      out->d[0] = static_cast<float>(sp[3]);
      out->d[1] = static_cast<float>(sp[4]);
      return true;
    case CameraModelId::kOpenCV:
      out->model_type = 2;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[1]);
      out->source_cx = static_cast<float>(sp[2]);
      out->source_cy = static_cast<float>(sp[3]);
      for (int i = 0; i < 4; ++i) {
        out->d[i] = static_cast<float>(sp[4 + i]);
      }
      return true;
    case CameraModelId::kFullOpenCV:
      out->model_type = 3;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[1]);
      out->source_cx = static_cast<float>(sp[2]);
      out->source_cy = static_cast<float>(sp[3]);
      for (int i = 0; i < 8; ++i) {
        out->d[i] = static_cast<float>(sp[4 + i]);
      }
      return true;
    case CameraModelId::kSimpleFisheye:
      out->model_type = 4;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[0]);
      out->source_cx = static_cast<float>(sp[1]);
      out->source_cy = static_cast<float>(sp[2]);
      return true;
    case CameraModelId::kFisheye:
      out->model_type = 4;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[1]);
      out->source_cx = static_cast<float>(sp[2]);
      out->source_cy = static_cast<float>(sp[3]);
      return true;
    case CameraModelId::kSimpleRadialFisheye:
      out->model_type = 4;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[0]);
      out->source_cx = static_cast<float>(sp[1]);
      out->source_cy = static_cast<float>(sp[2]);
      out->d[0] = static_cast<float>(sp[3]);
      return true;
    case CameraModelId::kRadialFisheye:
      out->model_type = 4;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[0]);
      out->source_cx = static_cast<float>(sp[1]);
      out->source_cy = static_cast<float>(sp[2]);
      out->d[0] = static_cast<float>(sp[3]);
      out->d[1] = static_cast<float>(sp[4]);
      return true;
    case CameraModelId::kOpenCVFisheye:
      out->model_type = 4;
      out->source_fx = static_cast<float>(sp[0]);
      out->source_fy = static_cast<float>(sp[1]);
      out->source_cx = static_cast<float>(sp[2]);
      out->source_cy = static_cast<float>(sp[3]);
      for (int i = 0; i < 4; ++i) {
        out->d[i] = static_cast<float>(sp[4 + i]);
      }
      return true;
    default:
      return false;
  }
}

void Dispatch2D(id<MTLComputeCommandEncoder> encoder,
                id<MTLComputePipelineState> pipeline,
                const size_t width,
                const size_t height) {
  const NSUInteger block_w = 16;
  const NSUInteger block_h = std::min<NSUInteger>(
      16, std::max<NSUInteger>(1, pipeline.maxTotalThreadsPerThreadgroup / block_w));
  const MTLSize group_size = MTLSizeMake(block_w, block_h, 1);
  const MTLSize grid_size = MTLSizeMake(
      (width + block_w - 1) / block_w, (height + block_h - 1) / block_h, 1);
  [encoder setComputePipelineState:pipeline];
  [encoder dispatchThreadgroups:grid_size threadsPerThreadgroup:group_size];
}

struct CachedRemap {
  std::string key;
  id<MTLBuffer> buffer = nil;
  size_t num_bytes = 0;
  uint64_t last_used = 0;
};

struct CachedWeights {
  size_t source_length = 0;
  size_t target_length = 0;
  size_t radius = 0;
  id<MTLBuffer> buffer = nil;
  uint64_t last_used = 0;
};

struct ExecutionSlot {
  id<MTLBuffer> input_buffer = nil;
  size_t input_capacity = 0;
  id<MTLBuffer> output_buffer = nil;
  size_t output_capacity = 0;
  id<MTLBuffer> warp_private_buffer = nil;
  size_t warp_private_capacity = 0;
  id<MTLBuffer> resize_intermediate_buffer = nil;
  size_t resize_intermediate_capacity = 0;
  id<MTLBuffer> resize_output_buffer = nil;
  size_t resize_output_capacity = 0;

  void Clear() {
    input_buffer = nil;
    input_capacity = 0;
    output_buffer = nil;
    output_capacity = 0;
    warp_private_buffer = nil;
    warp_private_capacity = 0;
    resize_intermediate_buffer = nil;
    resize_intermediate_capacity = 0;
    resize_output_buffer = nil;
    resize_output_capacity = 0;
  }
};

struct PipelineSet {
  id<MTLComputePipelineState> warp_bilinear = nil;
  id<MTLComputePipelineState> warp_analytic = nil;
  id<MTLComputePipelineState> resize_horiz = nil;
  id<MTLComputePipelineState> resize_horiz_uchar = nil;
  id<MTLComputePipelineState> resize_vert = nil;
  id<MTLComputePipelineState> resize_vert_from_uchar = nil;
};

class MetalImageWarper {
 public:
  MetalImageWarper() {
    for (size_t i = 0; i < slots_.size(); ++i) {
      free_slots_.push_back(i);
    }
  }

  void ClearCache() {
    @autoreleasepool {
      {
        std::lock_guard<std::mutex> lock(remap_cache_mutex_);
        remap_cache_.clear();
        remap_cache_bytes_ = 0;
      }
      {
        std::lock_guard<std::mutex> lock(weight_cache_mutex_);
        weight_cache_.clear();
      }
      {
        std::unique_lock<std::mutex> lock(pool_mutex_);
        pool_cv_.wait(lock, [this]() { return free_slots_.size() == slots_.size(); });
        for (ExecutionSlot& slot : slots_) {
          slot.Clear();
        }
      }
    }
  }

  bool Warp(const WarpImageOptions& options,
            const Camera& source_camera,
            const Camera& target_camera,
            const Bitmap& source_image,
            Bitmap* target_image) {
    @autoreleasepool {
      constexpr size_t kMaxInt =
          static_cast<size_t>(std::numeric_limits<int>::max());
      const int channels_int = source_image.Channels();
      if ((channels_int != 1 && channels_int != 3) ||
          options.interpolation != WarpImageOptions::Interpolation::kBilinear ||
          !(options.direct_warp_min_scale >= 0.0) || source_camera.width == 0 ||
          source_camera.height == 0 || target_camera.width == 0 ||
          target_camera.height == 0 ||
          !ExistsCameraModelWithId(source_camera.model_id) ||
          !ExistsCameraModelWithId(target_camera.model_id) ||
          source_camera.params.size() !=
              CameraModelNumParams(source_camera.model_id) ||
          target_camera.params.size() !=
              CameraModelNumParams(target_camera.model_id) ||
          source_camera.width > kMaxInt || source_camera.height > kMaxInt ||
          target_camera.width > kMaxInt || target_camera.height > kMaxInt) {
        return false;
      }
      if (!Initialize()) {
        return false;
      }

      const bool warp_directly =
          (target_camera.width == source_camera.width &&
           target_camera.height == source_camera.height) ||
          std::min(static_cast<double>(target_camera.width) /
                       static_cast<double>(source_camera.width),
                   static_cast<double>(target_camera.height) /
                       static_cast<double>(source_camera.height)) >=
              options.direct_warp_min_scale;

      Camera warp_target_camera = target_camera;
      if (!warp_directly) {
        warp_target_camera.Rescale(source_camera.width, source_camera.height);
      }

      size_t warp_pixel_count = 0;
      size_t warp_output_num_bytes = 0;
      size_t target_pixel_count = 0;
      size_t target_num_bytes = 0;
      const size_t channels = static_cast<size_t>(channels_int);
      if (!CheckedMultiplySize(warp_target_camera.width,
                               warp_target_camera.height,
                               &warp_pixel_count) ||
          !CheckedMultiplySize(
              warp_pixel_count, channels, &warp_output_num_bytes) ||
          !CheckedMultiplySize(
              target_camera.width, target_camera.height, &target_pixel_count) ||
          !CheckedMultiplySize(target_pixel_count, channels, &target_num_bytes) ||
          warp_output_num_bytes > kMaxInt || target_num_bytes > kMaxInt) {
        return false;
      }

      AnalyticToPinholeParameters analytic_params{};
      const bool project_on_gpu = TryBuildAnalyticToPinholeParams(
          source_camera, warp_target_camera, &analytic_params);
      std::shared_ptr<CachedRemap> remap;
      if (!project_on_gpu) {
        remap = GetOrCreateRemap(source_camera, warp_target_camera);
        if (!remap) {
          return false;
        }
      }

      const bool do_horiz = target_camera.width < warp_target_camera.width;
      const bool do_vert = target_camera.height < warp_target_camera.height;
      const bool resize_with_metal =
          !warp_directly && !MetalResizeDisabled() &&
          target_camera.width <= warp_target_camera.width &&
          target_camera.height <= warp_target_camera.height &&
          (do_horiz || do_vert);

      std::shared_ptr<CachedWeights> horiz_weights;
      std::shared_ptr<CachedWeights> vert_weights;
      size_t resize_intermediate_num_bytes = 0;
      if (resize_with_metal) {
        if (do_horiz) {
          horiz_weights = GetOrCreateWeights(
              warp_target_camera.width, target_camera.width);
          if (!horiz_weights) {
            return false;
          }
        }
        if (do_vert) {
          vert_weights = GetOrCreateWeights(
              warp_target_camera.height, target_camera.height);
          if (!vert_weights) {
            return false;
          }
        }
        if (do_horiz && do_vert) {
          size_t intermediate_pixels = 0;
          size_t intermediate_elements = 0;
          if (!CheckedMultiplySize(target_camera.width,
                                   warp_target_camera.height,
                                   &intermediate_pixels) ||
              !CheckedMultiplySize(
                  intermediate_pixels, channels, &intermediate_elements) ||
              !CheckedMultiplySize(intermediate_elements,
                                   sizeof(float),
                                   &resize_intermediate_num_bytes)) {
            return false;
          }
        }
      }

      Bitmap result(static_cast<int>(warp_directly || resize_with_metal
                                         ? target_camera.width
                                         : warp_target_camera.width),
                    static_cast<int>(warp_directly || resize_with_metal
                                         ? target_camera.height
                                         : warp_target_camera.height),
                    source_image.IsRGB());
      const size_t source_num_bytes = source_image.NumBytes();
      const PipelineSet& pipelines =
          channels == 1 ? pipelines_1ch_ : pipelines_3ch_;

      Timer gpu_timer;
      {
        SlotLease lease(this);
        ExecutionSlot& slot = slots_[lease.Index()];
        gpu_timer.Start();

        if (!EnsureSlotBuffers(slot,
                               source_num_bytes,
                               warp_output_num_bytes,
                               resize_with_metal,
                               resize_intermediate_num_bytes,
                               target_num_bytes)) {
          return false;
        }

        std::memcpy(slot.input_buffer.contents,
                    source_image.RowMajorData().data(),
                    source_num_bytes);

        id<MTLCommandBuffer> command_buffer = [command_queue_ commandBuffer];
        id<MTLComputeCommandEncoder> encoder =
            [command_buffer computeCommandEncoder];
        if (!command_buffer || !encoder) {
          return false;
        }

        const WarpImageParameters params = {
            static_cast<uint32_t>(source_camera.width),
            static_cast<uint32_t>(source_camera.height),
            static_cast<uint32_t>(warp_target_camera.width),
            static_cast<uint32_t>(warp_target_camera.height),
        };
        id<MTLBuffer> warp_dest_buffer =
            resize_with_metal ? slot.warp_private_buffer : slot.output_buffer;

        id<MTLComputePipelineState> warp_pipeline = nil;
        if (project_on_gpu) {
          warp_pipeline = pipelines.warp_analytic;
          [encoder setBuffer:slot.input_buffer offset:0 atIndex:0];
          [encoder setBuffer:warp_dest_buffer offset:0 atIndex:1];
          [encoder setBytes:&params length:sizeof(params) atIndex:2];
          [encoder setBytes:&analytic_params
                     length:sizeof(analytic_params)
                    atIndex:3];
        } else {
          warp_pipeline = pipelines.warp_bilinear;
          [encoder setBuffer:slot.input_buffer offset:0 atIndex:0];
          [encoder setBuffer:remap->buffer offset:0 atIndex:1];
          [encoder setBuffer:warp_dest_buffer offset:0 atIndex:2];
          [encoder setBytes:&params length:sizeof(params) atIndex:3];
        }
        Dispatch2D(encoder,
                   warp_pipeline,
                   warp_target_camera.width,
                   warp_target_camera.height);

        if (resize_with_metal) {
          if (do_horiz && do_vert) {
            const ResizeImageParameters horizontal_params = {
                static_cast<uint32_t>(warp_target_camera.width),
                static_cast<uint32_t>(warp_target_camera.height),
                static_cast<uint32_t>(target_camera.width),
                static_cast<uint32_t>(target_camera.height),
                static_cast<uint32_t>(horiz_weights->radius),
            };
            [encoder setBuffer:slot.warp_private_buffer offset:0 atIndex:0];
            [encoder setBuffer:slot.resize_intermediate_buffer
                        offset:0
                       atIndex:1];
            [encoder setBuffer:horiz_weights->buffer offset:0 atIndex:2];
            [encoder setBytes:&horizontal_params
                       length:sizeof(horizontal_params)
                      atIndex:3];
            Dispatch2D(encoder,
                       pipelines.resize_horiz,
                       target_camera.width,
                       warp_target_camera.height);

            ResizeImageParameters vertical_params = horizontal_params;
            vertical_params.radius = static_cast<uint32_t>(vert_weights->radius);
            [encoder setBuffer:slot.resize_intermediate_buffer
                        offset:0
                       atIndex:0];
            [encoder setBuffer:slot.resize_output_buffer offset:0 atIndex:1];
            [encoder setBuffer:vert_weights->buffer offset:0 atIndex:2];
            [encoder setBytes:&vertical_params
                       length:sizeof(vertical_params)
                      atIndex:3];
            Dispatch2D(encoder,
                       pipelines.resize_vert,
                       target_camera.width,
                       target_camera.height);
          } else if (do_horiz) {
            const ResizeImageParameters horizontal_params = {
                static_cast<uint32_t>(warp_target_camera.width),
                static_cast<uint32_t>(warp_target_camera.height),
                static_cast<uint32_t>(target_camera.width),
                static_cast<uint32_t>(target_camera.height),
                static_cast<uint32_t>(horiz_weights->radius),
            };
            [encoder setBuffer:slot.warp_private_buffer offset:0 atIndex:0];
            [encoder setBuffer:slot.resize_output_buffer offset:0 atIndex:1];
            [encoder setBuffer:horiz_weights->buffer offset:0 atIndex:2];
            [encoder setBytes:&horizontal_params
                       length:sizeof(horizontal_params)
                      atIndex:3];
            Dispatch2D(encoder,
                       pipelines.resize_horiz_uchar,
                       target_camera.width,
                       warp_target_camera.height);
          } else {
            const ResizeImageParameters vertical_params = {
                static_cast<uint32_t>(warp_target_camera.width),
                static_cast<uint32_t>(warp_target_camera.height),
                static_cast<uint32_t>(target_camera.width),
                static_cast<uint32_t>(target_camera.height),
                static_cast<uint32_t>(vert_weights->radius),
            };
            [encoder setBuffer:slot.warp_private_buffer offset:0 atIndex:0];
            [encoder setBuffer:slot.resize_output_buffer offset:0 atIndex:1];
            [encoder setBuffer:vert_weights->buffer offset:0 atIndex:2];
            [encoder setBytes:&vertical_params
                       length:sizeof(vertical_params)
                      atIndex:3];
            Dispatch2D(encoder,
                       pipelines.resize_vert_from_uchar,
                       target_camera.width,
                       target_camera.height);
          }
        }

        [encoder endEncoding];
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) {
          LOG(ERROR) << "Metal image warp failed: "
                     << ErrorDescription(command_buffer.error);
          return false;
        }

        const id<MTLBuffer> result_buffer =
            resize_with_metal ? slot.resize_output_buffer : slot.output_buffer;
        std::memcpy(
            result.RowMajorData().data(), result_buffer.contents, result.NumBytes());
      }

      VLOG(1) << "METAL_WARP width=" << warp_target_camera.width
              << " height=" << warp_target_camera.height
              << " channels=" << channels
              << " warp_directly=" << warp_directly
              << " resize_on_gpu=" << resize_with_metal
              << " projection_on_gpu=" << project_on_gpu
              << " dispatch_and_copy_s=" << gpu_timer.ElapsedSeconds();

      if (!warp_directly && !resize_with_metal &&
          (target_camera.width != warp_target_camera.width ||
           target_camera.height != warp_target_camera.height)) {
        result.Rescale(target_camera.width, target_camera.height);
      }
      *target_image = std::move(result);
      return true;
    }
  }

 private:
  class SlotLease {
   public:
    explicit SlotLease(MetalImageWarper* owner) : owner_(owner) {
      std::unique_lock<std::mutex> lock(owner_->pool_mutex_);
      owner_->pool_cv_.wait(
          lock, [this]() { return !owner_->free_slots_.empty(); });
      index_ = owner_->free_slots_.back();
      owner_->free_slots_.pop_back();
    }
    ~SlotLease() {
      std::lock_guard<std::mutex> lock(owner_->pool_mutex_);
      owner_->free_slots_.push_back(index_);
      owner_->pool_cv_.notify_one();
    }
    SlotLease(const SlotLease&) = delete;
    SlotLease& operator=(const SlotLease&) = delete;
    size_t Index() const { return index_; }

   private:
    MetalImageWarper* owner_;
    size_t index_ = 0;
  };

  bool CreatePipeline(NSString* name,
                      MTLFunctionConstantValues* constants,
                      id<MTLComputePipelineState> __strong* out) {
    NSError* error = nil;
    id<MTLFunction> function = [library_ newFunctionWithName:name
                                              constantValues:constants
                                                       error:&error];
    if (!function) {
      LOG(ERROR) << "Metal function " << name.UTF8String
                 << " missing: " << ErrorDescription(error);
      return false;
    }
    id<MTLComputePipelineState> pipeline =
        [device_ newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) {
      LOG(ERROR) << "Failed to create Metal pipeline " << name.UTF8String
                 << ": " << ErrorDescription(error);
      return false;
    }
    *out = pipeline;
    return true;
  }

  bool CreatePipelineSet(uint32_t channels, PipelineSet* set) {
    MTLFunctionConstantValues* constants =
        [[MTLFunctionConstantValues alloc] init];
    [constants setConstantValue:&channels type:MTLDataTypeUInt atIndex:0];
    return CreatePipeline(@"warpImageBilinear", constants, &set->warp_bilinear) &&
           CreatePipeline(@"warpImageAnalyticToPinhole",
                          constants,
                          &set->warp_analytic) &&
           CreatePipeline(
               @"resizeTriangleHorizontal", constants, &set->resize_horiz) &&
           CreatePipeline(@"resizeTriangleHorizontalToUchar",
                          constants,
                          &set->resize_horiz_uchar) &&
           CreatePipeline(
               @"resizeTriangleVertical", constants, &set->resize_vert) &&
           CreatePipeline(@"resizeTriangleVerticalFromUchar",
                          constants,
                          &set->resize_vert_from_uchar);
  }

  bool Initialize() {
    std::call_once(initialize_once_, [this]() {
      @autoreleasepool {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
          return;
        }
        command_queue_ = [device_ newCommandQueue];
        if (!command_queue_) {
          return;
        }

        NSError* error = nil;
        NSFileManager* file_manager = [NSFileManager defaultManager];
        for (NSString* library_path in MetalLibraryCandidatePaths()) {
          if (![file_manager fileExistsAtPath:library_path]) {
            continue;
          }
          library_ = [device_ newLibraryWithURL:[NSURL fileURLWithPath:library_path]
                                          error:&error];
          if (library_) {
            break;
          }
        }
        if (!library_) {
          library_ = [device_ newDefaultLibrary];
        }
        if (!library_) {
          LOG(ERROR) << "Failed to load Metal image warp library: "
                     << ErrorDescription(error);
          return;
        }

        if (!CreatePipelineSet(1, &pipelines_1ch_) ||
            !CreatePipelineSet(3, &pipelines_3ch_)) {
          return;
        }
        initialized_ = true;
      }
    });
    return initialized_;
  }

  std::shared_ptr<CachedRemap> GetOrCreateRemap(const Camera& source_camera,
                                                const Camera& warp_target_camera) {
    const std::string key = RemapCacheKey(source_camera, warp_target_camera);
    {
      std::lock_guard<std::mutex> lock(remap_cache_mutex_);
      for (const auto& entry : remap_cache_) {
        if (entry->key == key) {
          entry->last_used = ++cache_tick_;
          return entry;
        }
      }
    }

    Timer build_timer;
    build_timer.Start();
    size_t pixel_count = 0;
    size_t num_bytes = 0;
    if (!CheckedMultiplySize(
            warp_target_camera.width, warp_target_camera.height, &pixel_count) ||
        !CheckedMultiplySize(pixel_count, sizeof(SourceCoordinate), &num_bytes)) {
      return nullptr;
    }
    id<MTLBuffer> buffer = [device_ newBufferWithLength:num_bytes
                                                options:MTLResourceStorageModeShared];
    if (!buffer) {
      return nullptr;
    }

    auto* coordinates = static_cast<SourceCoordinate*>(buffer.contents);
    constexpr float kInvalidCoordinate = -2.0f;
    Eigen::Vector2d image_point;
    for (size_t y = 0; y < warp_target_camera.height; ++y) {
      image_point.y() = static_cast<double>(y) + 0.5;
      for (size_t x = 0; x < warp_target_camera.width; ++x) {
        image_point.x() = static_cast<double>(x) + 0.5;
        SourceCoordinate& coordinate = coordinates[y * warp_target_camera.width + x];
        const std::optional<Eigen::Vector2d> cam_point =
            warp_target_camera.CamFromImg(image_point);
        const std::optional<Eigen::Vector2d> source_point =
            cam_point ? source_camera.ImgFromCam(cam_point->homogeneous()) : std::nullopt;
        if (source_point && std::isfinite(source_point->x()) &&
            std::isfinite(source_point->y())) {
          coordinate.x = static_cast<float>(source_point->x() - 0.5);
          coordinate.y = static_cast<float>(source_point->y() - 0.5);
        } else {
          coordinate.x = kInvalidCoordinate;
          coordinate.y = kInvalidCoordinate;
        }
      }
    }

    auto entry = std::make_shared<CachedRemap>();
    entry->key = key;
    entry->buffer = buffer;
    entry->num_bytes = num_bytes;

    if (num_bytes <= kMaxRemapCacheBytes) {
      std::lock_guard<std::mutex> lock(remap_cache_mutex_);
      for (const auto& existing : remap_cache_) {
        if (existing->key == key) {
          existing->last_used = ++cache_tick_;
          return existing;
        }
      }
      entry->last_used = ++cache_tick_;
      while (!remap_cache_.empty() &&
             (remap_cache_.size() >= kMaxRemapCacheEntries ||
              remap_cache_bytes_ + num_bytes > kMaxRemapCacheBytes)) {
        const auto oldest = std::min_element(
            remap_cache_.begin(),
            remap_cache_.end(),
            [](const auto& lhs, const auto& rhs) {
              return lhs->last_used < rhs->last_used;
            });
        remap_cache_bytes_ -= (*oldest)->num_bytes;
        remap_cache_.erase(oldest);
      }
      remap_cache_.push_back(entry);
      remap_cache_bytes_ += num_bytes;
    }

    VLOG(1) << "METAL_WARP_REMAP width=" << warp_target_camera.width
            << " height=" << warp_target_camera.height << " bytes=" << num_bytes
            << " build_s=" << build_timer.ElapsedSeconds();
    return entry;
  }

  std::shared_ptr<CachedWeights> GetOrCreateWeights(const size_t source_length,
                                                    const size_t target_length) {
    {
      std::lock_guard<std::mutex> lock(weight_cache_mutex_);
      for (const auto& entry : weight_cache_) {
        if (entry->source_length == source_length &&
            entry->target_length == target_length) {
          entry->last_used = ++weight_cache_tick_;
          return entry;
        }
      }
    }

    if (source_length == 0 || target_length == 0 ||
        source_length > std::numeric_limits<uint32_t>::max() ||
        target_length > std::numeric_limits<uint32_t>::max()) {
      return nullptr;
    }

    const float scale =
        static_cast<float>(source_length) / static_cast<float>(target_length);
    const size_t radius = static_cast<size_t>(std::ceil(scale));
    const size_t tap_count = 2 * radius + 1;
    size_t weight_count = 0;
    size_t num_bytes = 0;
    if (!CheckedMultiplySize(target_length, tap_count, &weight_count) ||
        !CheckedMultiplySize(weight_count, sizeof(float), &num_bytes) ||
        weight_count > std::numeric_limits<uint32_t>::max() ||
        radius > std::numeric_limits<uint32_t>::max()) {
      return nullptr;
    }

    id<MTLBuffer> buffer = [device_ newBufferWithLength:num_bytes
                                                options:MTLResourceStorageModeShared];
    if (!buffer) {
      return nullptr;
    }

    float* weights = static_cast<float*>(buffer.contents);
    for (size_t target_idx = 0; target_idx < target_length; ++target_idx) {
      const float source_position = (static_cast<float>(target_idx) + 0.5f) * scale;
      const float source_fraction = source_position - std::floor(source_position);
      float* row = weights + target_idx * tap_count;
      float weight_sum = 0.0f;
      for (size_t tap_idx = 0; tap_idx < tap_count; ++tap_idx) {
        const int tap = static_cast<int>(tap_idx) - static_cast<int>(radius);
        const float dist =
            std::abs((static_cast<float>(tap) - (source_fraction - 0.5f)) / scale);
        const float w = std::max(0.0f, 1.0f - dist);
        row[tap_idx] = w;
        weight_sum += w;
      }
      if (weight_sum > 0.0f && std::isfinite(weight_sum)) {
        const float inv_sum = 1.0f / weight_sum;
        for (size_t tap_idx = 0; tap_idx < tap_count; ++tap_idx) {
          row[tap_idx] *= inv_sum;
        }
      } else {
        std::fill_n(row, tap_count, 0.0f);
        row[radius] = 1.0f;
      }
    }

    auto entry = std::make_shared<CachedWeights>();
    entry->source_length = source_length;
    entry->target_length = target_length;
    entry->radius = radius;
    entry->buffer = buffer;

    std::lock_guard<std::mutex> lock(weight_cache_mutex_);
    for (const auto& existing : weight_cache_) {
      if (existing->source_length == source_length &&
          existing->target_length == target_length) {
        existing->last_used = ++weight_cache_tick_;
        return existing;
      }
    }
    entry->last_used = ++weight_cache_tick_;
    if (weight_cache_.size() >= kMaxWeightCacheEntries) {
      const auto oldest = std::min_element(
          weight_cache_.begin(),
          weight_cache_.end(),
          [](const auto& lhs, const auto& rhs) {
            return lhs->last_used < rhs->last_used;
          });
      weight_cache_.erase(oldest);
    }
    weight_cache_.push_back(entry);
    return entry;
  }

  bool EnsureBufferCapacity(id<MTLBuffer> __strong* buffer,
                            size_t* capacity,
                            const size_t required_bytes,
                            const MTLResourceOptions options) {
    if (*capacity >= required_bytes) {
      return true;
    }
    id<MTLBuffer> new_buffer = [device_ newBufferWithLength:required_bytes
                                                    options:options];
    if (!new_buffer) {
      *buffer = nil;
      *capacity = 0;
      return false;
    }
    *buffer = new_buffer;
    *capacity = required_bytes;
    return true;
  }

  bool EnsureSlotBuffers(ExecutionSlot& slot,
                         const size_t input_num_bytes,
                         const size_t warp_output_num_bytes,
                         const bool resize_with_metal,
                         const size_t resize_intermediate_num_bytes,
                         const size_t resize_output_num_bytes) {
    if (!EnsureBufferCapacity(&slot.input_buffer,
                              &slot.input_capacity,
                              input_num_bytes,
                              MTLResourceStorageModeShared)) {
      return false;
    }
    if (!resize_with_metal) {
      return EnsureBufferCapacity(&slot.output_buffer,
                                  &slot.output_capacity,
                                  warp_output_num_bytes,
                                  MTLResourceStorageModeShared);
    }
    if (!EnsureBufferCapacity(&slot.warp_private_buffer,
                              &slot.warp_private_capacity,
                              warp_output_num_bytes,
                              MTLResourceStorageModePrivate) ||
        !EnsureBufferCapacity(&slot.resize_output_buffer,
                              &slot.resize_output_capacity,
                              resize_output_num_bytes,
                              MTLResourceStorageModeShared)) {
      return false;
    }
    if (resize_intermediate_num_bytes > 0) {
      // FP16 storage caused visible error amplification after JPEG encoding.
      return EnsureBufferCapacity(&slot.resize_intermediate_buffer,
                                  &slot.resize_intermediate_capacity,
                                  resize_intermediate_num_bytes,
                                  MTLResourceStorageModePrivate);
    }
    return true;
  }

  std::once_flag initialize_once_;
  bool initialized_ = false;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> command_queue_ = nil;
  id<MTLLibrary> library_ = nil;
  PipelineSet pipelines_1ch_;
  PipelineSet pipelines_3ch_;

  std::mutex remap_cache_mutex_;
  std::vector<std::shared_ptr<CachedRemap>> remap_cache_;
  size_t remap_cache_bytes_ = 0;
  uint64_t cache_tick_ = 0;

  std::mutex weight_cache_mutex_;
  std::vector<std::shared_ptr<CachedWeights>> weight_cache_;
  uint64_t weight_cache_tick_ = 0;

  std::mutex pool_mutex_;
  std::condition_variable pool_cv_;
  std::array<ExecutionSlot, kNumExecutionSlots> slots_;
  std::vector<size_t> free_slots_;
};

MetalImageWarper& ImageWarper() {
  static MetalImageWarper warper;
  return warper;
}

}  // namespace

bool WarpImageBetweenCamerasMetal(const WarpImageOptions& options,
                                  const Camera& source_camera,
                                  const Camera& target_camera,
                                  const Bitmap& source_image,
                                  Bitmap* target_image) {
  if (source_camera.width != static_cast<size_t>(source_image.Width()) ||
      source_camera.height != static_cast<size_t>(source_image.Height()) ||
      target_image == nullptr) {
    return false;
  }
  return ImageWarper().Warp(
      options, source_camera, target_camera, source_image, target_image);
}

void ClearMetalWarpCache() {
  ImageWarper().ClearCache();
}

}  // namespace colmap::internal
