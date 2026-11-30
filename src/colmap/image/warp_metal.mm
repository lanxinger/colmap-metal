// Copyright (c), ETH Zurich and UNC Chapel Hill.
// All rights reserved.

#include "colmap/image/warp_metal.h"

#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <cmath>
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

constexpr size_t kMaxRemapCacheEntries = 2;
constexpr size_t kMaxRemapCacheBytes = 160 * 1024 * 1024;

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
  uint32_t channels;
  uint32_t pixel_count;
};

struct SimpleRadialToPinholeParameters {
  float source_focal_length;
  float source_principal_point_x;
  float source_principal_point_y;
  float source_radial;
  float target_focal_length_x;
  float target_focal_length_y;
  float target_principal_point_x;
  float target_principal_point_y;
};

static_assert(sizeof(SimpleRadialToPinholeParameters) == 8 * sizeof(float));

struct ResizeImageParameters {
  uint32_t source_width;
  uint32_t source_height;
  uint32_t target_width;
  uint32_t target_height;
  uint32_t channels;
  uint32_t radius;
  uint32_t pixel_count;
};

struct ResizeWeightParameters {
  uint32_t source_length;
  uint32_t target_length;
  uint32_t radius;
  uint32_t weight_count;
};

static_assert(sizeof(ResizeWeightParameters) == 4 * sizeof(uint32_t));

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

bool CanProjectSimpleRadialToPinholeOnGpu(const Camera& source_camera,
                                          const Camera& target_camera) {
  if (source_camera.model_id != CameraModelId::kSimpleRadial ||
      target_camera.model_id != CameraModelId::kPinhole ||
      source_camera.params.size() != 4 || target_camera.params.size() != 4) {
    return false;
  }
  const auto all_finite = [](const std::vector<double>& params) {
    return std::all_of(params.begin(), params.end(), [](double v) {
      return std::isfinite(v);
    });
  };
  return all_finite(source_camera.params) && all_finite(target_camera.params) &&
         target_camera.params[0] != 0.0 && target_camera.params[1] != 0.0;
}

struct CachedRemap {
  std::string key;
  id<MTLBuffer> buffer = nil;
  size_t num_bytes = 0;
  uint64_t last_used = 0;
};

class MetalImageWarper {
 public:
  void ClearCache() {
    @autoreleasepool {
      {
        std::lock_guard<std::mutex> lock(remap_cache_mutex_);
        remap_cache_.clear();
        remap_cache_bytes_ = 0;
      }
      {
        std::lock_guard<std::mutex> lock(execution_mutex_);
        input_buffer_ = nil;
        input_capacity_ = 0;
        output_buffer_ = nil;
        output_capacity_ = 0;
        resize_intermediate_buffer_ = nil;
        resize_intermediate_capacity_ = 0;
        resize_output_buffer_ = nil;
        resize_output_capacity_ = 0;
        horizontal_resize_weights_ = nil;
        horizontal_weights_source_length_ = 0;
        horizontal_weights_target_length_ = 0;
        horizontal_weights_radius_ = 0;
        vertical_resize_weights_ = nil;
        vertical_weights_source_length_ = 0;
        vertical_weights_target_length_ = 0;
        vertical_weights_radius_ = 0;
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
      if (options.interpolation != WarpImageOptions::Interpolation::kBilinear ||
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
      const size_t channels = static_cast<size_t>(source_image.Channels());
      if (!CheckedMultiplySize(warp_target_camera.width,
                               warp_target_camera.height,
                               &warp_pixel_count) ||
          !CheckedMultiplySize(
              warp_pixel_count, channels, &warp_output_num_bytes) ||
          !CheckedMultiplySize(
              target_camera.width, target_camera.height, &target_pixel_count) ||
          !CheckedMultiplySize(target_pixel_count, channels, &target_num_bytes) ||
          warp_pixel_count > std::numeric_limits<uint32_t>::max() ||
          target_pixel_count > std::numeric_limits<uint32_t>::max() ||
          warp_output_num_bytes > kMaxInt || target_num_bytes > kMaxInt) {
        return false;
      }

      const bool project_on_gpu = CanProjectSimpleRadialToPinholeOnGpu(
          source_camera, warp_target_camera);
      std::shared_ptr<CachedRemap> remap;
      if (!project_on_gpu) {
        remap = GetOrCreateRemap(source_camera, warp_target_camera);
        if (!remap) {
          return false;
        }
      }

      const bool resize_with_metal =
          !warp_directly && !MetalResizeDisabled() &&
          target_camera.width <= warp_target_camera.width &&
          target_camera.height <= warp_target_camera.height &&
          (target_camera.width != warp_target_camera.width ||
           target_camera.height != warp_target_camera.height);
      size_t horizontal_pixel_count = 0;
      if (resize_with_metal) {
        if (!CheckedMultiplySize(target_camera.width,
                                 warp_target_camera.height,
                                 &horizontal_pixel_count) ||
            horizontal_pixel_count > std::numeric_limits<uint32_t>::max()) {
          return false;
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

      Timer gpu_timer;
      {
        // One persistent staging pair bounds memory use when the undistortion
        // controller calls this method concurrently from its image thread pool.
        std::lock_guard<std::mutex> lock(execution_mutex_);
        gpu_timer.Start();
        if (!EnsureStagingBuffers(source_num_bytes, warp_output_num_bytes)) {
          return false;
        }

        if (resize_with_metal &&
            !EnsureResizeBuffers(warp_target_camera.width,
                                 target_camera.width,
                                 warp_target_camera.height,
                                 target_camera.height,
                                 channels)) {
          return false;
        }

        std::memcpy(input_buffer_.contents,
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
            static_cast<uint32_t>(channels),
            static_cast<uint32_t>(warp_pixel_count),
        };

        id<MTLComputePipelineState> warp_pipeline = pipeline_;
        if (project_on_gpu) {
          const SimpleRadialToPinholeParameters camera_params = {
              static_cast<float>(source_camera.params[0]),
              static_cast<float>(source_camera.params[1]),
              static_cast<float>(source_camera.params[2]),
              static_cast<float>(source_camera.params[3]),
              static_cast<float>(warp_target_camera.params[0]),
              static_cast<float>(warp_target_camera.params[1]),
              static_cast<float>(warp_target_camera.params[2]),
              static_cast<float>(warp_target_camera.params[3]),
          };
          warp_pipeline = simple_radial_to_pinhole_pipeline_;
          [encoder setComputePipelineState:warp_pipeline];
          [encoder setBuffer:input_buffer_ offset:0 atIndex:0];
          [encoder setBuffer:output_buffer_ offset:0 atIndex:1];
          [encoder setBytes:&params length:sizeof(params) atIndex:2];
          [encoder setBytes:&camera_params
                     length:sizeof(camera_params)
                    atIndex:3];
        } else {
          [encoder setComputePipelineState:warp_pipeline];
          [encoder setBuffer:input_buffer_ offset:0 atIndex:0];
          [encoder setBuffer:remap->buffer offset:0 atIndex:1];
          [encoder setBuffer:output_buffer_ offset:0 atIndex:2];
          [encoder setBytes:&params length:sizeof(params) atIndex:3];
        }

        const NSUInteger thread_width = std::min<NSUInteger>(
            warp_pipeline.maxTotalThreadsPerThreadgroup, 256);
        [encoder dispatchThreads:MTLSizeMake(warp_pixel_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(thread_width, 1, 1)];
        [encoder endEncoding];

        if (resize_with_metal) {
          const ResizeImageParameters horizontal_params = {
              static_cast<uint32_t>(warp_target_camera.width),
              static_cast<uint32_t>(warp_target_camera.height),
              static_cast<uint32_t>(target_camera.width),
              static_cast<uint32_t>(target_camera.height),
              static_cast<uint32_t>(channels),
              static_cast<uint32_t>(horizontal_weights_radius_),
              static_cast<uint32_t>(horizontal_pixel_count),
          };
          encoder = [command_buffer computeCommandEncoder];
          if (!encoder) {
            return false;
          }
          [encoder setComputePipelineState:resize_horizontal_pipeline_];
          [encoder setBuffer:output_buffer_ offset:0 atIndex:0];
          [encoder setBuffer:resize_intermediate_buffer_ offset:0 atIndex:1];
          [encoder setBuffer:horizontal_resize_weights_ offset:0 atIndex:2];
          [encoder setBytes:&horizontal_params
                     length:sizeof(horizontal_params)
                    atIndex:3];
          const NSUInteger horizontal_thread_width = std::min<NSUInteger>(
              resize_horizontal_pipeline_.maxTotalThreadsPerThreadgroup, 256);
          [encoder dispatchThreads:MTLSizeMake(horizontal_pixel_count, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(horizontal_thread_width, 1, 1)];
          [encoder endEncoding];

          ResizeImageParameters vertical_params = horizontal_params;
          vertical_params.radius = static_cast<uint32_t>(vertical_weights_radius_);
          vertical_params.pixel_count = static_cast<uint32_t>(target_pixel_count);
          encoder = [command_buffer computeCommandEncoder];
          if (!encoder) {
            return false;
          }
          [encoder setComputePipelineState:resize_vertical_pipeline_];
          [encoder setBuffer:resize_intermediate_buffer_ offset:0 atIndex:0];
          [encoder setBuffer:resize_output_buffer_ offset:0 atIndex:1];
          [encoder setBuffer:vertical_resize_weights_ offset:0 atIndex:2];
          [encoder setBytes:&vertical_params
                     length:sizeof(vertical_params)
                    atIndex:3];
          const NSUInteger vertical_thread_width = std::min<NSUInteger>(
              resize_vertical_pipeline_.maxTotalThreadsPerThreadgroup, 256);
          [encoder dispatchThreads:MTLSizeMake(target_pixel_count, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(vertical_thread_width, 1, 1)];
          [encoder endEncoding];
        }

        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.status != MTLCommandBufferStatusCompleted) {
          LOG(ERROR) << "Metal image warp failed: "
                     << ErrorDescription(command_buffer.error);
          return false;
        }

        const id<MTLBuffer> result_buffer =
            resize_with_metal ? resize_output_buffer_ : output_buffer_;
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
          library_ = [device_ newLibraryWithURL:[NSURL fileURLWithPath:library_path] error:&error];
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

        id<MTLFunction> function = [library_ newFunctionWithName:@"warpImageBilinear"];
        if (!function) {
          LOG(ERROR) << "Metal image warp function is missing";
          return;
        }
        pipeline_ = [device_ newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline_) {
          LOG(ERROR) << "Failed to create Metal image warp pipeline: "
                     << ErrorDescription(error);
          return;
        }

        function = [library_ newFunctionWithName:@"warpImageSimpleRadialToPinhole"];
        if (!function) {
          LOG(ERROR) << "Metal simple-radial image warp function is missing";
          return;
        }
        simple_radial_to_pinhole_pipeline_ = [device_ newComputePipelineStateWithFunction:function
                                                                                    error:&error];
        if (!simple_radial_to_pinhole_pipeline_) {
          LOG(ERROR) << "Failed to create Metal simple-radial image warp pipeline: "
                     << ErrorDescription(error);
          return;
        }

        function = [library_ newFunctionWithName:@"buildTriangleWeights"];
        if (!function) {
          LOG(ERROR) << "Metal resize weight function is missing";
          return;
        }
        resize_weight_pipeline_ = [device_ newComputePipelineStateWithFunction:function
                                                                         error:&error];
        if (!resize_weight_pipeline_) {
          LOG(ERROR) << "Failed to create Metal resize weight pipeline: "
                     << ErrorDescription(error);
          return;
        }

        function = [library_ newFunctionWithName:@"resizeTriangleHorizontal"];
        if (!function) {
          LOG(ERROR) << "Metal horizontal resize function is missing";
          return;
        }
        resize_horizontal_pipeline_ = [device_ newComputePipelineStateWithFunction:function
                                                                             error:&error];
        if (!resize_horizontal_pipeline_) {
          LOG(ERROR) << "Failed to create Metal horizontal resize pipeline: "
                     << ErrorDescription(error);
          return;
        }

        function = [library_ newFunctionWithName:@"resizeTriangleVertical"];
        if (!function) {
          LOG(ERROR) << "Metal vertical resize function is missing";
          return;
        }
        resize_vertical_pipeline_ = [device_ newComputePipelineStateWithFunction:function
                                                                           error:&error];
        if (!resize_vertical_pipeline_) {
          LOG(ERROR) << "Failed to create Metal vertical resize pipeline: "
                     << ErrorDescription(error);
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
            remap_cache_.begin(), remap_cache_.end(), [](const auto& lhs, const auto& rhs) {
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

  bool EnsureStagingBuffers(const size_t input_num_bytes,
                            const size_t output_num_bytes) {
    if (input_capacity_ < input_num_bytes) {
      input_buffer_ = [device_ newBufferWithLength:input_num_bytes
                                           options:MTLResourceStorageModeShared];
      if (!input_buffer_) {
        input_capacity_ = 0;
        return false;
      }
      input_capacity_ = input_num_bytes;
    }
    if (output_capacity_ < output_num_bytes) {
      output_buffer_ = [device_ newBufferWithLength:output_num_bytes
                                            options:MTLResourceStorageModeShared];
      if (!output_buffer_) {
        output_capacity_ = 0;
        return false;
      }
      output_capacity_ = output_num_bytes;
    }
    return true;
  }

  bool EnsureResizeWeightBuffer(const size_t source_length,
                                const size_t target_length,
                                id<MTLBuffer> __strong* buffer,
                                size_t* cached_source_length,
                                size_t* cached_target_length,
                                size_t* cached_radius) {
    @autoreleasepool {
      if (*buffer && *cached_source_length == source_length &&
          *cached_target_length == target_length) {
        return true;
      }
      if (source_length == 0 || target_length == 0 ||
          source_length > std::numeric_limits<uint32_t>::max() ||
          target_length > std::numeric_limits<uint32_t>::max()) {
        return false;
      }

      const float scale = static_cast<float>(source_length) / static_cast<float>(target_length);
      const size_t radius = static_cast<size_t>(std::ceil(scale));
      const size_t tap_count = 2 * radius + 1;
      size_t weight_count = 0;
      if (!CheckedMultiplySize(target_length, tap_count, &weight_count) ||
          weight_count > std::numeric_limits<uint32_t>::max() ||
          radius > std::numeric_limits<uint32_t>::max()) {
        return false;
      }

      id<MTLBuffer> new_buffer = [device_ newBufferWithLength:weight_count * sizeof(float)
                                                      options:MTLResourceStorageModePrivate];
      if (!new_buffer) {
        return false;
      }

      id<MTLCommandBuffer> command_buffer = [command_queue_ commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
      if (!command_buffer || !encoder) {
        return false;
      }
      const ResizeWeightParameters params = {
          static_cast<uint32_t>(source_length),
          static_cast<uint32_t>(target_length),
          static_cast<uint32_t>(radius),
          static_cast<uint32_t>(weight_count),
      };
      [encoder setComputePipelineState:resize_weight_pipeline_];
      [encoder setBuffer:new_buffer offset:0 atIndex:0];
      [encoder setBytes:&params length:sizeof(params) atIndex:1];
      const NSUInteger thread_width =
          std::min<NSUInteger>(resize_weight_pipeline_.maxTotalThreadsPerThreadgroup, 256);
      [encoder dispatchThreads:MTLSizeMake(weight_count, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(thread_width, 1, 1)];
      [encoder endEncoding];
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (command_buffer.status != MTLCommandBufferStatusCompleted) {
        LOG(ERROR) << "Metal resize weight generation failed: "
                   << ErrorDescription(command_buffer.error);
        return false;
      }

      *buffer = new_buffer;
      *cached_source_length = source_length;
      *cached_target_length = target_length;
      *cached_radius = radius;
      return true;
    }
  }

  bool EnsureResizeBuffers(const size_t source_width,
                           const size_t target_width,
                           const size_t source_height,
                           const size_t target_height,
                           const size_t channels) {
    // FP16 storage caused visible error amplification after JPEG encoding.
    size_t intermediate_pixels = 0;
    size_t intermediate_elements = 0;
    size_t intermediate_num_bytes = 0;
    size_t output_pixels = 0;
    size_t output_num_bytes = 0;
    if (!CheckedMultiplySize(target_width, source_height, &intermediate_pixels) ||
        !CheckedMultiplySize(intermediate_pixels, channels, &intermediate_elements) ||
        !CheckedMultiplySize(intermediate_elements, sizeof(float), &intermediate_num_bytes) ||
        !CheckedMultiplySize(target_width, target_height, &output_pixels) ||
        !CheckedMultiplySize(output_pixels, channels, &output_num_bytes)) {
      return false;
    }
    if (resize_intermediate_capacity_ < intermediate_num_bytes) {
      resize_intermediate_buffer_ = [device_ newBufferWithLength:intermediate_num_bytes
                                                         options:MTLResourceStorageModePrivate];
      if (!resize_intermediate_buffer_) {
        resize_intermediate_capacity_ = 0;
        return false;
      }
      resize_intermediate_capacity_ = intermediate_num_bytes;
    }

    if (resize_output_capacity_ < output_num_bytes) {
      resize_output_buffer_ = [device_ newBufferWithLength:output_num_bytes
                                                   options:MTLResourceStorageModeShared];
      if (!resize_output_buffer_) {
        resize_output_capacity_ = 0;
        return false;
      }
      resize_output_capacity_ = output_num_bytes;
    }
    return EnsureResizeWeightBuffer(source_width,
                                    target_width,
                                    &horizontal_resize_weights_,
                                    &horizontal_weights_source_length_,
                                    &horizontal_weights_target_length_,
                                    &horizontal_weights_radius_) &&
           EnsureResizeWeightBuffer(source_height,
                                    target_height,
                                    &vertical_resize_weights_,
                                    &vertical_weights_source_length_,
                                    &vertical_weights_target_length_,
                                    &vertical_weights_radius_);
  }

  std::once_flag initialize_once_;
  bool initialized_ = false;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> command_queue_ = nil;
  id<MTLLibrary> library_ = nil;
  id<MTLComputePipelineState> pipeline_ = nil;
  id<MTLComputePipelineState> simple_radial_to_pinhole_pipeline_ = nil;
  id<MTLComputePipelineState> resize_weight_pipeline_ = nil;
  id<MTLComputePipelineState> resize_horizontal_pipeline_ = nil;
  id<MTLComputePipelineState> resize_vertical_pipeline_ = nil;

  std::mutex remap_cache_mutex_;
  std::vector<std::shared_ptr<CachedRemap>> remap_cache_;
  size_t remap_cache_bytes_ = 0;
  uint64_t cache_tick_ = 0;

  std::mutex execution_mutex_;
  id<MTLBuffer> input_buffer_ = nil;
  size_t input_capacity_ = 0;
  id<MTLBuffer> output_buffer_ = nil;
  size_t output_capacity_ = 0;
  id<MTLBuffer> resize_intermediate_buffer_ = nil;
  size_t resize_intermediate_capacity_ = 0;
  id<MTLBuffer> resize_output_buffer_ = nil;
  size_t resize_output_capacity_ = 0;
  id<MTLBuffer> horizontal_resize_weights_ = nil;
  size_t horizontal_weights_source_length_ = 0;
  size_t horizontal_weights_target_length_ = 0;
  size_t horizontal_weights_radius_ = 0;
  id<MTLBuffer> vertical_resize_weights_ = nil;
  size_t vertical_weights_source_length_ = 0;
  size_t vertical_weights_target_length_ = 0;
  size_t vertical_weights_radius_ = 0;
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
