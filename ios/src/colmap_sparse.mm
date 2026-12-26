// Copyright (c) 2026 Plinth. SPDX-License-Identifier: BSD-3-Clause
#include "ColmapSparse.h"
#include "colmap/controllers/incremental_pipeline.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/feature/utils.h"
#include "colmap/scene/database.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/sensor/rig.h"
#include "colmap/util/cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "SiftMetal.h"
#include "pose_refinement.h"
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <ceres/ceres.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
struct Failure : std::runtime_error {
  cm_sparse_status status;
  Failure(cm_sparse_status value, const std::string& message)
      : std::runtime_error(message), status(value) {}
};

void Require(bool condition, cm_sparse_status status, const char* message) {
  if (!condition) throw Failure(status, message);
}

struct Input {
  fs::path path;
  std::string name;
  uint32_t calibration_id;
  colmap::Camera camera;
  colmap::image_t image_id = colmap::kInvalidImageId;
};

// One active job bounds process-wide SfM working memory, including callers that
// bypass the Swift facade. A second run fails promptly instead of queuing work.
std::mutex active_job_mutex;

colmap::Camera MakeCamera(const cm_sparse_camera& source) {
  colmap::Camera camera;
  size_t count = 0;
  switch (source.model) {
    case CM_SPARSE_PINHOLE:
      camera.model_id = colmap::CameraModelId::kPinhole;
      count = 4;
      break;
    case CM_SPARSE_SIMPLE_RADIAL:
      camera.model_id = colmap::CameraModelId::kSimpleRadial;
      count = 4;
      break;
    case CM_SPARSE_RADIAL:
      camera.model_id = colmap::CameraModelId::kRadial;
      count = 5;
      break;
    case CM_SPARSE_OPENCV:
      camera.model_id = colmap::CameraModelId::kOpenCV;
      count = 8;
      break;
    default:
      throw Failure(CM_SPARSE_INVALID_ARGUMENT, "Unsupported camera model");
  }
  camera.width = source.width;
  camera.height = source.height;
  camera.params.assign(source.params, source.params + count);
  camera.source = colmap::CameraSource::USER;
  Require(source.width >= 32 && source.height >= 32 && source.width <= 8192 &&
              source.height <= 8192 && uint64_t(source.width) * source.height <= 16000000,
          CM_SPARSE_INVALID_ARGUMENT,
          "Encoded images must be 32..8192 pixels per axis and at most 16 MP");
  Require(camera.VerifyParams() &&
              std::all_of(camera.params.begin(),
                          camera.params.end(),
                          [](double value) { return std::isfinite(value); }) &&
              camera.FocalLengthX() > 0 && camera.FocalLengthY() > 0,
          CM_SPARSE_INVALID_ARGUMENT,
          "Invalid camera calibration");
  return camera;
}

void ValidateOptions(const cm_sparse_options& options) {
  Require(options.struct_size == sizeof(cm_sparse_options) &&
              options.abi_version == CM_SPARSE_ABI_VERSION,
          CM_SPARSE_INVALID_ARGUMENT,
          "Incompatible options ABI");
  Require(options.max_image_size >= 128 && options.max_image_size <= 1600 &&
              options.max_num_features >= 128 && options.max_num_features <= 8192 &&
              options.num_threads >= 1 && options.num_threads <= 4 &&
              options.sequential_overlap >= 1 && options.sequential_overlap <= 30 &&
              options.keyframe_stride <= 256 && options.max_images >= 2 &&
              options.max_images <= 256 && options.max_num_pairs >= 1 &&
              options.max_num_pairs <= 8192 && options.max_runtime_seconds >= 1 &&
              options.max_runtime_seconds <= 3600 &&
              (options.first_octave == -1 || options.first_octave == 0) &&
              options.matching_cache_bytes <= 64ull * 1024 * 1024 &&
              std::isfinite(options.minimum_registered_fraction) &&
              options.minimum_registered_fraction > 0 && options.minimum_registered_fraction <= 1 &&
              options.refine_intrinsics <= 1,
          CM_SPARSE_INVALID_ARGUMENT,
          "Options exceed the mobile pilot limits");
}

void ValidateRefinementOptions(const cm_sparse_pose_refinement_options& options) {
  Require(options.struct_size == sizeof(options) && options.abi_version == CM_SPARSE_ABI_VERSION,
          CM_SPARSE_INVALID_ARGUMENT,
          "Incompatible pose refinement options ABI");
  Require(options.max_num_iterations >= 1 && options.max_num_iterations <= 100 &&
              std::isfinite(options.max_translation_change) && options.max_translation_change > 0 &&
              options.max_translation_change <= 10 &&
              std::isfinite(options.max_rotation_change_radians) &&
              options.max_rotation_change_radians > 0 && options.max_rotation_change_radians <= 0.5,
          CM_SPARSE_INVALID_ARGUMENT,
          "Pose refinement options exceed the mobile pilot limits");
}

void ValidateRoughPoseOptions(const cm_sparse_rough_pose_options& options) {
  Require(options.struct_size == sizeof(options) && options.abi_version == CM_SPARSE_ABI_VERSION,
          CM_SPARSE_INVALID_ARGUMENT,
          "Incompatible rough pose options ABI");
  Require(options.refine_intrinsics <= 1 && options.refine_principal_point <= 1 &&
              options.ba_passes >= 1 && options.ba_passes <= 5 &&
              options.max_ba_iterations >= 1 && options.max_ba_iterations <= 300 &&
              std::isfinite(options.initial_max_reproj_error) &&
              options.initial_max_reproj_error >= 1.0 &&
              options.initial_max_reproj_error <= 50.0 &&
              std::isfinite(options.min_tri_angle_deg) && options.min_tri_angle_deg > 0.0 &&
              options.min_tri_angle_deg <= 10.0 &&
              std::isfinite(options.minimum_registered_fraction) &&
              options.minimum_registered_fraction > 0.0 &&
              options.minimum_registered_fraction <= 1.0,
          CM_SPARSE_INVALID_ARGUMENT,
          "Rough pose options exceed the mobile pilot limits");
}

std::vector<std::pair<size_t, size_t>> NormalizeCustomPairs(const cm_sparse_pair* raw_pairs,
                                                            size_t pair_count,
                                                            size_t image_count,
                                                            uint32_t max_num_pairs) {
  Require(raw_pairs != nullptr && pair_count >= 1,
          CM_SPARSE_INVALID_ARGUMENT,
          "Custom pair list must be non-empty");
  std::vector<std::pair<size_t, size_t>> pairs;
  pairs.reserve(pair_count);
  for (size_t i = 0; i < pair_count; ++i) {
    const uint32_t a = raw_pairs[i].image_index1;
    const uint32_t b = raw_pairs[i].image_index2;
    Require(a < image_count && b < image_count && a != b,
            CM_SPARSE_INVALID_ARGUMENT,
            "Custom pair index out of range or self-pair");
    pairs.emplace_back(std::min(size_t(a), size_t(b)), std::max(size_t(a), size_t(b)));
  }
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  Require(pairs.size() <= max_num_pairs,
          CM_SPARSE_INVALID_ARGUMENT,
          "Custom pair list exceeds max_num_pairs");
  return pairs;
}

colmap::Rigid3d MakeCamFromWorld(const cm_sparse_pose& pose) {
  const Eigen::Map<const Eigen::Matrix4d> matrix(pose.camera_to_world);
  const Eigen::Matrix3d rotation = matrix.topLeftCorner<3, 3>();
  Require(
      matrix.allFinite() &&
          (matrix.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() <= 1e-8 &&
          (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() <=
              0.002 &&
          std::abs(rotation.determinant() - 1) <= 0.002,
      CM_SPARSE_INVALID_ARGUMENT,
      "Camera pose must be a finite proper rigid column-major transform");
  return colmap::Inverse(
      colmap::Rigid3d(Eigen::Quaterniond(rotation).normalized(), matrix.topRightCorner<3, 1>()));
}

cm_sparse_pose MakePublicPose(const colmap::Rigid3d& cam_from_world) {
  cm_sparse_pose pose{};
  Eigen::Map<Eigen::Matrix4d> matrix(pose.camera_to_world);
  matrix.setIdentity();
  matrix.topRows<3>() = colmap::Inverse(cam_from_world).ToMatrix();
  return pose;
}

std::vector<std::pair<size_t, size_t>> MakePairs(size_t count, const cm_sparse_options& options) {
  std::vector<std::pair<size_t, size_t>> pairs;
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = i + 1; j < std::min(count, i + options.sequential_overlap + 1); ++j)
      pairs.emplace_back(i, j);
  }
  if (options.keyframe_stride > 0) {
    std::vector<size_t> keyframes;
    for (size_t i = 0; i < count; i += options.keyframe_stride) keyframes.push_back(i);
    if (keyframes.back() != count - 1) keyframes.push_back(count - 1);
    for (size_t i = 0; i < keyframes.size(); ++i) {
      for (size_t j = i + 1; j < keyframes.size(); ++j) {
        if (keyframes[j] - keyframes[i] > options.sequential_overlap)
          pairs.emplace_back(keyframes[i], keyframes[j]);
      }
    }
  }
  Require(pairs.size() <= options.max_num_pairs,
          CM_SPARSE_INVALID_ARGUMENT,
          "Matching schedule exceeds max_num_pairs");
  return pairs;
}

struct StagingDirectory {
  fs::path path;
  explicit StagingDirectory(const fs::path& parent) {
    std::string pattern = (parent / ".colmap-sparse-XXXXXX").string();
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back(0);
    Require(mkdtemp(buffer.data()) != nullptr,
            CM_SPARSE_IO_ERROR,
            "Cannot create reconstruction working directory");
    path = buffer.data();
  }
  ~StagingDirectory() {
    // Even the error_code overload may allocate and throw. Cleanup must not
    // terminate the host while another exception crosses the native boundary.
    try {
      std::error_code ignored;
      fs::remove_all(path, ignored);
    } catch (...) {
    }
  }
};

// Inspect encoded dimensions before decoding. EXIF orientation is deliberately
// not applied: calibration and observations refer to the original raster.
void CheckRaster(const fs::path& path, const colmap::Camera& camera, bool require_up) {
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    Require(source != nullptr, CM_SPARSE_IO_ERROR, "Cannot open encoded image");
    CFDictionaryRef properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nullptr);
    CFRelease(source);
    size_t width = 0, height = 0;
    uint32_t orientation = 1;
    if (properties) {
      NSDictionary* values = (__bridge NSDictionary*)properties;
      width = [values[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedLongLongValue];
      height = [values[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedLongLongValue];
      NSNumber* encoded_orientation = values[(__bridge NSString*)kCGImagePropertyOrientation];
      if (encoded_orientation) orientation = encoded_orientation.unsignedIntValue;
      CFRelease(properties);
    }
    Require(width == camera.width && height == camera.height,
            CM_SPARSE_INVALID_ARGUMENT,
            "Encoded raster dimensions disagree with calibration");
    Require(!require_up || orientation == 1,
            CM_SPARSE_INVALID_ARGUMENT,
            "Known-pose images must have absent or up EXIF orientation");
  }
}

void ConvertMatches(const std::vector<sift_metal::MatchResult>& source,
                    colmap::FeatureMatches* output) {
  output->clear();
  output->reserve(source.size());
  for (const auto& match : source) output->push_back({match.index1, match.index2});
}

std::vector<sift_metal::MatchCamRayWithJac> MakeRays(const colmap::Camera& camera,
                                                     const colmap::FeatureKeypoints& keypoints) {
  std::vector<sift_metal::MatchCamRayWithJac> rays(keypoints.size());
  for (size_t i = 0; i < keypoints.size(); ++i) {
    const auto ray = camera.CamRayFromImgWithJac({keypoints[i].x, keypoints[i].y});
    if (!ray) continue;
    rays[i] = {float(ray->ray.x()),
               float(ray->ray.y()),
               float(ray->ray.z()),
               float(ray->jacobian(0, 0)),
               float(ray->jacobian(1, 0)),
               float(ray->jacobian(2, 0)),
               float(ray->jacobian(0, 1)),
               float(ray->jacobian(1, 1)),
               float(ray->jacobian(2, 1))};
  }
  return rays;
}

void GuideMatches(sift_metal::SiftMetalMatcher& matcher,
                  const colmap::Camera& camera1,
                  uint64_t cache_key1,
                  const colmap::FeatureDescriptors& desc1,
                  const colmap::FeatureKeypoints& keys1,
                  const std::vector<sift_metal::MatchKeypoint>& points1,
                  const std::vector<sift_metal::MatchCamRayWithJac>* rays1_cached,
                  const colmap::Camera& camera2,
                  uint64_t cache_key2,
                  const colmap::FeatureDescriptors& desc2,
                  const colmap::FeatureKeypoints& keys2,
                  const std::vector<sift_metal::MatchKeypoint>& points2,
                  const std::vector<sift_metal::MatchCamRayWithJac>* rays2_cached,
                  double max_error,
                  colmap::TwoViewGeometry* geometry) {
  using G = colmap::TwoViewGeometry;
  const bool essential =
      geometry->E &&
      (geometry->config == G::CALIBRATED || geometry->config == G::CALIBRATED_RIG ||
       (geometry->config == G::UNCALIBRATED && (geometry->camera1 || geometry->camera2)));
  const bool fundamental = !essential && geometry->config == G::UNCALIBRATED && geometry->F;
  const bool homography =
      geometry->H && (geometry->config == G::PLANAR || geometry->config == G::PANORAMIC ||
                      geometry->config == G::PLANAR_OR_PANORAMIC);
  if (!essential && !fundamental && !homography) return;
  const Eigen::Matrix3d& matrix = homography  ? *geometry->H
                                  : essential ? *geometry->E
                                              : *geometry->F;
  if (!matrix.allFinite()) return;
  std::array<float, 9> packed;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) packed[3 * r + c] = matrix(r, c);
  if (!std::all_of(
          packed.begin(), packed.end(), [](float value) { return std::isfinite(value); })) {
    return;
  }
  std::vector<sift_metal::MatchResult> matches;
  bool matched;
  if (essential) {
    std::vector<sift_metal::MatchCamRayWithJac> custom_rays1, custom_rays2;
    const auto& rays1 =
        (!geometry->camera1 && rays1_cached)
            ? *rays1_cached
            : (custom_rays1 = MakeRays(geometry->camera1 ? *geometry->camera1 : camera1, keys1));
    const auto& rays2 =
        (!geometry->camera2 && rays2_cached)
            ? *rays2_cached
            : (custom_rays2 = MakeRays(geometry->camera2 ? *geometry->camera2 : camera2, keys2));
    matched = matcher.MatchGuidedTangent(desc1.data.data(),
                                         desc1.data.rows(),
                                         rays1.data(),
                                         desc2.data.data(),
                                         desc2.data.rows(),
                                         rays2.data(),
                                         {},
                                         packed.data(),
                                         max_error * max_error,
                                         &matches,
                                         cache_key1,
                                         cache_key2);
  } else {
    matched = matcher.MatchGuided(desc1.data.data(),
                                  desc1.data.rows(),
                                  points1.data(),
                                  desc2.data.data(),
                                  desc2.data.rows(),
                                  points2.data(),
                                  {},
                                  homography ? sift_metal::MatchGuidedGeometry::HOMOGRAPHY
                                             : sift_metal::MatchGuidedGeometry::EPIPOLAR,
                                  packed.data(),
                                  max_error * max_error,
                                  &matches,
                                  cache_key1,
                                  cache_key2);
  }
  Require(matched, CM_SPARSE_RESOURCE_ERROR, "Metal guided matching failed");
  ConvertMatches(matches, &geometry->inlier_matches);
}
}  // namespace

struct cm_sparse_job {
  cm_sparse_options options;
  std::vector<Input> images;
  std::vector<std::pair<size_t, size_t>> pairs;
  std::vector<colmap::Rigid3d> initial_cam_from_world;
  std::vector<bool> initial_pose_valid;
  cm_sparse_pose_refinement_options refinement_options{};
  cm_sparse_rough_pose_options rough_options{};
  bool rough_pose_mode = false;
  std::vector<cm_sparse_pose> refined_poses;
  bool succeeded = false;
  fs::path output_path;
  std::string metallib_path;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> used{false};
  Clock::time_point started;
  std::string error;
  cm_sparse_progress_callback progress = nullptr;
  void* context = nullptr;

  bool TimedOut() const {
    return Clock::now() - started >= std::chrono::seconds(options.max_runtime_seconds);
  }
  void Check() const {
    Require(!cancelled.load(), CM_SPARSE_CANCELLED, "Reconstruction cancelled");
    Require(!TimedOut(), CM_SPARSE_RESOURCE_ERROR, "Reconstruction runtime limit reached");
  }
  void Notify(cm_sparse_stage stage, size_t completed, size_t total) const {
    if (progress) progress(context, stage, uint32_t(completed), uint32_t(total));
    Check();
  }
};

namespace {
void Prepare(cm_sparse_job& job, const fs::path& image_path, colmap::Database& database) {
  colmap::FlatHashMap<uint32_t, std::pair<colmap::Camera, colmap::rig_t>> calibrations;
  job.Notify(CM_SPARSE_PREPARING, 0, job.images.size());
  for (size_t i = 0; i < job.images.size(); ++i) {
    auto& input = job.images[i];
    const fs::path copy = image_path / input.name;
    fs::copy_file(input.path, copy);
    CheckRaster(copy, input.camera, !job.initial_cam_from_world.empty());
    auto it = calibrations.find(input.calibration_id);
    colmap::rig_t rig_id;
    if (it == calibrations.end()) {
      input.camera.camera_id = database.WriteCamera(input.camera);
      colmap::Rig rig;
      rig.AddRefSensor(input.camera.SensorId());
      rig_id = database.WriteRig(rig);
      calibrations.emplace(input.calibration_id, std::make_pair(input.camera, rig_id));
    } else {
      input.camera = it->second.first;
      rig_id = it->second.second;
    }
    colmap::Image image;
    image.SetName(input.name);
    image.SetCameraId(input.camera.camera_id);
    image.SetImageId(database.WriteImage(image));
    input.image_id = image.ImageId();
    colmap::Frame frame;
    frame.SetRigId(rig_id);
    frame.AddDataId(image.DataId());
    database.WriteFrame(frame);
    job.Notify(CM_SPARSE_PREPARING, i + 1, job.images.size());
  }
}

void Extract(cm_sparse_job& job, const fs::path& image_path, colmap::Database& database) {
  job.Notify(CM_SPARSE_EXTRACTING, 0, job.images.size());
  sift_metal::Options options;
  options.first_octave = job.options.first_octave;
  options.peak_threshold = 0.02f / 3;
  options.max_num_features = job.options.max_num_features;
  sift_metal::SiftMetalExtractor extractor;
  Require(extractor.Init(options, 1, 1, job.metallib_path),
          CM_SPARSE_RESOURCE_ERROR,
          "Cannot initialize Metal extraction from package shaders");
  colmap::DatabaseTransaction transaction(&database);
  for (size_t i = 0; i < job.images.size(); ++i) {
    @autoreleasepool {
      const auto& input = job.images[i];
      colmap::Bitmap bitmap;
      Require(bitmap.Read(image_path / input.name, false),
              CM_SPARSE_IO_ERROR,
              "Cannot decode input image");
      bitmap.Thumbnail(job.options.max_image_size);
      sift_metal::ExtractResult extracted;
      Require(extractor.Extract(
                  bitmap.RowMajorData().data(), bitmap.Width(), bitmap.Height(), &extracted),
              CM_SPARSE_RESOURCE_ERROR,
              "Metal feature extraction failed");
      colmap::FeatureKeypoints keypoints;
      keypoints.reserve(extracted.keypoints.size());
      const float scale_x = float(input.camera.width) / bitmap.Width();
      const float scale_y = float(input.camera.height) / bitmap.Height();
      for (const auto& key : extracted.keypoints) {
        colmap::FeatureKeypoint point(key.x, key.y, key.sigma, key.orientation);
        point.Rescale(scale_x, scale_y);
        keypoints.push_back(point);
      }
      colmap::FeatureDescriptors descriptors;
      descriptors.type = colmap::FeatureExtractorType::SIFT;
      descriptors.data.resize(keypoints.size(), 128);
      for (size_t row = 0; row < keypoints.size(); ++row) {
        const float* src_row = extracted.descriptors.data() + row * 128;
        float l1_norm = 0.0f;
        for (int col = 0; col < 128; ++col) {
          l1_norm += std::abs(src_row[col]);
        }
        uint8_t* dst_row = descriptors.data.row(row).data();
        if (l1_norm > 0.0f && std::isfinite(l1_norm)) {
          const float inv_norm = 1.0f / l1_norm;
          for (int col = 0; col < 128; ++col) {
            const float root_val = std::sqrt(src_row[col] * inv_norm);
            dst_row[col] = colmap::TruncateCast<float, uint8_t>(std::round(512.0f * root_val));
          }
        } else {
          std::fill_n(dst_row, 128, uint8_t{0});
        }
      }
      // The public budget is descriptor rows AFTER orientation expansion.
      colmap::ExtractTopScaleFeatures(&keypoints, &descriptors, job.options.max_num_features);
      database.WriteKeypoints(input.image_id, keypoints);
      database.WriteDescriptors(input.image_id, descriptors);
    }
    job.Notify(CM_SPARSE_EXTRACTING, i + 1, job.images.size());
  }
}

void Match(cm_sparse_job& job, colmap::Database& database) {
  job.Notify(CM_SPARSE_MATCHING, 0, job.pairs.size());
  sift_metal::SiftMetalMatcher matcher;
  Require(matcher.Init(job.metallib_path, job.options.matching_cache_bytes),
          CM_SPARSE_RESOURCE_ERROR,
          "Cannot initialize Metal matching from package shaders");
  colmap::TwoViewGeometryOptions geometry_options;
  geometry_options.ransac_options.random_seed = 0;

  struct CachedFeatures {
    colmap::FeatureKeypoints keypoints;
    colmap::FeatureDescriptors descriptors;
    std::vector<Eigen::Vector2d> points2D;
    std::vector<sift_metal::MatchKeypoint> match_keypoints;
    std::vector<sift_metal::MatchCamRayWithJac> cam_rays;
    bool has_cam_rays = false;
  };
  const size_t feature_cache_entries = std::max<size_t>(
      16, std::min<size_t>(256, job.options.matching_cache_bytes / (2ull * 1024 * 1024)));
  colmap::LRUCache<colmap::image_t, CachedFeatures> feature_cache(
      feature_cache_entries, [&](const colmap::image_t image_id) {
        auto cached = std::make_shared<CachedFeatures>();
        cached->keypoints = database.ReadKeypoints(image_id);
        cached->descriptors = database.ReadDescriptors(image_id);
        cached->points2D = colmap::FeatureKeypointsToPointsVector(cached->keypoints);
        cached->match_keypoints.reserve(cached->keypoints.size());
        for (const auto& key : cached->keypoints) {
          cached->match_keypoints.push_back({key.x, key.y});
        }
        return cached;
      });
  const auto ensure_cam_rays = [](CachedFeatures& cached, const colmap::Camera& camera) {
    if (!cached.has_cam_rays) {
      cached.cam_rays = MakeRays(camera, cached.keypoints);
      cached.has_cam_rays = true;
    }
    return &cached.cam_rays;
  };

  colmap::DatabaseTransaction transaction(&database);
  for (size_t i = 0; i < job.pairs.size(); ++i) {
    @autoreleasepool {
      const auto& first = job.images[job.pairs[i].first];
      const auto& second = job.images[job.pairs[i].second];
      const auto feat1 = feature_cache.Get(first.image_id);
      const auto feat2 = feature_cache.Get(second.image_id);
      colmap::FeatureMatches matches;
      colmap::TwoViewGeometry geometry;
      if (!feat1->keypoints.empty() && !feat2->keypoints.empty()) {
        std::vector<sift_metal::MatchResult> metal_matches;
        const uint64_t cache_key1 = static_cast<uint64_t>(first.image_id);
        const uint64_t cache_key2 = static_cast<uint64_t>(second.image_id);
        Require(matcher.Match(feat1->descriptors.data.data(),
                              feat1->descriptors.data.rows(),
                              feat2->descriptors.data.data(),
                              feat2->descriptors.data.rows(),
                              {},
                              &metal_matches,
                              cache_key1,
                              cache_key2),
                CM_SPARSE_RESOURCE_ERROR,
                "Metal feature matching failed");
        ConvertMatches(metal_matches, &matches);
        job.Check();
        geometry = colmap::EstimateTwoViewGeometry(first.camera,
                                                   feat1->points2D,
                                                   second.camera,
                                                   feat2->points2D,
                                                   matches,
                                                   geometry_options);
        if (geometry.inlier_matches.size() >= size_t(geometry_options.min_num_inliers)) {
          const std::vector<sift_metal::MatchCamRayWithJac>* rays1 = nullptr;
          const std::vector<sift_metal::MatchCamRayWithJac>* rays2 = nullptr;
          if (geometry.E) {
            if (!geometry.camera1) rays1 = ensure_cam_rays(*feat1, first.camera);
            if (!geometry.camera2) rays2 = ensure_cam_rays(*feat2, second.camera);
          }
          GuideMatches(matcher,
                       first.camera,
                       cache_key1,
                       feat1->descriptors,
                       feat1->keypoints,
                       feat1->match_keypoints,
                       rays1,
                       second.camera,
                       cache_key2,
                       feat2->descriptors,
                       feat2->keypoints,
                       feat2->match_keypoints,
                       rays2,
                       geometry_options.ransac_options.max_error,
                       &geometry);
        }
      }
      database.WriteMatches(first.image_id, second.image_id, matches);
      // Match the desktop verifier's storage contract: skipped pairs have no
      // geometry row, and rejected pairs retain only their diagnosis.
      if (geometry.config != colmap::TwoViewGeometry::UNDEFINED) {
        if (geometry.config == colmap::TwoViewGeometry::DEGENERATE ||
            geometry.inlier_matches.size() < size_t(geometry_options.min_num_inliers)) {
          geometry = colmap::TwoViewGeometry();
          geometry.config = colmap::TwoViewGeometry::DEGENERATE;
        }
        database.WriteTwoViewGeometry(first.image_id, second.image_id, geometry);
      }
    }
    job.Notify(CM_SPARSE_MATCHING, i + 1, job.pairs.size());
  }
}

std::shared_ptr<colmap::Reconstruction> Map(cm_sparse_job& job,
                                            const fs::path& image_path,
                                            const std::shared_ptr<colmap::Database>& database) {
  job.Notify(CM_SPARSE_MAPPING, 0, job.images.size());
  auto options = std::make_shared<colmap::IncrementalPipelineOptions>();
  options->image_path = image_path;
  options->num_threads = job.options.num_threads;
  options->random_seed = 0;
  options->ba_refine_focal_length = job.options.refine_intrinsics != 0;
  options->ba_refine_extra_params = job.options.refine_intrinsics != 0;
  options->ba_refine_sensor_from_rig = false;
  // Select Accelerate Sparse and LAPACK (when built into Ceres) explicitly,
  // including when auto-selection switches from dense to sparse Schur as the
  // reconstruction grows.
  options->ba_sparse_linear_algebra_library_type = "ACCELERATE_SPARSE";
  options->ba_dense_linear_algebra_library_type =
      ceres::IsDenseLinearAlgebraLibraryTypeAvailable(ceres::LAPACK) ? "LAPACK" : "EIGEN";
  auto manager = std::make_shared<colmap::ReconstructionManager>();
  colmap::IncrementalPipeline pipeline(options, database, manager);
  pipeline.SetCheckIfStoppedFunc([&job] { return job.cancelled.load() || job.TimedOut(); });
  const auto progress = [&] {
    size_t count = 0;
    for (size_t i = 0; i < manager->Size(); ++i)
      count = std::max(count, manager->Get(i)->NumRegImages());
    job.Notify(CM_SPARSE_MAPPING, count, job.images.size());
  };
  pipeline.AddCallback(colmap::IncrementalPipeline::INITIAL_IMAGE_PAIR_REG_CALLBACK, progress);
  pipeline.AddCallback(colmap::IncrementalPipeline::NEXT_IMAGE_REG_CALLBACK, progress);
  pipeline.Run();
  job.Check();
  std::shared_ptr<colmap::Reconstruction> best;
  for (size_t i = 0; i < manager->Size(); ++i)
    if (!best || manager->Get(i)->NumRegImages() > best->NumRegImages()) best = manager->Get(i);
  Require(best && best->NumPoints3D() > 0 &&
              double(best->NumRegImages()) / job.images.size() >=
                  job.options.minimum_registered_fraction,
          CM_SPARSE_RECONSTRUCTION_FAILED,
          "No connected sparse model meets minimum_registered_fraction");
  return best;
}

std::shared_ptr<colmap::Reconstruction> RefinePoses(
    cm_sparse_job& job,
    const fs::path& image_path,
    const std::shared_ptr<colmap::Database>& database) {
  job.Notify(CM_SPARSE_MAPPING, 0, job.images.size());
  const auto stopped = [&job] { return job.cancelled.load() || job.TimedOut(); };
  std::vector<colmap::image_t> image_ids;
  for (const auto& input : job.images) image_ids.push_back(input.image_id);
  std::shared_ptr<colmap::Reconstruction> reconstruction;
  try {
    reconstruction = colmap_sparse::TriangulateAndRefineKnownPoses(database,
                                                                   image_path,
                                                                   image_ids,
                                                                   job.initial_cam_from_world,
                                                                   job.refinement_options,
                                                                   job.options.num_threads,
                                                                   stopped);
  } catch (const std::runtime_error& error) {
    job.Check();
    throw Failure(CM_SPARSE_RECONSTRUCTION_FAILED, error.what());
  }
  job.Check();
  Require(reconstruction->NumRegImages() == job.images.size(),
          CM_SPARSE_RECONSTRUCTION_FAILED,
          "Known-pose refinement did not retain every input image");
  for (const auto& input : job.images) {
    const auto& image = reconstruction->Image(input.image_id);
    const auto& camera = *image.CameraPtr();
    Require(camera.model_id == input.camera.model_id && camera.width == input.camera.width &&
                camera.height == input.camera.height && camera.params == input.camera.params,
            CM_SPARSE_RECONSTRUCTION_FAILED,
            "Known-pose refinement changed camera calibration");
    job.refined_poses.push_back(MakePublicPose(image.CamFromWorld()));
  }
  job.Notify(CM_SPARSE_MAPPING, job.images.size(), job.images.size());
  return reconstruction;
}

std::shared_ptr<colmap::Reconstruction> RefineRoughPoses(
    cm_sparse_job& job,
    const fs::path& image_path,
    const std::shared_ptr<colmap::Database>& database) {
  job.Notify(CM_SPARSE_MAPPING, 0, job.images.size());
  const auto stopped = [&job] { return job.cancelled.load() || job.TimedOut(); };
  std::vector<colmap::image_t> image_ids;
  image_ids.reserve(job.images.size());
  for (const auto& input : job.images) image_ids.push_back(input.image_id);
  std::shared_ptr<colmap::Reconstruction> reconstruction;
  try {
    reconstruction = colmap_sparse::TriangulateAndRefineRoughPoses(database,
                                                                   image_path,
                                                                   image_ids,
                                                                   job.initial_cam_from_world,
                                                                   job.initial_pose_valid,
                                                                   job.rough_options,
                                                                   job.options.num_threads,
                                                                   stopped);
  } catch (const std::runtime_error& error) {
    job.Check();
    throw Failure(CM_SPARSE_RECONSTRUCTION_FAILED, error.what());
  }
  job.Check();
  job.refined_poses.clear();
  job.refined_poses.reserve(job.images.size());
  for (size_t i = 0; i < job.images.size(); ++i) {
    const auto& input = job.images[i];
    if (reconstruction->ExistsImage(input.image_id) &&
        reconstruction->Image(input.image_id).HasPose()) {
      job.refined_poses.push_back(
          MakePublicPose(reconstruction->Image(input.image_id).CamFromWorld()));
    } else if (job.initial_pose_valid.empty() || job.initial_pose_valid[i]) {
      job.refined_poses.push_back(MakePublicPose(job.initial_cam_from_world[i]));
    } else {
      job.refined_poses.push_back(MakePublicPose(colmap::Rigid3d()));
    }
  }
  job.Notify(CM_SPARSE_MAPPING, reconstruction->NumRegImages(), job.images.size());
  return reconstruction;
}

cm_sparse_result Run(cm_sparse_job& job) {
  StagingDirectory staging(job.output_path.parent_path());
  const fs::path dataset = staging.path / "dataset";
  const fs::path images = dataset / "images";
  fs::create_directories(images);
  auto database = colmap::Database::Open(staging.path / "features.db");
  Prepare(job, images, *database);
  Extract(job, images, *database);
  Match(job, *database);
  auto reconstruction = job.initial_cam_from_world.empty() ? Map(job, images, database)
                        : job.rough_pose_mode ? RefineRoughPoses(job, images, database)
                                              : RefinePoses(job, images, database);
  database.reset();
  job.Notify(CM_SPARSE_EXPORTING, 0, 1);
  fs::create_directories(dataset / "sparse" / "0");
  reconstruction->WriteBinary(dataset / "sparse" / "0");
  const auto registered = reconstruction->RegImageIds();
  for (const auto& input : job.images) {
    if (std::find(registered.begin(), registered.end(), input.image_id) == registered.end())
      fs::remove(images / input.name);
  }
  cm_sparse_result result{};
  result.registered_images = reconstruction->NumRegImages();
  result.input_images = job.images.size();
  result.points = reconstruction->NumPoints3D();
  result.observations = reconstruction->ComputeNumObservations();
  result.mean_reprojection_error = reconstruction->ComputeMeanReprojectionError();
  result.mean_track_length = reconstruction->ComputeMeanTrackLength();
  reconstruction.reset();
  job.Check();
  // Darwin's exclusive rename provides an atomic no-overwrite commit, even if
  // another writer creates the requested output while this job is running.
  Require(renamex_np(dataset.c_str(), job.output_path.c_str(), RENAME_EXCL) == 0,
          CM_SPARSE_IO_ERROR,
          "Cannot publish dataset (output may already exist)");
  result.elapsed_seconds = std::chrono::duration<double>(Clock::now() - job.started).count();
  // Publication is the commit point. A late cancellation cannot turn a
  // successfully published dataset into a failed result.
  if (job.progress) {
    try {
      job.progress(job.context, CM_SPARSE_FINISHED, 1, 1);
    } catch (...) {
    }
  }
  return result;
}

void CopyError(const char* message, char* buffer, size_t capacity) noexcept {
  if (buffer && capacity) std::snprintf(buffer, capacity, "%s", message);
}

std::unique_ptr<cm_sparse_job> CreateJobCore(const cm_sparse_image* images,
                                             size_t image_count,
                                             const cm_sparse_options* options,
                                             const char* output_path,
                                             const char* metallib_path,
                                             bool use_default_pairs) {
  Require(images && options && output_path && *output_path && metallib_path && *metallib_path,
          CM_SPARSE_INVALID_ARGUMENT,
          "Missing required argument");
  ValidateOptions(*options);
  Require(image_count >= 2 && image_count <= options->max_images,
          CM_SPARSE_INVALID_ARGUMENT,
          "Image count must be 2..max_images");
  auto job = std::make_unique<cm_sparse_job>();
  job->options = *options;
  if (use_default_pairs) {
    job->pairs = MakePairs(image_count, *options);
  }
  fs::path requested = fs::absolute(output_path).lexically_normal();
  if (requested.filename().empty() && requested.has_parent_path()) {
    requested = requested.parent_path();
  }
  Require(!requested.filename().empty() && fs::is_directory(requested.parent_path()),
          CM_SPARSE_INVALID_ARGUMENT,
          "Output parent directory must exist");
  job->output_path = fs::canonical(requested.parent_path()) / requested.filename();
  Require(!fs::exists(fs::symlink_status(job->output_path)),
          CM_SPARSE_INVALID_ARGUMENT,
          "Output path already exists");
  Require(
      fs::is_regular_file(metallib_path), CM_SPARSE_INVALID_ARGUMENT, "Missing package metallib");
  job->metallib_path = fs::canonical(metallib_path).string();
  colmap::FlatHashMap<uint32_t, colmap::Camera> calibrations;
  for (size_t i = 0; i < image_count; ++i) {
    Require(images[i].path && fs::is_regular_file(images[i].path),
            CM_SPARSE_INVALID_ARGUMENT,
            "Input image must be an existing regular file");
    Input input;
    input.path = fs::canonical(images[i].path);
    input.calibration_id = images[i].camera.calibration_id;
    input.camera = MakeCamera(images[i].camera);
    const auto [it, inserted] = calibrations.emplace(input.calibration_id, input.camera);
    Require(inserted || (it->second.model_id == input.camera.model_id &&
                         it->second.width == input.camera.width &&
                         it->second.height == input.camera.height &&
                         it->second.params == input.camera.params),
            CM_SPARSE_INVALID_ARGUMENT,
            "Images sharing calibration_id have different calibration");
    auto lower_extension = [](const fs::path& file_path) {
      std::string ext = file_path.extension().string();
      std::transform(
          ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
      return ext;
    };
    auto is_supported_extension = [](const std::string& ext) {
      return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".heic";
    };
    std::string extension = lower_extension(fs::path(images[i].path));
    if (!is_supported_extension(extension)) {
      extension = lower_extension(input.path);
    }
    Require(is_supported_extension(extension),
            CM_SPARSE_INVALID_ARGUMENT,
            "Supported image extensions: jpg, jpeg, png, heic");
    char name[32];
    std::snprintf(name, sizeof(name), "%06zu", i + 1);
    input.name = name + extension;
    job->images.push_back(std::move(input));
  }
  return job;
}
}  // namespace

extern "C" {
uint32_t cm_sparse_abi_version(void) { return CM_SPARSE_ABI_VERSION; }

cm_sparse_options cm_sparse_default_options(void) {
  cm_sparse_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = CM_SPARSE_ABI_VERSION;
  options.max_image_size = 960;
  options.max_num_features = 8192;
  options.num_threads = 2;
  options.sequential_overlap = 10;
  options.keyframe_stride = 8;
  options.max_images = 256;
  options.max_num_pairs = 4096;
  options.max_runtime_seconds = 300;
  options.first_octave = -1;
  options.matching_cache_bytes = 32ull * 1024 * 1024;
  options.minimum_registered_fraction = 0.9;
  return options;
}

cm_sparse_pose_refinement_options cm_sparse_default_pose_refinement_options(void) {
  cm_sparse_pose_refinement_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = CM_SPARSE_ABI_VERSION;
  options.max_num_iterations = 20;
  options.max_translation_change = 0.15;
  options.max_rotation_change_radians = 0.08726646259971647;
  return options;
}

cm_sparse_rough_pose_options cm_sparse_default_rough_pose_options(void) {
  cm_sparse_rough_pose_options options{};
  options.struct_size = sizeof(options);
  options.abi_version = CM_SPARSE_ABI_VERSION;
  options.refine_intrinsics = 1;
  options.refine_principal_point = 0;
  options.ba_passes = 2;
  options.max_ba_iterations = 50;
  options.initial_max_reproj_error = 15.0;
  options.min_tri_angle_deg = 1.0;
  options.minimum_registered_fraction = 0.5;
  return options;
}

cm_sparse_status cm_sparse_job_create(const cm_sparse_image* images,
                                      size_t image_count,
                                      const cm_sparse_options* options,
                                      const char* output_path,
                                      const char* metallib_path,
                                      cm_sparse_job** output,
                                      char* error_buffer,
                                      size_t error_capacity) {
  if (output) *output = nullptr;
  CopyError("", error_buffer, error_capacity);
  try {
    Require(output != nullptr, CM_SPARSE_INVALID_ARGUMENT, "Missing required argument");
    auto job = CreateJobCore(
        images, image_count, options, output_path, metallib_path, /*use_default_pairs=*/true);
    *output = job.release();
    return CM_SPARSE_SUCCESS;
  } catch (const Failure& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return error.status;
  } catch (const std::bad_alloc&) {
    CopyError("Not enough memory", error_buffer, error_capacity);
    return CM_SPARSE_RESOURCE_ERROR;
  } catch (const fs::filesystem_error& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return CM_SPARSE_IO_ERROR;
  } catch (const std::exception& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  } catch (...) {
    CopyError("Unknown native error", error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  }
}

cm_sparse_status cm_sparse_job_create_with_poses(
    const cm_sparse_image* images,
    const cm_sparse_pose* poses,
    size_t image_count,
    const cm_sparse_options* options,
    const cm_sparse_pose_refinement_options* refinement_options,
    const char* output_path,
    const char* metallib_path,
    cm_sparse_job** output,
    char* error_buffer,
    size_t error_capacity) {
  if (output) *output = nullptr;
  CopyError("", error_buffer, error_capacity);
  try {
    Require(output && poses && options && refinement_options && image_count >= 3,
            CM_SPARSE_INVALID_ARGUMENT,
            "Known-pose refinement needs at least three poses and required arguments");
    ValidateOptions(*options);
    Require(options->refine_intrinsics == 0,
            CM_SPARSE_INVALID_ARGUMENT,
            "Known-pose refinement requires fixed intrinsics");
    ValidateRefinementOptions(*refinement_options);
    cm_sparse_job* created = nullptr;
    const auto status = cm_sparse_job_create(images,
                                             image_count,
                                             options,
                                             output_path,
                                             metallib_path,
                                             &created,
                                             error_buffer,
                                             error_capacity);
    if (status != CM_SPARSE_SUCCESS) return status;
    std::unique_ptr<cm_sparse_job> job(created);
    job->refinement_options = *refinement_options;
    job->initial_cam_from_world.reserve(image_count);
    for (size_t i = 0; i < image_count; ++i) {
      job->initial_cam_from_world.push_back(MakeCamFromWorld(poses[i]));
    }
    *output = job.release();
    return CM_SPARSE_SUCCESS;
  } catch (const Failure& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return error.status;
  } catch (const std::bad_alloc&) {
    CopyError("Not enough memory", error_buffer, error_capacity);
    return CM_SPARSE_RESOURCE_ERROR;
  } catch (const std::exception& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  } catch (...) {
    CopyError("Unknown native error", error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  }
}

cm_sparse_status cm_sparse_job_create_with_pairs(const cm_sparse_image* images,
                                                 size_t image_count,
                                                 const cm_sparse_pair* pairs,
                                                 size_t pair_count,
                                                 const cm_sparse_options* options,
                                                 const char* output_path,
                                                 const char* metallib_path,
                                                 cm_sparse_job** output,
                                                 char* error_buffer,
                                                 size_t error_capacity) {
  if (output) *output = nullptr;
  CopyError("", error_buffer, error_capacity);
  try {
    Require(output && options, CM_SPARSE_INVALID_ARGUMENT, "Missing required argument");
    ValidateOptions(*options);
    auto normalized = NormalizeCustomPairs(pairs, pair_count, image_count, options->max_num_pairs);
    auto job = CreateJobCore(
        images, image_count, options, output_path, metallib_path, /*use_default_pairs=*/false);
    job->pairs = std::move(normalized);
    *output = job.release();
    return CM_SPARSE_SUCCESS;
  } catch (const Failure& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return error.status;
  } catch (const std::bad_alloc&) {
    CopyError("Not enough memory", error_buffer, error_capacity);
    return CM_SPARSE_RESOURCE_ERROR;
  } catch (const std::exception& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  } catch (...) {
    CopyError("Unknown native error", error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  }
}

cm_sparse_status cm_sparse_job_create_with_rough_poses(
    const cm_sparse_image* images,
    const cm_sparse_pose* poses,
    size_t image_count,
    const cm_sparse_pair* pairs,
    size_t pair_count,
    const cm_sparse_options* options,
    const cm_sparse_rough_pose_options* rough_options,
    const char* output_path,
    const char* metallib_path,
    cm_sparse_job** output,
    char* error_buffer,
    size_t error_capacity) {
  if (output) *output = nullptr;
  CopyError("", error_buffer, error_capacity);
  try {
    Require(output && poses && options && rough_options && image_count >= 3,
            CM_SPARSE_INVALID_ARGUMENT,
            "Rough-pose refinement needs at least three poses and required arguments");
    ValidateOptions(*options);
    ValidateRoughPoseOptions(*rough_options);
    std::vector<std::pair<size_t, size_t>> normalized;
    const bool has_custom_pairs = (pairs != nullptr || pair_count != 0);
    if (has_custom_pairs) {
      normalized = NormalizeCustomPairs(pairs, pair_count, image_count, options->max_num_pairs);
    }
    auto job = CreateJobCore(images,
                             image_count,
                             options,
                             output_path,
                             metallib_path,
                             /*use_default_pairs=*/!has_custom_pairs);
    if (has_custom_pairs) {
      job->pairs = std::move(normalized);
    }
    job->rough_pose_mode = true;
    job->rough_options = *rough_options;
    job->initial_cam_from_world.reserve(image_count);
    for (size_t i = 0; i < image_count; ++i) {
      job->initial_cam_from_world.push_back(MakeCamFromWorld(poses[i]));
    }
    *output = job.release();
    return CM_SPARSE_SUCCESS;
  } catch (const Failure& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return error.status;
  } catch (const std::bad_alloc&) {
    CopyError("Not enough memory", error_buffer, error_capacity);
    return CM_SPARSE_RESOURCE_ERROR;
  } catch (const std::exception& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  } catch (...) {
    CopyError("Unknown native error", error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  }
}

cm_sparse_status cm_sparse_job_create_with_partial_rough_poses(
    const cm_sparse_image* images,
    const cm_sparse_pose* poses,
    const uint8_t* pose_valid,
    size_t image_count,
    const cm_sparse_pair* pairs,
    size_t pair_count,
    const cm_sparse_options* options,
    const cm_sparse_rough_pose_options* rough_options,
    const char* output_path,
    const char* metallib_path,
    cm_sparse_job** output,
    char* error_buffer,
    size_t error_capacity) {
  if (output) *output = nullptr;
  CopyError("", error_buffer, error_capacity);
  try {
    Require(output && poses && pose_valid && options && rough_options && image_count >= 3,
            CM_SPARSE_INVALID_ARGUMENT,
            "Partial rough-pose refinement needs at least three images and required arguments");
    ValidateOptions(*options);
    ValidateRoughPoseOptions(*rough_options);
    size_t valid_count = 0;
    for (size_t i = 0; i < image_count; ++i) {
      Require(pose_valid[i] <= 1, CM_SPARSE_INVALID_ARGUMENT, "pose_valid entries must be 0 or 1");
      if (pose_valid[i] != 0) ++valid_count;
    }
    Require(valid_count >= 3,
            CM_SPARSE_INVALID_ARGUMENT,
            "Partial rough-pose refinement requires at least three valid seed poses");
    std::vector<std::pair<size_t, size_t>> normalized;
    const bool has_custom_pairs = (pairs != nullptr || pair_count != 0);
    if (has_custom_pairs) {
      normalized = NormalizeCustomPairs(pairs, pair_count, image_count, options->max_num_pairs);
    }
    auto job = CreateJobCore(images,
                             image_count,
                             options,
                             output_path,
                             metallib_path,
                             /*use_default_pairs=*/!has_custom_pairs);
    if (has_custom_pairs) {
      job->pairs = std::move(normalized);
    }
    job->rough_pose_mode = true;
    job->rough_options = *rough_options;
    job->initial_cam_from_world.reserve(image_count);
    job->initial_pose_valid.reserve(image_count);
    for (size_t i = 0; i < image_count; ++i) {
      const bool valid = (pose_valid[i] != 0);
      job->initial_pose_valid.push_back(valid);
      job->initial_cam_from_world.push_back(valid ? MakeCamFromWorld(poses[i]) : colmap::Rigid3d());
    }
    *output = job.release();
    return CM_SPARSE_SUCCESS;
  } catch (const Failure& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return error.status;
  } catch (const std::bad_alloc&) {
    CopyError("Not enough memory", error_buffer, error_capacity);
    return CM_SPARSE_RESOURCE_ERROR;
  } catch (const std::exception& error) {
    CopyError(error.what(), error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  } catch (...) {
    CopyError("Unknown native error", error_buffer, error_capacity);
    return CM_SPARSE_INTERNAL_ERROR;
  }
}

cm_sparse_status cm_sparse_job_copy_refined_poses(const cm_sparse_job* job,
                                                  cm_sparse_pose* poses,
                                                  size_t pose_count) {
  if (!job || !poses || !job->succeeded || job->initial_cam_from_world.empty() ||
      pose_count != job->images.size() || pose_count != job->refined_poses.size()) {
    return CM_SPARSE_INVALID_ARGUMENT;
  }
  std::copy(job->refined_poses.begin(), job->refined_poses.end(), poses);
  return CM_SPARSE_SUCCESS;
}

cm_sparse_status cm_sparse_job_run(cm_sparse_job* job,
                                   cm_sparse_progress_callback progress,
                                   void* context,
                                   cm_sparse_result* result) {
  if (!job || !result) return CM_SPARSE_INVALID_ARGUMENT;
  if (job->used.exchange(true)) return CM_SPARSE_INVALID_ARGUMENT;
  try {
    std::unique_lock<std::mutex> lock(active_job_mutex, std::try_to_lock);
    Require(lock.owns_lock(), CM_SPARSE_RESOURCE_ERROR, "Another sparse reconstruction is running");
    job->started = Clock::now();
    job->progress = progress;
    job->context = context;
    job->Check();
    @autoreleasepool {
      *result = Run(*job);
    }
    job->succeeded = true;
    return CM_SPARSE_SUCCESS;
  } catch (const Failure& error) {
    try {
      job->error = error.what();
    } catch (...) {
    }
    return error.status;
  } catch (const std::bad_alloc&) {
    // Keep the diagnostic small enough for common string inline storage.
    try {
      job->error = "Out of memory";
    } catch (...) {
    }
    return CM_SPARSE_RESOURCE_ERROR;
  } catch (const fs::filesystem_error& error) {
    try {
      job->error = error.what();
    } catch (...) {
    }
    return CM_SPARSE_IO_ERROR;
  } catch (const std::exception& error) {
    try {
      job->error = error.what();
    } catch (...) {
    }
    return CM_SPARSE_INTERNAL_ERROR;
  } catch (...) {
    try {
      job->error = "Native error";
    } catch (...) {
    }
    return CM_SPARSE_INTERNAL_ERROR;
  }
}

void cm_sparse_job_cancel(cm_sparse_job* job) {
  if (job) job->cancelled.store(true);
}
const char* cm_sparse_job_error(const cm_sparse_job* job) {
  return job ? job->error.c_str() : "Invalid job";
}
void cm_sparse_job_destroy(cm_sparse_job* job) { delete job; }
}  // extern "C"
