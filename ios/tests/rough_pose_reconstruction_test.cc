// Copyright (c) 2026 Plinth. SPDX-License-Identifier: BSD-3-Clause
#include "colmap/scene/database_sqlite.h"
#include "colmap/sensor/bitmap.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "pose_refinement.h"
#include <unistd.h>

namespace {
void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

struct ImageDirectory {
  std::filesystem::path path;

  ImageDirectory() {
    auto pattern =
        (std::filesystem::temp_directory_path() / "colmap-rough-poses-XXXXXX")
            .string();
    Require(mkdtemp(pattern.data()) != nullptr,
            "Cannot create fixture image directory");
    path = pattern;
  }

  ~ImageDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
};

struct SyntheticScene {
  ImageDirectory image_directory;
  std::shared_ptr<colmap::Database> database;
  colmap::camera_t camera_id = colmap::kInvalidCameraId;
  std::vector<colmap::image_t> image_ids;
  std::vector<colmap::Rigid3d> true_cam_from_world;
  std::vector<colmap::Rigid3d> initial_cam_from_world;
  size_t num_points = 0;
};

SyntheticScene BuildSyntheticScene(size_t camera_count,
                                   size_t supported_cameras,
                                   double true_focal,
                                   double initial_focal,
                                   double rotation_error_degrees,
                                   double translation_error,
                                   size_t pair_window) {
  constexpr size_t kNumPoints = 72;
  const double degrees_to_radians = std::acos(-1.0) / 180.0;
  SyntheticScene scene;
  scene.num_points = kNumPoints;
  scene.database = colmap::Database::Open(colmap::kInMemorySqliteDatabasePath);

  auto camera = colmap::Camera::CreateFromModelId(
      1, colmap::CameraModelId::kSimpleRadial, initial_focal, 640, 480);
  camera.params = {initial_focal, 320.0, 240.0, 0.0};
  camera.source = colmap::CameraSource::USER;
  scene.camera_id = scene.database->WriteCamera(camera);

  colmap::Rig rig;
  rig.AddRefSensor(camera.SensorId());
  const auto rig_id = scene.database->WriteRig(rig);

  const colmap::Rigid3d world_from_scene(
      Eigen::Quaterniond(
          Eigen::AngleAxisd(0.31, Eigen::Vector3d(0.3, 0.4, 0.5).normalized())),
      Eigen::Vector3d(1.5, -2.0, 1.0));
  std::vector<Eigen::Vector3d> points;
  points.reserve(kNumPoints);
  for (size_t i = 0; i < kNumPoints; ++i) {
    points.push_back(world_from_scene *
                     Eigen::Vector3d(-0.55 + 0.16 * (i % 9),
                                     -0.45 + 0.13 * ((i / 9) % 8),
                                     3.0 + 0.19 * (i % 5)));
  }

  colmap::Bitmap bitmap(640, 480, true);
  bitmap.Fill(colmap::BitmapColor<uint8_t>(40, 80, 120));

  const Eigen::Vector3d scene_center(0.0, 0.0, 3.4);
  for (size_t i = 0; i < camera_count; ++i) {
    const double t =
        camera_count > 1 ? double(i) / double(camera_count - 1) : 0.0;
    const double angle = -0.35 + 0.70 * t;
    const double radius = 3.2;
    const Eigen::Vector3d cam_pos_scene(
        radius * std::sin(angle),
        0.04 * (i % 2 ? 1.0 : -1.0),
        scene_center.z() - radius * std::cos(angle));
    const Eigen::Vector3d forward = (scene_center - cam_pos_scene).normalized();
    const Eigen::Vector3d right =
        Eigen::Vector3d::UnitY().cross(forward).normalized();
    const Eigen::Vector3d down = forward.cross(right).normalized();
    Eigen::Matrix3d rot_scene_from_cam;
    rot_scene_from_cam.col(0) = right;
    rot_scene_from_cam.col(1) = down;
    rot_scene_from_cam.col(2) = forward;
    const colmap::Rigid3d scene_from_cam(
        Eigen::Quaterniond(rot_scene_from_cam).normalized(), cam_pos_scene);
    const colmap::Rigid3d true_world_from_cam =
        world_from_scene * scene_from_cam;
    colmap::Rigid3d initial_world_from_cam = true_world_from_cam;
    if (i != 0 && i < supported_cameras) {
      const Eigen::Vector3d dir(
          i % 2 ? 1.0 : -1.0, i % 3 ? 0.7 : -0.7, i % 2 ? 0.4 : -0.5);
      initial_world_from_cam.translation() +=
          translation_error * dir.normalized();
      initial_world_from_cam.rotation() =
          Eigen::Quaterniond(
              Eigen::AngleAxisd(rotation_error_degrees * degrees_to_radians,
                                dir.normalized())) *
          true_world_from_cam.rotation();
    }
    scene.true_cam_from_world.push_back(colmap::Inverse(true_world_from_cam));
    scene.initial_cam_from_world.push_back(
        colmap::Inverse(initial_world_from_cam));

    colmap::Image image;
    image.SetImageId(static_cast<colmap::image_t>(10 + i * 7));
    image.SetName(std::to_string(i) + ".png");
    image.SetCameraId(scene.camera_id);
    scene.database->WriteImage(image, /*use_image_id=*/true);
    scene.image_ids.push_back(image.ImageId());

    colmap::Frame frame;
    frame.SetRigId(rig_id);
    frame.AddDataId(image.DataId());
    scene.database->WriteFrame(frame);
    Require(bitmap.Write(scene.image_directory.path / image.Name()),
            "Cannot write fixture image");

    colmap::FeatureKeypoints keypoints;
    if (i < supported_cameras) {
      keypoints.reserve(kNumPoints);
      for (const auto& point : points) {
        const Eigen::Vector3d p_cam = scene.true_cam_from_world.back() * point;
        Require(p_cam.z() > 0.1, "Synthetic point is behind camera");
        const double u = true_focal * (p_cam.x() / p_cam.z()) + 320.0;
        const double v = true_focal * (p_cam.y() / p_cam.z()) + 240.0;
        keypoints.emplace_back(static_cast<float>(u),
                               static_cast<float>(v),
                               1.0f,
                               0.0f);
      }
    }
    scene.database->WriteKeypoints(image.ImageId(), keypoints);
  }

  for (size_t i = 0; i < supported_cameras; ++i) {
    for (size_t j = i + 1;
         j < supported_cameras && j <= i + pair_window;
         ++j) {
      colmap::TwoViewGeometry geometry;
      geometry.config = colmap::TwoViewGeometry::CALIBRATED;
      for (colmap::point2D_t p = 0; p < kNumPoints; ++p) {
        geometry.inlier_matches.emplace_back(p, p);
      }
      scene.database->WriteTwoViewGeometry(
          scene.image_ids[i], scene.image_ids[j], geometry);
    }
  }
  return scene;
}

void CheckSimilarityInvariantGeometry(
    const colmap::Reconstruction& reconstruction,
    const std::vector<colmap::image_t>& image_ids,
    const std::vector<colmap::Rigid3d>& true_cam_from_world,
    const std::vector<size_t>& indices,
    double max_rotation_error_rad,
    double max_baseline_ratio_error) {
  Require(indices.size() >= 2, "Need at least two cameras to check geometry");
  const size_t ref_a = indices.front();
  const size_t ref_b = indices.back();
  const Eigen::Vector3d gt_center_a =
      true_cam_from_world[ref_a].TgtOriginInSrc();
  const Eigen::Vector3d gt_center_b =
      true_cam_from_world[ref_b].TgtOriginInSrc();
  const double gt_scale = (gt_center_b - gt_center_a).norm();
  const Eigen::Vector3d est_center_a =
      reconstruction.Image(image_ids[ref_a]).CamFromWorld().TgtOriginInSrc();
  const Eigen::Vector3d est_center_b =
      reconstruction.Image(image_ids[ref_b]).CamFromWorld().TgtOriginInSrc();
  const double est_scale = (est_center_b - est_center_a).norm();
  Require(gt_scale > 1e-6 && est_scale > 1e-6,
          "Degenerate baseline in geometry check");

  for (size_t a = 0; a < indices.size(); ++a) {
    const size_t i = indices[a];
    const auto& est_i = reconstruction.Image(image_ids[i]).CamFromWorld();
    const auto& gt_i = true_cam_from_world[i];
    for (size_t b = a + 1; b < indices.size(); ++b) {
      const size_t j = indices[b];
      const auto& est_j = reconstruction.Image(image_ids[j]).CamFromWorld();
      const auto& gt_j = true_cam_from_world[j];

      const Eigen::Quaterniond est_rel = est_j.rotation() * est_i.rotation().inverse();
      const Eigen::Quaterniond gt_rel = gt_j.rotation() * gt_i.rotation().inverse();
      const double rot_err = est_rel.angularDistance(gt_rel);
      Require(rot_err < max_rotation_error_rad,
              "Relative rotation error too large for pair (" +
                  std::to_string(i) + ", " + std::to_string(j) +
                  "): " + std::to_string(rot_err));

      const double est_ratio =
          (est_j.TgtOriginInSrc() - est_i.TgtOriginInSrc()).norm() / est_scale;
      const double gt_ratio =
          (gt_j.TgtOriginInSrc() - gt_i.TgtOriginInSrc()).norm() / gt_scale;
      const double ratio_err = std::abs(est_ratio - gt_ratio);
      Require(ratio_err < max_baseline_ratio_error,
              "Normalized baseline ratio error too large for pair (" +
                  std::to_string(i) + ", " + std::to_string(j) +
                  "): " + std::to_string(ratio_err));
    }
  }
}

void TestFullRoughPoseWithFocalRefinement() {
  constexpr double kTrueFocal = 760.0;
  constexpr double kInitialFocal = 715.0;
  auto scene = BuildSyntheticScene(/*camera_count=*/6,
                                   /*supported_cameras=*/6,
                                   kTrueFocal,
                                   kInitialFocal,
                                   /*rotation_error_degrees=*/2.5,
                                   /*translation_error=*/0.04,
                                   /*pair_window=*/6);
  auto options = cm_sparse_default_rough_pose_options();
  options.refine_intrinsics = 1;
  options.refine_principal_point = 0;
  options.ba_passes = 3;
  options.max_ba_iterations = 100;
  options.initial_max_reproj_error = 45.0;
  options.minimum_registered_fraction = 1.0;

  auto reconstruction =
      colmap_sparse::TriangulateAndRefineRoughPoses(scene.database,
                                                    scene.image_directory.path,
                                                    scene.image_ids,
                                                    scene.initial_cam_from_world,
                                                    /*pose_valid=*/{},
                                                    options,
                                                    1,
                                                    [] { return false; });
  Require(reconstruction->NumRegImages() == 6,
          "Expected all 6 cameras registered, got " +
              std::to_string(reconstruction->NumRegImages()));
  Require(reconstruction->NumPoints3D() >= (scene.num_points * 9) / 10,
          "Expected at least 90% of points triangulated, got " +
              std::to_string(reconstruction->NumPoints3D()));
  const double mean_error = reconstruction->ComputeMeanReprojectionError();
  Require(mean_error < 0.1,
          "Expected mean reprojection error < 0.1 px, got " +
              std::to_string(mean_error));
  const double refined_focal =
      reconstruction->Camera(scene.camera_id).FocalLength();
  Require(std::abs(refined_focal - kTrueFocal) / kTrueFocal < 0.02,
          "Refined focal length did not converge near true focal: " +
              std::to_string(refined_focal));
  CheckSimilarityInvariantGeometry(*reconstruction,
                                   scene.image_ids,
                                   scene.true_cam_from_world,
                                   {0, 1, 2, 3, 4, 5},
                                   0.01,
                                   0.01);
  std::printf(
      "PASS full rough-pose BA with focal refinement (f=%.2f, err=%.4f px, "
      "pts=%zu)\n",
      refined_focal,
      mean_error,
      reconstruction->NumPoints3D());
}

void TestUnsupportedCameraPruned() {
  auto scene = BuildSyntheticScene(/*camera_count=*/6,
                                   /*supported_cameras=*/5,
                                   760.0,
                                   760.0,
                                   /*rotation_error_degrees=*/1.0,
                                   /*translation_error=*/0.02,
                                   /*pair_window=*/6);
  auto options = cm_sparse_default_rough_pose_options();
  options.refine_intrinsics = 0;
  options.minimum_registered_fraction = 0.8;

  auto reconstruction =
      colmap_sparse::TriangulateAndRefineRoughPoses(scene.database,
                                                    scene.image_directory.path,
                                                    scene.image_ids,
                                                    scene.initial_cam_from_world,
                                                    /*pose_valid=*/{},
                                                    options,
                                                    1,
                                                    [] { return false; });
  Require(reconstruction->NumRegImages() == 5,
          "Expected 5 registered cameras after pruning unsupported view, got " +
              std::to_string(reconstruction->NumRegImages()));
  const auto reg_ids = reconstruction->RegImageIds();
  Require(std::find(reg_ids.begin(), reg_ids.end(), scene.image_ids.back()) ==
              reg_ids.end(),
          "Unsupported camera must not be registered");
  const double mean_error = reconstruction->ComputeMeanReprojectionError();
  Require(mean_error < 0.1,
          "Expected mean reprojection error < 0.1 px, got " +
              std::to_string(mean_error));
  CheckSimilarityInvariantGeometry(*reconstruction,
                                   scene.image_ids,
                                   scene.true_cam_from_world,
                                   {0, 1, 2, 3, 4},
                                   0.01,
                                   0.01);
  std::printf("PASS unsupported camera pruned (reg=%zu/6, err=%.4f px)\n",
              reconstruction->NumRegImages(),
              mean_error);
}

void TestMinimumRegisteredFractionRejected() {
  auto scene = BuildSyntheticScene(/*camera_count=*/6,
                                   /*supported_cameras=*/5,
                                   760.0,
                                   760.0,
                                   /*rotation_error_degrees=*/1.5,
                                   /*translation_error=*/0.02,
                                   /*pair_window=*/6);
  auto options = cm_sparse_default_rough_pose_options();
  options.refine_intrinsics = 0;
  options.minimum_registered_fraction = 0.95;

  bool threw = false;
  try {
    colmap_sparse::TriangulateAndRefineRoughPoses(scene.database,
                                                  scene.image_directory.path,
                                                  scene.image_ids,
                                                  scene.initial_cam_from_world,
                                                  /*pose_valid=*/{},
                                                  options,
                                                  1,
                                                  [] { return false; });
  } catch (const std::runtime_error& error) {
    Require(std::string(error.what()).find("minimum_registered_fraction") !=
                std::string::npos,
            "Unexpected error message: " + std::string(error.what()));
    threw = true;
  }
  Require(threw,
          "Expected rejection when minimum_registered_fraction is not met");
  std::printf("PASS minimum_registered_fraction rejection\n");
}

void TestPartialRoughPoseHybridSfM() {
  auto scene = BuildSyntheticScene(/*camera_count=*/8,
                                   /*supported_cameras=*/8,
                                   760.0,
                                   760.0,
                                   /*rotation_error_degrees=*/1.0,
                                   /*translation_error=*/0.02,
                                   /*pair_window=*/4);
  const std::vector<bool> pose_valid = {
      true, true, true, true, true, false, false, false};
  auto initial_poses = scene.initial_cam_from_world;
  for (size_t i = 5; i < initial_poses.size(); ++i) {
    initial_poses[i] = colmap::Rigid3d();
  }
  auto options = cm_sparse_default_rough_pose_options();
  options.refine_intrinsics = 0;
  options.ba_passes = 2;
  options.max_ba_iterations = 80;
  options.minimum_registered_fraction = 0.9;

  auto reconstruction =
      colmap_sparse::TriangulateAndRefineRoughPoses(scene.database,
                                                    scene.image_directory.path,
                                                    scene.image_ids,
                                                    initial_poses,
                                                    pose_valid,
                                                    options,
                                                    1,
                                                    [] { return false; });
  Require(reconstruction->NumRegImages() == 8,
          "Expected all 8 cameras registered via partial rough-pose hybrid "
          "SfM, got " +
              std::to_string(reconstruction->NumRegImages()));
  Require(reconstruction->NumPoints3D() >= (scene.num_points * 9) / 10,
          "Expected at least 90% of points triangulated, got " +
              std::to_string(reconstruction->NumPoints3D()));
  const double mean_error = reconstruction->ComputeMeanReprojectionError();
  Require(mean_error < 0.1,
          "Expected mean reprojection error < 0.1 px, got " +
              std::to_string(mean_error));
  CheckSimilarityInvariantGeometry(*reconstruction,
                                   scene.image_ids,
                                   scene.true_cam_from_world,
                                   {0, 1, 2, 3, 4, 5, 6, 7},
                                   0.01,
                                   0.01);
  std::printf(
      "PASS partial rough-pose hybrid SfM (reg=%zu/8, err=%.4f px, pts=%zu)\n",
      reconstruction->NumRegImages(),
      mean_error,
      reconstruction->NumPoints3D());
}

void TestCancellationPropagation() {
  auto scene = BuildSyntheticScene(/*camera_count=*/4,
                                   /*supported_cameras=*/4,
                                   760.0,
                                   760.0,
                                   /*rotation_error_degrees=*/1.0,
                                   /*translation_error=*/0.02,
                                   /*pair_window=*/4);
  auto options = cm_sparse_default_rough_pose_options();
  bool threw = false;
  try {
    colmap_sparse::TriangulateAndRefineRoughPoses(scene.database,
                                                  scene.image_directory.path,
                                                  scene.image_ids,
                                                  scene.initial_cam_from_world,
                                                  /*pose_valid=*/{},
                                                  options,
                                                  1,
                                                  [] { return true; });
  } catch (const std::runtime_error& error) {
    Require(
        std::string(error.what()).find("cancelled") != std::string::npos,
        "Expected cancellation message, got: " + std::string(error.what()));
    threw = true;
  }
  Require(threw, "Expected cancellation exception");
  std::printf("PASS rough-pose cancellation propagation\n");
}
}  // namespace

int main() {
  size_t failed = 0;
  const std::array<std::pair<const char*, void (*)()>, 5> tests = {{
      {"full rough-pose BA with focal refinement",
       &TestFullRoughPoseWithFocalRefinement},
      {"unsupported camera pruned", &TestUnsupportedCameraPruned},
      {"minimum_registered_fraction rejected",
       &TestMinimumRegisteredFractionRejected},
      {"partial rough-pose hybrid SfM", &TestPartialRoughPoseHybridSfM},
      {"cancellation propagation", &TestCancellationPropagation},
  }};
  for (const auto& [name, fn] : tests) {
    try {
      fn();
    } catch (const std::exception& error) {
      ++failed;
      std::fprintf(stderr, "FAIL %s: %s\n", name, error.what());
    }
  }
  return failed == 0 ? 0 : 1;
}
