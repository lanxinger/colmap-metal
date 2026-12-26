// Copyright (c) 2026 Plinth. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "ColmapSparse.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace colmap_sparse {

// Build tracks from verified database matches, then jointly refine the supplied
// camera poses and points. Images are registered in input order and retained in
// the caller's world frame. Throws on invalid input, cancellation, or
// rejection.
std::shared_ptr<colmap::Reconstruction> TriangulateAndRefineKnownPoses(
    const std::shared_ptr<colmap::Database>& database,
    const std::filesystem::path& image_path,
    const std::vector<colmap::image_t>& image_ids,
    const std::vector<colmap::Rigid3d>& initial_cam_from_world,
    const cm_sparse_pose_refinement_options& options,
    int num_threads,
    const std::function<bool()>& check_if_stopped);

// Internal solver seam. The reconstruction must already contain triangulated
// tracks. Throws on unusable observations, cancellation, or rejected
// refinement. Callers must discard the candidate on failure.
void RefineKnownPoses(
    colmap::Reconstruction& reconstruction,
    const std::vector<colmap::image_t>& image_ids,
    const std::vector<colmap::Rigid3d>& initial_cam_from_world,
    const cm_sparse_pose_refinement_options& options,
    int num_threads,
    const std::function<bool()>& check_if_stopped);

// Hybrid rough-pose refinement (e.g. seeded from VGGT-mu). Triangulates with
// generous reprojection error under rough poses, runs iterative Huber BA with
// optional intrinsics refinement and outlier filtering, drops unsupported
// cameras, optionally registers remaining images incrementally when
// pose_valid contains false entries (or empty to treat all poses as valid),
// and finishes with a least-squares BA fixing TWO_CAMS_FROM_WORLD.
std::shared_ptr<colmap::Reconstruction> TriangulateAndRefineRoughPoses(
    const std::shared_ptr<colmap::Database>& database,
    const std::filesystem::path& image_path,
    const std::vector<colmap::image_t>& image_ids,
    const std::vector<colmap::Rigid3d>& initial_cam_from_world,
    const std::vector<bool>& pose_valid,
    const cm_sparse_rough_pose_options& options,
    int num_threads,
    const std::function<bool()>& check_if_stopped);

}  // namespace colmap_sparse
