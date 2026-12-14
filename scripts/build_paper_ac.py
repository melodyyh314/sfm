#!/usr/bin/env python3
"""Build an isolated ACCV2012 AC-SfM method overlay on OpenMVG.

Keep upstream untouched. Each textual change is checked and the resulting
source diff is saved for review. This is a method reimplementation, not a
claim of reproducing the unpublished 2012 source or numerical outputs.
"""
from pathlib import Path
import difflib
import hashlib
import json
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party/openMVG/src"
BUILD = ROOT / "build/openmvg"
OUT = ROOT / "build/paper_ac"


def change(source, before, after):
    if before not in source:
        raise ValueError(f"Upstream source changed: {before[:90]}")
    return source.replace(before, after)


def flags(target):
    lines = (target / "flags.make").read_text().splitlines()
    return [arg for key in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS")
            for arg in shlex.split(next(x.split("=", 1)[1] for x in lines if x.startswith(key + " =")))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    diffs = []
    sources = {}
    paths = [
        "openMVG/matching_image_collection/F_ACRobust.hpp",
        "openMVG/matching_image_collection/H_ACRobust.hpp",
        "software/SfM/main_GeometricFilter.cpp",
        "openMVG/sfm/pipelines/sequential/sequential_SfM.cpp",
        "openMVG/sfm/pipelines/localization/SfM_Localizer.cpp",
        "openMVG/sfm/pipelines/sfm_robust_model_estimation.cpp",
    ]
    for path in paths:
        original = (SRC / path).read_text()
        edited = original
        if path.endswith("ACRobust.hpp"):
            edited = change(edited, "> KernelType::MINIMUM_SAMPLES *2.5", ">= KernelType::MINIMUM_SAMPLES *2.0")
        elif path.endswith("main_GeometricFilter.cpp"):
            for model in ("F", "H"):
                edited = change(edited, f"GeometricFilter_{model}Matrix_AC( 4.0,", f"GeometricFilter_{model}Matrix_AC( std::numeric_limits<double>::infinity(),")
        elif path.endswith("SfM_Localizer.cpp"):
            edited = change(edited, "> 2.5 * MINIMUM_SAMPLES", ">= 2.0 * MINIMUM_SAMPLES")
        elif path.endswith("sfm_robust_model_estimation.cpp"):
            edited = change(edited, "2.5 * KernelType::Solver::MINIMUM_SAMPLES", "2.0 * KernelType::Solver::MINIMUM_SAMPLES")
        else:
            edited = change(edited, "#include <functional>", '#include <functional>\n#include <cstdlib>\n#include "openMVG/matching/indMatch_utils.hpp"')
            edited = change(edited, "relativePose_info.initial_residual_tolerance = Square(4.0);", "relativePose_info.initial_residual_tolerance = std::numeric_limits<double>::infinity();")
            edited = change(edited, "relativePose_info.found_residual_precision = std::max(relativePose_info.found_residual_precision, 1.0);", "// ACCV2012: preserve the AC threshold without a 1px floor.")
            edited = change(edited, "const float fRequired_min_angle = 3.0f;", "const float fRequired_min_angle = 0.0f;")
            edited = change(edited, "const float fLimit_max_angle = 60.0f; // More than 60 degree, we cannot rely on matches for initial pair seeding", "const float fLimit_max_angle = 180.0f;")
            edited = change(edited, "std::max(4.0, map_ACThreshold_.at(I))", "map_ACThreshold_.at(I)")
            edited = change(edited, "std::max(4.0, map_ACThreshold_.at(J))", "map_ACThreshold_.at(J)")
            # Compare F with H (estimated on F inliers) when ranking seed pairs.
            edited = change(edited, "std::vector<std::pair<double, Pair>> scoring_per_pair;", '''std::vector<std::pair<double, Pair>> scoring_per_pair;
  matching::PairWiseMatches homographies;
  if (const char* h_path = std::getenv("ACSFM_H_MATCHES"))
    matching::Load(homographies, h_path);''')
            edited = change(edited, "scoring_per_pair.emplace_back(scoring_angle, current_pair);", '''{
              const auto h = homographies.find(current_pair);
              const double h_support = h == homographies.end() ? 0.0 : h->second.size();
              const double nonplanar = 1.0 - h_support / std::max(1.0, double(match_pair.second.size()));
              scoring_per_pair.emplace_back(scoring_angle * std::max(0.0, nonplanar), current_pair);
              }''')
            edited = change(edited, "const size_t nbOutliers_residualErr = RemoveOutliers_PixelResidualError(sfm_data_, dPrecision, 2);", '''size_t nbOutliers_residualErr = 0;
  for (auto track = sfm_data_.structure.begin(); track != sfm_data_.structure.end();) {
    auto& landmark = track->second;
    for (auto obs = landmark.obs.begin(); obs != landmark.obs.end();) {
      const auto* view = sfm_data_.views.at(obs->first).get();
      const auto* intrinsic = sfm_data_.intrinsics.at(view->id_intrinsic).get();
      const auto& pose = sfm_data_.poses.at(view->id_pose);
      const double threshold = map_ACThreshold_.at(obs->first);
      if (intrinsic->residual(pose(landmark.X), obs->second.x).norm() > threshold) {
        obs = landmark.obs.erase(obs); ++nbOutliers_residualErr;
      } else { ++obs; }
    }
    if (landmark.obs.size() < 2) track = sfm_data_.structure.erase(track);
    else ++track;
  }''')
            edited = change(edited, "const size_t nbOutliers_angleErr = RemoveOutliers_AngleError(sfm_data_, 2.0);", "const size_t nbOutliers_angleErr = 0; // Use AC reprojection precision for track validation.")
        destination = OUT / "src" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(edited)
        sources[path] = hashlib.sha256(edited.encode()).hexdigest()
        diffs.extend(difflib.unified_diff(original.splitlines(True), edited.splitlines(True), fromfile=path, tofile="paper_ac/" + path))
    (OUT / "source.patch").write_text("".join(diffs))
    sfm_target = BUILD / "openMVG/sfm/CMakeFiles/openMVG_sfm.dir"
    main_target = BUILD / "software/SfM/CMakeFiles/openMVG_main_GeometricFilter.dir"
    overlay_objects = []
    for path in paths:
        if not path.endswith(".cpp"):
            continue
        target = main_target if path.endswith("main_GeometricFilter.cpp") else sfm_target
        obj = OUT / (Path(path).stem + ".o")
        subprocess.run(["g++", "-I" + str(OUT / "src"), *flags(target), "-c", str(OUT / "src" / path), "-o", str(obj)], check=True)
        if path.endswith("main_GeometricFilter.cpp"):
            link = shlex.split((main_target / "link.txt").read_text())
            link = [str(obj) if a.endswith("main_GeometricFilter.cpp.o") else a for a in link]
            link[link.index("-o") + 1] = str(OUT / "geometric_filter")
            subprocess.run(link, cwd=BUILD / "software/SfM", check=True)
        else:
            overlay_objects.append(str(obj))
    sfm_main = BUILD / "software/SfM/CMakeFiles/openMVG_main_SfM.dir"
    link = shlex.split((sfm_main / "link.txt").read_text())
    link[link.index("-o") + 1] = str(OUT / "sfm")
    # Explicit objects before the static SfM library replace only these modules.
    insert = next(i for i, a in enumerate(link) if a.endswith("libopenMVG_sfm.a"))
    link[insert:insert] = overlay_objects
    subprocess.run(link, cwd=BUILD / "software/SfM", check=True)
    (OUT / "build_manifest.json").write_text(json.dumps({"sources_sha256": sources, "differences": "ACCV2012 method overlay; modern OpenMVG/Ceres/SIFT remain; exact 2012 output equivalence not claimed"}, indent=2) + "\n")
    print("BUILT", OUT / "sfm", OUT / "geometric_filter", flush=True)


if __name__ == "__main__":
    main()
