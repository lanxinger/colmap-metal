#!/usr/bin/env bash
set -euo pipefail

mvs_enabled="${1:?Expected MVS setting: ON or OFF}"
case "$mvs_enabled" in
  OFF|ON) ;;
  *) echo "Unsupported CI configuration: MVS=$mvs_enabled" >&2; exit 1 ;;
esac

repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_dir"
# Isolate generated headers, dependency builds, and installed packages per MVS
# configuration.
build_dir="$repo_dir/build-mac/mvs-$mvs_enabled"
install_prefix="$build_dir/install"

cmake --version
cmake -S "$repo_dir" -B "$build_dir" \
  -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCCACHE_ENABLED=ON \
  -DCGAL_ENABLED=OFF \
  -DCUDA_ENABLED=OFF \
  -DDOWNLOAD_ENABLED=OFF \
  -DFETCH_ONNX=OFF \
  -DGUI_ENABLED=OFF \
  -DMETAL_ENABLED=ON \
  -DMVS_ENABLED="$mvs_enabled" \
  -DONNX_ENABLED=OFF \
  -DOPENGL_ENABLED=OFF \
  -DTESTS_ENABLED=ON \
  -DWERROR_ENABLED=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED="${FETCHCONTENT_FULLY_DISCONNECTED:-OFF}"
cmake --build "$build_dir"
ctest --test-dir "$build_dir" --output-on-failure --no-tests=error

cmake --install "$build_dir" --prefix "$install_prefix"
consumer_dir="$build_dir/consumer-sample-project"
cmake -S "$repo_dir/doc/sample-project" -B "$consumer_dir" \
  -GNinja \
  -DCMAKE_PREFIX_PATH="$install_prefix"
cmake --build "$consumer_dir"
"$consumer_dir/hello_world" --message colmap >/dev/null
