#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
sdk=${UCC_WINDOWS_SDK:-$(find /mnt/c/VulkanSDK -mindepth 1 -maxdepth 1 -type d | sort -V | tail -1)}
[[ -f "$sdk/Lib/vulkan-1.lib" ]] || { echo "Set UCC_WINDOWS_SDK to the Windows Vulkan SDK directory under /mnt/c"; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for arg in "$@"; do
  if [[ "$arg" == "--cached" ]]; then
    x86_64-w64-mingw32-g++ -std=c++17 -O3 -static -I"$sdk/Include" \
      "$root/experimental/tinyllama/cached.cpp" "$sdk/Lib/vulkan-1.lib" -o "$tmp/cached.exe"
    UCC_CACHED="$tmp/cached.exe" python3 "$root/experimental/tinyllama/check.py" "$@"
    exit 0
  fi
  if [[ "$arg" == "--resident" ]]; then
    x86_64-w64-mingw32-g++ -std=c++17 -O3 -static -I"$sdk/Include" \
      "$root/experimental/tinyllama/resident.cpp" "$sdk/Lib/vulkan-1.lib" -o "$tmp/resident.exe"
    UCC_RESIDENT="$tmp/resident.exe" python3 "$root/experimental/tinyllama/check.py" "$@"
    exit 0
  fi
done
x86_64-w64-mingw32-g++ -std=c++17 -O3 -static '-DBACKEND="vk.h"' \
  -I"$sdk/Include" "$root/runner.cpp" "$sdk/Lib/vulkan-1.lib" -o "$tmp/runner.exe"
cat >"$tmp/bridge" <<'BRIDGE'
#!/usr/bin/env bash
set -eu
shader=$(wslpath -w "$1")
exec "$(dirname "$0")/runner.exe" "$shader" "${@:2}"
BRIDGE
chmod +x "$tmp/bridge"
UCC_VK_RUNNER="$tmp/bridge" python3 "$root/experimental/tinyllama/check.py" "$@"
