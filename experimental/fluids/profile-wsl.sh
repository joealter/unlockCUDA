#!/usr/bin/env bash
# Use a fresh bridge so old binaries cannot silently omit profiling.
set -euo pipefail
cd "$(dirname "$0")/../.."
sdk=${UCC_VULKAN_SDK:-/mnt/c/VulkanSDK/1.4.309.0}
export PATH="/usr/local/cuda/bin:$PATH"
if [[ ! -f "$sdk/Include/vulkan/vulkan.h" || ! -f "$sdk/Lib/vulkan-1.lib" ]]; then
    echo "Set UCC_VULKAN_SDK to your Windows SDK directory under /mnt/c/VulkanSDK." >&2
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
x86_64-w64-mingw32-g++ -std=c++17 -O3 -static '-DBACKEND="vk.h"' \
    -I"$sdk/Include" runner.cpp "$sdk/Lib/vulkan-1.lib" -o "$tmp/profile.exe"
cat >"$tmp/bridge" <<'BRIDGE'
#!/usr/bin/env bash
set -eu
shader=$(wslpath -w "$1")
exec "$(dirname "$0")/profile.exe" "$shader" "${@:2}"
BRIDGE
chmod +x "$tmp/bridge"
export UCC_VK_RUNNER="$tmp/bridge"
if [[ ${1:-} == --ptx ]]; then
    shift
    python3 -S experimental/ptx/benchmark.py "$@"
    exit 0
fi
python3 -S experimental/fluids/check.py vk --profile-gpu --compare-cuda "$@"
