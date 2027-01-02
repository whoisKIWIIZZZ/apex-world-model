# 宿主侧：在独立网络的沙箱里运行 R5Reloaded。用法 box.sh <状态目录名> <沙箱内命令…>；GPU=<卡号> 时才给显卡。
set -euo pipefail
home=$(cd "$(dirname "$0")/.." && pwd); if [ -f "$home/local.env" ]; then . "$home/local.env"; fi; r5c=${R5C_WORK:?R5C 那套沙箱文件所在目录}; name=$1; shift
state=$home/state/$name; share=/dev/shm/r5r-$name; umask 077; ulimit -c 0
mkdir -p "$state"/{home,scratch,xdg,logs} "$share" "$home/logs"
flags=()
if [ -n "${GPU:-}" ]; then
  minor=$(nvidia-smi -i "$GPU" -q | awk '/Minor Number/ {print $NF}')
  bus=$(nvidia-smi -i "$GPU" --query-gpu=pci.bus_id --format=csv,noheader | tr A-Z a-z | sed 's/^0000//')
  for f in /dev/nvidiactl /dev/nvidia-modeset /dev/nvidia-uvm /dev/nvidia"$minor" /dev/dri/by-path/pci-"$bus"-*; do n=$(readlink -f "$f"); flags+=(--dev-bind "$n" "$n"); done
  flags+=(--ro-bind "$home/layer" /layer --setenv VK_LAYER_PATH /layer --setenv VK_INSTANCE_LAYERS VK_LAYER_R5C_offscreen --setenv OFFSCREEN_FRAMES /share/ --setenv VK_ICD_FILENAMES /usr/share/vulkan/icd.d/nvidia_icd.json)
fi
for p in /etc/ld.so.cache /etc/fonts /etc/X11 /etc/alternatives /etc/localtime /etc/nsswitch.conf /etc/ssl/certs /etc/passwd /etc/group /etc/hosts /etc/vulkan /etc/os-release /etc/machine-id; do [ -e "$p" ] && flags+=(--ro-bind "$p" "$p"); done
for f in online present possible; do flags+=(--ro-bind "$r5c/r5c-multi/cpus.txt" /sys/devices/system/cpu/$f); done
exec bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
  --proc /proc --dev /dev --ro-bind /sys /sys "${flags[@]}" \
  --ro-bind "$r5c/r5c-linux/runtime/opt" /opt --ro-bind "$r5c/r5c-diag/patched/ntdll.so" /opt/wine-stable/lib/wine/x86_64-unix/ntdll.so \
  --bind "$state" /state --symlink state/scratch /tmp --dir /run --bind "$home/game" /game --ro-bind "$home/tools" /tools --ro-bind "$home/dxvk-2.6.2" /dxvk --ro-bind "$r5c/r5c-multi/weston.sh" /weston.sh --ro-bind "$r5c/r5c-linux/bootstrap-check/R5C-S31-20261227.2/bootstrap/python" /python --setenv TAP "${TAP:-}" --bind "$share" /share --bind "$home/logs" /logs \
  --setenv __GL_SHADER_DISK_CACHE_SKIP_CLEANUP 1 --setenv HOME /state/home --setenv USER "$(id -un)" --setenv LANG C.UTF-8 --setenv PATH /opt/wine-stable/bin:/usr/bin:/bin \
  --setenv TMPDIR /state/scratch --setenv XDG_RUNTIME_DIR /state/xdg --setenv LD_LIBRARY_PATH /opt/compat/usr/lib/i386-linux-gnu:/opt/compat/lib/i386-linux-gnu \
  --setenv XDG_DATA_DIRS /opt/weston/usr/share:/usr/share --setenv WINEPREFIX /state/prefix --setenv WINEARCH win64 --setenv WINEDEBUG fixme-all --setenv WINEDLLOVERRIDES "winemenubuilder.exe=d;mscoree=d;mshtml=d" \
  --chdir /game -- "$@"
