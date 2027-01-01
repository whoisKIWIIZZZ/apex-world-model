#!/usr/bin/env bash
# 在 Linux 侧为附加客户端链接资源目录；其余小文件由 second_client.py 复制。
# 用法：link_client.sh <R5C-S31 目录> <附加客户端目录，例如 .../r5c-clients/client-2>
set -euo pipefail
game=$(realpath "$1")
mkdir -p "$2"
for name in audio bin cfg LiveAPI maps materials media mods paks platform r2 vpk; do
    [[ -d $game/$name ]] || continue
    if [[ -e $2/$name && ! -L $2/$name ]]; then rmdir "$2/$name"; fi
    # 相对链接在沙箱内外都有效。
    ln -sfnr "$game/$name" "$2/$name"
done
