#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"

pause_on_error() {
    if [ -t 0 ]; then
        read -n 1 -s -r -p "程序异常退出，按任意键关闭..."
        echo
    fi
}

PY=""
if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PY="$SCRIPT_DIR/.venv/bin/python"
else
    SYS_PY="$(command -v python3 || true)"
    if [ -z "$SYS_PY" ]; then
        echo "[start_pond] 错误：未找到 python3，请先安装 Python 3。" >&2
        echo "[start_pond] Error: python3 not found. Please install Python 3 first." >&2
        pause_on_error
        exit 1
    fi

    if "$SYS_PY" -c "import pygame, numpy" >/dev/null 2>&1; then
        PY="$SYS_PY"
    else
        echo "[start_pond] 正在创建 .venv 并安装依赖..."
        echo "[start_pond] Creating .venv and installing dependencies..."
        if ! "$SYS_PY" -m venv "$SCRIPT_DIR/.venv" || ! "$SCRIPT_DIR/.venv/bin/python" -m pip install -r "$SCRIPT_DIR/requirements.txt"; then
            echo "[start_pond] 错误：自动创建虚拟环境或安装依赖失败。" >&2
            echo "[start_pond] Error: Failed to create .venv or install requirements.txt." >&2
            pause_on_error
            exit 1
        fi
        PY="$SCRIPT_DIR/.venv/bin/python"
    fi
fi

echo "[start_pond] 启动 NeuroMechFly-3D-Pond (Python: $PY)"
"$PY" "$SCRIPT_DIR/main.py" "$@"
EXIT_CODE=$?

if [ "$EXIT_CODE" -ne 0 ]; then
    echo "[start_pond] 退出码 / Exit code: $EXIT_CODE" >&2
    pause_on_error
fi

exit "$EXIT_CODE"
