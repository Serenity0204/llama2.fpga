#!/usr/bin/env bash
# Set up the host environment for building and running the Llama2 firmware.
#
#   ./setup_env.sh            create env/ (Python venv) and check the toolchain
#   ./setup_env.sh --models   also download the optional 15M/42M/110M checkpoints (~1.3 GB)
#
# Afterwards: source env/bin/activate && make -C Platform run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/env"
ASSETS="$ROOT/Platform/assets/llama2"
TOOLCHAIN_PREFIX=riscv64-unknown-elf
DEFAULT_TOOLCHAIN="$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin"
MODELS_URL=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add

ok()   { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
fail() { printf '  [fail] %s\n' "$*"; exit 1; }

download_models=0
for arg in "$@"; do
    case "$arg" in
        --models) download_models=1 ;;
        -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) fail "unknown option: $arg" ;;
    esac
done

echo "== Toolchain"
if command -v "$TOOLCHAIN_PREFIX-g++" >/dev/null; then
    ok "$("$TOOLCHAIN_PREFIX-g++" --version | head -1)"
elif [ -x "$DEFAULT_TOOLCHAIN/$TOOLCHAIN_PREFIX-g++" ]; then
    warn "found $DEFAULT_TOOLCHAIN but it is not in PATH; add to your shell rc:"
    warn "  export PATH=$DEFAULT_TOOLCHAIN:\$PATH"
else
    fail "$TOOLCHAIN_PREFIX-g++ not found; see README 'Install RISC-V toolchain'"
fi
if command -v vivado >/dev/null; then
    ok "$(vivado -version 2>/dev/null | head -1)"
else
    warn "vivado not in PATH (needed for 'make prog' and the JTAG upload in 'make run')"
fi

echo "== Python environment ($VENV)"
command -v python3 >/dev/null || fail "python3 not found"
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" || fail "python3 -m venv failed (try: sudo apt install python3-venv)"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet -r "$ROOT/requirements.txt"
ok "installed $(tr '\n' ' ' < "$ROOT/requirements.txt")"

echo "== Llama2 assets"
for file in stories260K.lmdl tok512.model tokenizer.model; do
    [ -f "$ASSETS/$file" ] && ok "$file" || fail "missing $ASSETS/$file"
done
if [ "$download_models" = 1 ]; then
    for size in 15M 42M 110M; do
        for ext in bin pt; do
            file="stories$size.$ext"
            if [ -f "$ASSETS/tinyllamas/$file" ]; then
                ok "$file (already present)"
            else
                curl -fL --retry 2 "$MODELS_URL/$file" -o "$ASSETS/tinyllamas/$file"
                ok "$file"
            fi
        done
    done
fi

echo "== Serial port"
if ls /dev/ttyUSB* >/dev/null 2>&1; then
    ok "$(ls /dev/ttyUSB* | tr '\n' ' ')"
    groups | grep -qw dialout || warn "add yourself to 'dialout' for UART access: sudo usermod -aG dialout \$USER"
else
    warn "no /dev/ttyUSB* (board not connected?)"
fi

echo
echo "Done. Next:"
echo "  source env/bin/activate"
echo "  make -C Platform sw_build   # build firmware"
echo "  make -C Platform run        # upload and open the UART terminal"
