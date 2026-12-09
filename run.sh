#!/usr/bin/env bash
# Pollard rho for the ecdlp.live challenge curves (ECDLP-36 ... ECCp-131), on every NVIDIA GPU here.
# Safe to Ctrl-C and re-run: progress is kept per key under runs/.
#   ./run.sh <curve>                         solve today's target key for that curve (changes 00:00 UTC)
#   ./run.sh <curve> <pubkey>                solve for any public key on that curve
#   ./run.sh <pubkey>                        same, on ECCp-109
#   ./run.sh <curve> random                  solve a randomly chosen key (practice; the answer is checked)
#   ./run.sh <curve> next                    build and tune now, wait for 00:00 UTC, then solve the new key
#   ./run.sh <curve> next ram                same, but precompute a table in RAM while waiting (much faster solve)
#   ./run.sh <curve> next table              same, with the saved table (loaded now, and extended while waiting)
#   ./run.sh <curve> table build [N]         build or extend the saved precompute table (Ctrl-C stops; resumable)
#   ./run.sh <curve> table solve [pubkey|random]   solve a key with the saved table (default: today's key)
#   ./run.sh <curve> table info              size of the saved table and the solve it gives
#   ./run.sh <curve> table test [N]          solve N random keys in a row with the table loaded once (default 10)
#   ./run.sh <curve> table upload|download|remote   share saved tables via GitHub releases (tables.py)
#   ./run.sh -i                              interactive menu for all of the above
#   ./run.sh setup-env                       walk through the settings (handle, submit, GPUs, ...) and save .env
#   ./run.sh list                            the curves, their sizes and today's keys
#   ./run.sh setup                           detect GPUs, install the toolchain if needed, build, self-test
#   ./run.sh bench [seconds]                 measure speed and the expected solve time
#   ./run.sh tune                            re-measure the best --k / --bps for this machine
#   ./run.sh proof HANDLE [<curve>] [pubkey] the ecdlp.live submission signature, once solved
#   ./run.sh sign "message" [<curve>] [pubkey]        ECDSA-sign any message once the key is found
#   ./run.sh verify "message" R S [<curve>] [pubkey]  check such a signature (needs only the public key)
#   ./run.sh pull "ssh -p PORT root@HOST" [<curve>] [pubkey]   keep fetching another machine's progress
#                                            (run on the collecting machine, in its own terminal; finds the
#                                            project at /curves, /workspace/curves or ~/curves there,
#                                            or set REMOTE_DIR=/path)
# <curve>: ecdlp-36 ecdlp-52 ecdlp-64 ecdlp-80 ecdlp-96 eccp-109 secp112r1 curve125 eccp-131
# <pubkey> forms:  X Y  |  X,Y  (decimal or 0x hex)  |  SEC1 hex 04XXYY / 02XX / 03XX
# Extra solver options can go in RHO_ARGS, e.g. RHO_ARGS="--gpus 0,1" ./run.sh eccp-109
# RHO_HANDLE=name prints the ecdlp.live submission as soon as the key is found;
# with RHO_SUBMIT=1 as well, it is signed and posted to ecdlp.live right away.
# Before solving, walks per thread (--k) and blocks per SM (--bps) are auto-tuned (~1 min, cached in
# .tune-cache). Skipped when RHO_ARGS sets --k/--bps/--blocks or RHO_TUNE=0; RHO_RETUNE=1 re-measures.
# Table solves on ecdlp-36/52 run on the CPU, which is faster there (RHO_CPU=0 or 1 to choose).
# Saved tables live in tables/<curve>.bin (RHO_TABLES_DIR=/big/volume for another folder, RHO_TABLE=/path/file.bin for one file).
# Settings (handle, submit, GPUs, ...) can be kept in .env (copy .env-template, or: ./run.sh setup-env);
# a variable set on the command line wins over .env.
# Toolchain: existing nvcc > conda > python venv + pip > install Miniforge (force with RHO_TOOLCHAIN=system|conda|pip)
set -euo pipefail
cd "$(dirname "$0")"

# .env: KEY=value lines (optionally quoted; empty means unset); variables already set in the environment win
load_env() {
  [ -f .env ] || return 0
  local line k v
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    k=${BASH_REMATCH[2]} v=${BASH_REMATCH[3]}
    if [[ "$v" =~ ^\'(.*)\'$ ]] || [[ "$v" =~ ^\"(.*)\"$ ]]; then v=${BASH_REMATCH[1]}; fi
    [ -z "$v" ] || [ -n "${!k+x}" ] || export "$k=$v"   # empty: not set
  done < .env
}
load_env

ENV_NAME=${RHO_CONDA_ENV:-eccp109}
usage() { sed -n '2,33p' "$0"; exit 1; }
log() { echo "[setup] $*" >&2; }
die() { echo "error: $*" >&2; exit 1; }

# ---------------------------------------------------------------- GPUs and driver
detect_gpus() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found - no NVIDIA driver on this machine?"
  local list; list=$(nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader 2>/dev/null) || true
  [ -n "$list" ] || die "no NVIDIA GPUs visible"
  ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '. ' | sort -u | xargs)
  DRIVER_CUDA=$(nvidia-smi | grep -oE 'CUDA( UMD)? Version: *[0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+$' | head -1)
  [ -n "$DRIVER_CUDA" ] || die "could not read the driver's CUDA version from nvidia-smi"
  log "GPUs:"; echo "$list" | sed 's/^/[setup]   /' >&2
  log "driver supports CUDA $DRIVER_CUDA; building for sm_${ARCHS// /, sm_}"
}

# ---------------------------------------------------------------- compiler
# OK if the driver can run what it builds and it can target every GPU here.
nvcc_ok() {
  local n=$1 v codes a
  [ -x "$n" ] || return 1
  v=$("$n" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')
  [ -n "$v" ] || return 1
  if [ "${v%%.*}" -gt "${DRIVER_CUDA%%.*}" ]; then log "skipping $n: CUDA $v is newer than the driver ($DRIVER_CUDA)"; return 1; fi
  codes=$("$n" --list-gpu-code 2>/dev/null) || return 1
  for a in $ARCHS; do
    echo "$codes" | grep -qx "sm_$a" || { log "skipping $n: CUDA $v cannot build for sm_$a"; return 1; }
  done
  NVCC_VER=$v
}

# Sets CONDA if conda is installed; returns 1 otherwise.
find_conda() {
  if command -v conda >/dev/null; then CONDA=$(command -v conda); return 0; fi
  local d
  for d in "$HOME/miniforge3" "$HOME/anaconda3" "$HOME/miniconda3" /opt/conda; do
    [ -x "$d/bin/conda" ] && { CONDA=$d/bin/conda; return 0; }
  done
  return 1
}

install_miniforge() {
  log "installing Miniforge into $HOME/miniforge3"
  local url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
  local inst; inst=$(mktemp --suffix=.sh)
  if command -v curl >/dev/null; then curl -fsSL "$url" -o "$inst"; else wget -qO "$inst" "$url"; fi
  bash "$inst" -b -p "$HOME/miniforge3" >/dev/null
  rm -f "$inst"
  CONDA=$HOME/miniforge3/bin/conda
}

# conda env with a CUDA toolkit no newer than the driver, plus a matching g++ (~250 MB)
conda_toolchain() {
  local prefix; prefix="$("$CONDA" info --base)/envs/$ENV_NAME"
  local gxx="gxx_linux-64<=13"
  [ "$(printf '%s\n12.4\n' "$DRIVER_CUDA" | sort -V | head -1)" = "12.4" ] || gxx="gxx_linux-64<=12"
  local pkgs=("cuda-version<=$DRIVER_CUDA" cuda-nvcc cuda-cudart-dev cuda-cudart-static "$gxx")
  local have_cxx=0
  if ls "$prefix"/bin/*-conda-linux-gnu-g++ >/dev/null 2>&1 || command -v g++ >/dev/null; then have_cxx=1; fi
  if ! nvcc_ok "$prefix/bin/nvcc" || [ $have_cxx = 0 ]; then
    local verb=create; [ -d "$prefix" ] && verb=install
    log "conda $verb env $ENV_NAME: CUDA <= $DRIVER_CUDA + host compiler (~250 MB download)"
    "$CONDA" $verb -y -q -n "$ENV_NAME" -c conda-forge --override-channels "${pkgs[@]}" >/dev/null
  fi
  nvcc_ok "$prefix/bin/nvcc" || die "conda's nvcc cannot build for sm_$ARCHS (driver CUDA $DRIVER_CUDA too old for this GPU?)"
  NVCC=$prefix/bin/nvcc
  CCBIN=$(ls "$prefix"/bin/*-conda-linux-gnu-g++ 2>/dev/null | head -1 || true)
  CUDA_LIB=$prefix/lib
}

# Python venv + NVIDIA's pip wheels. Only CUDA 13+ wheels ship nvcc itself, and they
# need a system g++. Returns 1 (and the caller moves on) when that isn't possible.
pip_toolchain() {
  local major=${DRIVER_CUDA%%.*} venv=.venv-cuda p n
  if [ "$major" -lt 13 ]; then log "pip route skipped: nvcc wheels need a CUDA 13+ driver (have $DRIVER_CUDA)"; return 1; fi
  command -v g++ >/dev/null || { log "pip route skipped: no system g++"; return 1; }
  if [ ! -x "$venv/bin/pip" ]; then
    python3 -m venv "$venv" >&2 || { log "pip route skipped: python3 -m venv failed (install python3-venv?)"; rm -rf "$venv"; return 1; }
  fi
  local names=(nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-crt nvidia-nvvm) spec=()
  for p in "${names[@]}"; do spec+=("$p==$DRIVER_CUDA.*"); done
  log "pip installing CUDA $DRIVER_CUDA compiler wheels into $venv (~150 MB)"
  if ! "$venv/bin/pip" install -q --disable-pip-version-check "${spec[@]}" >&2; then
    spec=(); for p in "${names[@]}"; do spec+=("$p<$((major + 1))"); done
    "$venv/bin/pip" install -q --disable-pip-version-check "${spec[@]}" >&2 || { log "pip install failed"; return 1; }
  fi
  n=$(ls "$venv"/lib/python3*/site-packages/nvidia/cu"$major"/bin/nvcc 2>/dev/null | head -1)
  [ -n "$n" ] || { log "pip wheels did not provide nvcc"; return 1; }
  chmod +x "$(dirname "$n")"/* 2>/dev/null || true
  nvcc_ok "$n" || return 1
  NVCC=$n CCBIN="" CUDA_LIB=""
}

# RHO_TOOLCHAIN=auto (default) | system | conda | pip
choose_toolchain() {
  NVCC="" CCBIN="" CUDA_LIB=""
  local mode=${RHO_TOOLCHAIN:-auto} c
  # 1) an existing toolkit (e.g. RunPod's PyTorch/CUDA image), if it fits the driver and GPUs
  if [ "$mode" = auto ] || [ "$mode" = system ]; then
    for c in "${NVCC_PATH:-}" "$(command -v nvcc || true)" /usr/local/cuda/bin/nvcc; do
      [ -n "$c" ] || continue
      if nvcc_ok "$c" && command -v g++ >/dev/null; then NVCC=$c; break; fi
    done
    [ -n "$NVCC" ] || [ "$mode" = auto ] || die "no usable system nvcc"
  fi
  # 2) conda if it is installed, 3) otherwise venv + pip, 4) last resort: install Miniforge
  if [ -z "$NVCC" ]; then
    case "$mode" in
      conda) find_conda || install_miniforge; conda_toolchain ;;
      pip)   pip_toolchain || die "pip toolchain unavailable" ;;
      *)     if find_conda; then conda_toolchain
             elif ! pip_toolchain; then install_miniforge; conda_toolchain; fi ;;
    esac
  fi
  log "using nvcc $NVCC_VER at $NVCC${CCBIN:+ with $CCBIN}"
}

build() {
  detect_gpus
  local stamp; stamp="$ARCHS|$(md5sum rho.cu Makefile | md5sum | cut -c1-16)"
  if [ -x rho ] && [ -f .build-config ] && [ "$(cut -d'|' -f1,2 .build-config)" = "$stamp" ]; then
    return   # already built for these GPUs from this source
  fi
  choose_toolchain
  log "compiling..."
  make -s clean
  make -s rho NVCC="$NVCC" ARCHS="$ARCHS" CCBIN="$CCBIN" CUDA_LIB="$CUDA_LIB" >&2
  echo "$stamp|$NVCC" > .build-config
  ./rho --selftest | grep -E "^GPU|Self-test" >&2
}

# ---------------------------------------------------------------- keys
CURVE_IDS=" ecdlp-36 ecdlp-52 ecdlp-64 ecdlp-80 ecdlp-96 eccp-109 secp112r1 curve125 eccp-131 "
# setup_key [<curve>] [pubkey...]: writes runs/<qx>/params.txt (plus curve and, for a daily target,
# round) and sets RUNDIR, PARAMS, DPFILE, KEYFILE, CURVE. With no pubkey: today's target.
setup_key() {
  CURVE=eccp-109
  if [ $# -gt 0 ] && [[ "$CURVE_IDS" == *" ${1,,} "* ]]; then CURVE=${1,,}; shift; fi
  local tmp rnd="" qx; tmp=$(mktemp)
  if [ "${1:-}" = random ]; then
    python3 curves.py random "$CURVE" > "$tmp"
    echo "Random $CURVE key (practice run; the answer is checked at the end, there is no ecdlp.live round)"
  elif [ $# -eq 0 ]; then
    local today; today=$(python3 curves.py today "$CURVE") || { rm -f "$tmp"; die "could not get today's $CURVE key"; }
    rnd=${today%% *}
    python3 curves.py params "$CURVE" "${today#* }" > "$tmp"
    echo "Today's $CURVE target (drand round $rnd): ${today#* }"
  elif ! python3 curves.py params "$CURVE" "$@" > "$tmp"; then
    rm -f "$tmp"; exit 1
  fi
  qx=$(awk '$1=="qx"{print $2}' "$tmp")
  RUNDIR=runs/$qx
  mkdir -p "$RUNDIR"
  mv "$tmp" "$RUNDIR/params.txt"
  echo "$CURVE" > "$RUNDIR/curve"
  rnd=${rnd:-${KEY_ROUND:-}}
  [ -n "$rnd" ] && echo "$rnd" > "$RUNDIR/round"
  PARAMS=$RUNDIR/params.txt
  DPFILE=$RUNDIR/dps.bin
  KEYFILE=$DPFILE.key
}

# The solver for this curve's field size: rho handles p up to 110 bits.
pick_solver() {
  local pbits; pbits=$(python3 -c "import sys; print(int(open(sys.argv[1]).read().split('p ',1)[1].split()[0]).bit_length())" "$PARAMS")
  if [ "$pbits" -le 110 ]; then SOLVER=./rho
  else die "$CURVE has a $pbits-bit prime; the solver for primes over 110 bits (secp112r1, curve125, eccp-131) is not built yet"; fi
}

# ecdlp.live submission for a solved key: needs the drand round the key belongs to
proof() {
  local handle=$1 rnd
  [ -f "$KEYFILE" ] || die "no private key found yet for this public key"
  if [ -f "$RUNDIR/round" ]; then rnd=$(cat "$RUNDIR/round")
  else
    rnd=$(python3 curves.py round "$CURVE" "$(awk '$1=="qx"{x=$2} $1=="qy"{y=$2} END{print x","y}' "$PARAMS")") \
      || die "this key is not one of the last 7 days' $CURVE targets, so there is no ecdlp.live round to sign for"
    echo "$rnd" > "$RUNDIR/round"
  fi
  if [ "${RHO_SUBMIT:-0}" = 1 ]; then
    python3 curves.py submit "$CURVE" --key "$KEYFILE" --handle "$handle" --round "$rnd" | tee -a "$RUNDIR/submission.log"
  else
    python3 curves.py proof "$CURVE" --key "$KEYFILE" --handle "$handle" --round "$rnd"
  fi
}

# ./run.sh <curve> next: build and tune for the curve now (on a random key), then wait for the
# first drand round of the next UTC day and continue with its key. Sets the arguments to use.
prepare_next() {
  local c=$1 tmp line
  [ "${RHO_SUBMIT:-0}" != 0 ] && [ -z "${RHO_HANDLE:-}" ] && die "RHO_SUBMIT=1 needs RHO_HANDLE=<name>"
  tmp=$(mktemp -d)
  python3 curves.py random "$c" > "$tmp/params.txt"
  CURVE=$c PARAMS=$tmp/params.txt
  pick_solver
  build
  autotune --params "$PARAMS"   # cached per curve: the real run below reuses it
  rm -rf "$tmp"
  echo "Ready for $c. Waiting for the next 00:00 UTC key${RHO_HANDLE:+ (will $([ "${RHO_SUBMIT:-0}" = 1 ] && echo submit || echo print the proof) as $RHO_HANDLE)}..."
  line=$(python3 curves.py next "$c" ${RHO_NEXT_ROUND:+--round "$RHO_NEXT_ROUND"}) || die "could not get the new key"
  KEY_ROUND=${line%% *}
  NEXT_ARGS=("$c" "${line#* }")
  echo "$(date -u +%H:%M:%S) UTC: new $c key (round $KEY_ROUND): ${line#* }"
}

# ---------------------------------------------------------------- precompute tables
TAB_HDR=128 TAB_REC=32   # rho.cu: TabHeader, TabRec
table_file() { echo "${RHO_TABLE:-${RHO_TABLES_DIR:-tables}/$1.bin}"; }

# Table solves on small curves run on the CPU (a few fast walks beat a GPU's million slow ones):
# automatic up to 56-bit n (ecdlp-36, ecdlp-52); RHO_CPU=1 forces it, RHO_CPU=0 keeps the GPUs.
cpu_args() {
  CPU_ARGS=()
  case " ${RHO_ARGS:-} " in *" --cpu "*) return ;; esac
  local bits; bits=$(python3 -c "import curves,sys; print(curves.CURVES[sys.argv[1]]['n'].bit_length())" "$1")
  if [ "${RHO_CPU:-}" = 1 ] || { [ -z "${RHO_CPU:-}" ] && [ "$bits" -le 56 ]; }; then CPU_ARGS=(--cpu 0); fi
}

# table_cmd <curve> build [max entries] | info | solve [pubkey|random]
table_cmd() {
  local c=$1 sub=${2:-} tp; shift 2 || true
  CURVE=$c tp=$(table_file "$c")
  case "$sub" in
    build)
      local max=(); [ -n "${1:-}" ] && max=(--table-max "$1")
      mkdir -p "$(dirname "$tp")"
      local tmp; tmp=$(mktemp -d)
      python3 curves.py random "$c" > "$tmp/params.txt"   # any key: precompute does not use it
      PARAMS=$tmp/params.txt
      pick_solver; build; autotune --params "$PARAMS"
      echo "Building $tp (saved as it grows; Ctrl-C stops, run again to continue)"
      # shellcheck disable=SC2086
      "$SOLVER" --params "$PARAMS" --table "$tp" --precompute "${max[@]}" "${TUNE_ARGS[@]}" ${RHO_ARGS:-} 2>&1 | tee -a "$tp.log" || true
      rm -rf "$tmp"
      ;;
    info)
      [ -f "$tp" ] || die "no table at $tp (build one with: ./run.sh $c table build)"
      python3 - "$c" "$tp" "$(stat -c %s "$tp")" "$(od -An -t u4 -j 120 -N 4 "$tp" | tr -d ' ')" <<'PY'
import math, sys, curves
c, tp, size, dp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
n = curves.CURVES[c]["n"]
t = (size - 128) // 32
plain = math.sqrt(math.pi * n / 4)
hit = n / 2 / max(1, t * 2 ** dp)
print(f"{tp}: {t:.4g} entries, DP bits {dp}, {size / 1e9:.1f} GB")
print(f"walk to a table entry: ~2^{math.log2(hit):.1f} iterations (a solve without the table: ~2^{math.log2(plain):.1f}),")
print(f"plus every walk's run to its next DP (walks x 2^{dp}); the solver prints the total when it starts")
PY
      ;;
    solve)
      [ -f "$tp" ] || die "no table at $tp (build one with: ./run.sh $c table build)"
      setup_key "$c" "$@"
      if [ -f "$KEYFILE" ]; then echo "Already solved: k = $(cat "$KEYFILE")"; [ -n "${RHO_HANDLE:-}" ] && proof "$RHO_HANDLE"; return 0; fi
      pick_solver; build; autotune --params "$PARAMS"
      echo "Working directory for this key: $RUNDIR"
      # shellcheck disable=SC2086
      cpu_args "$c"
      "$SOLVER" --params "$PARAMS" --table "$tp" --dpfile "$DPFILE" "${CPU_ARGS[@]}" "${TUNE_ARGS[@]}" ${RHO_ARGS:-} 2>&1 | tee -a "$RUNDIR/rho.log"
      if [ -f "$KEYFILE" ] && [ -n "${RHO_HANDLE:-}" ]; then echo; proof "$RHO_HANDLE"; fi
      ;;
    test)   # [N]: N random keys one after another, the table loaded once
      [ -f "$tp" ] || die "no table at $tp (build one with: ./run.sh $c table build)"
      local n=${1:-10} tmp; tmp=$(mktemp -d)
      python3 curves.py random "$c" > "$tmp/params.txt"
      PARAMS=$tmp/params.txt
      pick_solver; build; autotune --params "$PARAMS"
      # shellcheck disable=SC2086
      cpu_args "$c"
      "$SOLVER" --params "$PARAMS" --table "$tp" --dpfile "$tmp/dps.bin" --random-keys "$n" "${CPU_ARGS[@]}" "${TUNE_ARGS[@]}" ${RHO_ARGS:-} 2>&1 \
        | grep -vE '^\[|^Hit a table|^Collision|^Replay|^$' || true
      rm -rf "$tmp"
      ;;
    upload)
      [ -f "$tp" ] || die "no table at $tp"
      if pgrep -f -- "--table $tp" > /dev/null; then die "$tp is in use by a running solver; stop it first (Ctrl-C keeps the table)"; fi
      python3 tables.py upload "$c" "$tp"
      ;;
    download)   # [tag]: default the newest upload for this curve
      mkdir -p "$(dirname "$tp")"
      python3 tables.py download "$c" "$tp" "$@"
      ;;
    remote)
      python3 tables.py list "$c"
      ;;
    *) die "use: ./run.sh $c table build [max entries] | info | solve [pubkey|random] | test [N] | upload | download [tag] | remote" ;;
  esac
}

# next_armed <curve> ram|table: start the solver now, precomputing (into RAM, or extending the saved
# table) until the 00:00 UTC key arrives; it then switches to that key in the same process, and the
# answer is signed (and posted with RHO_SUBMIT=1) the moment it is written.
next_armed() {
  local c=$1 how=$2 tp dir pid st=0 tabargs
  [ "${RHO_SUBMIT:-0}" != 0 ] && [ -z "${RHO_HANDLE:-}" ] && die "RHO_SUBMIT needs RHO_HANDLE=<name>"
  tp=$(table_file "$c")
  if [ "$how" = table ]; then
    [ -f "$tp" ] || die "no table at $tp (build one with: ./run.sh $c table build, or use: ./run.sh $c next ram)"
    tabargs=(--table "$tp")
  else tabargs=(--table-ram); fi
  dir=runs/next-$c
  rm -rf "$dir"; mkdir -p "$dir"
  python3 curves.py random "$c" > "$dir/params.txt"   # placeholder key: precompute does not use it
  CURVE=$c PARAMS=$dir/params.txt
  pick_solver; build; autotune --params "$PARAMS"
  echo "Armed for $c${RHO_HANDLE:+ (will $([ "${RHO_SUBMIT:-0}" = 1 ] && echo submit || echo print the proof) as $RHO_HANDLE)}: precomputing until the 00:00 UTC key"
  # shellcheck disable=SC2086
  local hours; hours=$(python3 -c "import time; print(round(((-time.time()) % 86400) / 3600, 2))")
  [ "$how" = ram ] && tabargs+=(--table-hours "$hours")
  cpu_args "$c"; tabargs+=("${CPU_ARGS[@]}")   # small curves: the GPUs precompute, the CPU solves
  "$SOLVER" --params "$PARAMS" "${tabargs[@]}" --precompute --wait-key "$dir/key.in" --dpfile "$dir/dps.bin" \
    "${TUNE_ARGS[@]}" ${RHO_ARGS:-} > >(tee -a "$dir/rho.log") 2>&1 &
  pid=$!
  local sub=(); [ "${RHO_SUBMIT:-0}" = 1 ] && sub=(--submit)
  [ "${RHO_SUBMIT:-0}" = verify ] && sub=(--submit --verify-post)   # rehearsal: posts to /api/verify
  python3 curves.py arm "$c" --keyfile "$dir/key.in" --answer "$dir/dps.bin.key" --pid "$pid" \
    ${RHO_HANDLE:+--handle "$RHO_HANDLE"} "${sub[@]}" ${RHO_NEXT_ROUND:+--round "$RHO_NEXT_ROUND"} 2>&1 | tee -a "$dir/submission.log" || st=$?
  kill -INT "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  if [ -f "$dir/key.in.round" ]; then   # file the result like any other key, under runs/<qx>
    local rnd key; read -r rnd key < "$dir/key.in.round"
    KEY_ROUND=$rnd setup_key "$c" "$key" > /dev/null
    [ -f "$dir/dps.bin.key" ] && cp "$dir/dps.bin.key" "$KEYFILE"
    cp "$dir/rho.log" "$RUNDIR/rho.log"; [ -f "$dir/submission.log" ] && cp "$dir/submission.log" "$RUNDIR/"
    echo "Saved under $RUNDIR"
  fi
  return "$st"
}

# ---------------------------------------------------------------- interactive menu
# setup_env: walk through the settings and save them to .env (private: in .gitignore, mode 600)
setup_env() {
  local handle=${RHO_HANDLE-} submit=${RHO_SUBMIT:-0} curve=${RHO_CURVE:-ecdlp-96} gpus="" args=${RHO_ARGS-}
  local tdir=${RHO_TABLES_DIR-} cpu=${RHO_CPU-} repo=${RHO_TABLES_REPO-} token=${GH_TOKEN-} a
  echo "Settings, saved to .env (press Enter to keep the value in [brackets])."
  while true; do
    read -r -p "  ecdlp.live handle, the name solutions are posted as (1-15 letters, digits or _; - for none) [$handle]: " a || return 1
    [ "$a" = - ] && { handle=""; break; }; [ -n "$a" ] && handle=$a
    [ -z "$handle" ] || [[ "$handle" =~ ^[A-Za-z0-9_]{1,15}$ ]] && break
    echo "  not a valid handle"
  done
  read -r -p "  submit solutions to ecdlp.live automatically? y = yes, n = only print them, v = rehearsal (checked, not recorded) [$submit]: " a || return 1
  case "$a" in y|Y|yes|1) submit=1 ;; n|N|no|0) submit=0 ;; v|V|verify) submit=verify ;; esac
  [ "$submit" != 0 ] && [ -z "$handle" ] && { echo "  submitting needs a handle: submit set to no"; submit=0; }
  read -r -p "  default curve for the menu ($(echo $CURVE_IDS)) [$curve]: " a || return 1
  if [ -n "$a" ]; then [[ "$CURVE_IDS" == *" ${a,,} "* ]] && curve=${a,,} || echo "  unknown curve, keeping $curve"; fi
  [[ "$args" =~ --gpus\ ([0-9,]+) ]] && gpus=${BASH_REMATCH[1]}
  read -r -p "  GPUs to use, e.g. 0,1 (- for all) [${gpus:-all}]: " a || return 1
  [ "$a" = - ] && a=all
  if [ -n "$a" ]; then
    args=$(echo "$args" | sed -E 's/--gpus [0-9,]+ ?//; s/ +$//')
    [ "$a" != all ] && args="--gpus $a${args:+ $args}"
  fi
  read -r -p "  other solver options (RHO_ARGS, e.g. --index-gb 200; - for none) [$args]: " a || return 1
  [ "$a" = - ] && args="" || { [ -n "$a" ] && args=$a; }
  read -r -p "  folder for saved tables (- for ./tables) [${tdir:-tables}]: " a || return 1
  [ "$a" = - ] && tdir="" || { [ -n "$a" ] && tdir=$a; }
  read -r -p "  table solves on the CPU: a = auto (ecdlp-36/52), 1 = always, 0 = never [${cpu:-a}]: " a || return 1
  case "$a" in a|A|auto) cpu="" ;; 0|1) cpu=$a ;; esac
  read -r -p "  GitHub repo for shared tables (- for the default RegulusArms/curves-tables) [${repo:-RegulusArms/curves-tables}]: " a || return 1
  [ "$a" = - ] && repo="" || { [ -n "$a" ] && repo=$a; }
  read -r -s -p "  GitHub token for table upload/download (Enter keeps the current one; - for none, then gh auth is used) [${token:+set}]: " a || return 1; echo
  [ "$a" = - ] && token="" || { [ -n "$a" ] && token=$a; }
  q() { printf "'%s'" "${1//\'/}"; }
  umask 077
  {
    echo "# curves settings, written by ./run.sh setup-env (see .env-template). Private: not in git."
    echo "RHO_HANDLE=$(q "$handle")"
    echo "RHO_SUBMIT=$(q "$submit")"
    echo "RHO_CURVE=$(q "$curve")"
    echo "RHO_ARGS=$(q "$args")"
    echo "RHO_TABLES_DIR=$(q "$tdir")"
    echo "RHO_CPU=$(q "$cpu")"
    echo "RHO_TABLES_REPO=$(q "$repo")"
    echo "GH_TOKEN=$(q "$token")"
  } > .env.tmp && mv .env.tmp .env
  chmod 600 .env
  echo "Saved to .env."
  unset RHO_HANDLE RHO_SUBMIT RHO_CURVE RHO_ARGS RHO_TABLES_DIR RHO_CPU RHO_TABLES_REPO GH_TOKEN
  load_env   # this session now uses the new settings
}

interactive() {
  if [ ! -f .env ]; then echo "No .env yet: let's set things up first."; setup_env || true; fi
  local curve=${RHO_CURVE:-ecdlp-96} handle=${RHO_HANDLE-} submit=${RHO_SUBMIT:-0} ch key tp
  trap 'echo' INT   # Ctrl-C stops the task that is running, not the menu
  run() { RHO_HANDLE=$handle RHO_SUBMIT=$submit "$0" "$@" || true; echo; read -r -p "Press Enter for the menu " _ || true; }
  ask_key() {   # sets key: today | random | a public key
    echo "  1) today's key from ecdlp.live   2) a random key (practice)   3) a public key I paste"
    read -r -p "  key> " ch || return 1
    case "$ch" in
      1) key="" ;; 2) key=random ;;
      3) read -r -p "  public key (hex 02.., 03.., 04.. or X,Y): " key || return 1; [ -n "$key" ] || return 1 ;;
      *) return 1 ;;
    esac
  }
  while true; do
    tp=$(table_file "$curve")
    echo
    echo "================ curves ================"
    echo " curve:   $curve"
    if [ -f "$tp" ]; then
      echo " table:   $tp, $(( ($(stat -c %s "$tp") - TAB_HDR) / TAB_REC )) entries"
    else echo " table:   none saved ($tp)"; fi
    echo " handle:  ${handle:-(not set: solutions are not signed)}   submit to ecdlp.live: $(case $submit in 1) echo YES ;; verify) echo "rehearsal (/api/verify)" ;; *) echo no ;; esac)"
    echo "----------------------------------------"
    echo "  1) choose the curve"
    echo "  2) solve a key now (today's, a random one, or one you paste)"
    echo "  3) midnight run: wait for 00:00 UTC, solve, sign/submit"
    echo "  4) build or extend the saved table (Ctrl-C stops; it resumes later)"
    echo "  5) solve a key with the saved table"
    echo "  6) table info"
    echo "  u) upload the saved table to GitHub   d) download a table from GitHub"
    echo "  7) set the handle and whether to submit (this session only)"
    echo "  s) settings: walk through everything and save it to .env"
    echo "  8) benchmark / re-tune this machine"
    echo "  9) list the curves and today's keys"
    echo "  q) quit"
    read -r -p "> " ch || break
    case "$ch" in
      1) echo "$CURVE_IDS" | tr ' ' '\n' | grep . | nl -w3 -s') '
         read -r -p "curve number or name> " ch || continue
         if [[ "$ch" =~ ^[0-9]+$ ]]; then ch=$(echo "$CURVE_IDS" | tr ' ' '\n' | grep . | sed -n "${ch}p"); fi
         if [[ "$CURVE_IDS" == *" ${ch,,} "* ]]; then curve=${ch,,}; else echo "unknown curve"; fi ;;
      2) ask_key || continue; if [ -n "$key" ]; then run "$curve" $key; else run "$curve"; fi ;;
      3) echo "  While it waits, the GPUs precompute a table so the solve is fast:"
         echo "  1) build a table in RAM while waiting (recommended when there is no saved table)"
         echo "  2) load the saved table and keep extending it while waiting"
         echo "  3) no table: plain solve after 00:00"
         read -r -p "  how [1]> " ch || continue
         ch=${ch:-1}
         case "$ch" in 1|2|3) ;; *) echo "  \"$ch\" is not 1, 2 or 3: back to the menu"; continue ;; esac
         if [ "$ch" = 2 ] && [ ! -f "$tp" ]; then echo "  no saved table at $tp: build one with 4, or choose 1"; continue; fi
         [ -z "$handle" ] && echo "  note: no handle set, so the solution will not be signed or submitted"
         if [ "$submit" = 1 ]; then
           read -r -p "  This posts the solution to ecdlp.live as $handle. Continue? (yes/no) " key || continue
           case "${key,,}" in y|yes) ;; *) echo "  not confirmed: back to the menu"; continue ;; esac
         fi
         echo "  Starting. Status lines appear every 5 s until 00:00 UTC; Ctrl-C cancels the run."
         case "$ch" in 1) run "$curve" next ram ;; 2) run "$curve" next table ;; 3) run "$curve" next ;; esac ;;
      4) read -r -p "  stop at how many entries (Enter: as many as fit)? " key || continue
         run "$curve" table build $key ;;
      5) echo "  1) today's key   2) a key I paste   3) many random keys in a row (the table stays loaded)"
         read -r -p "  > " ch || continue
         case "$ch" in
           1) run "$curve" table solve ;;
           2) read -r -p "  public key: " key || continue; [ -n "$key" ] && run "$curve" table solve $key ;;
           3) read -r -p "  how many keys [10]? " key || continue; run "$curve" table test "${key:-10}" ;;
         esac ;;
      6) run "$curve" table info; run "$curve" table remote ;;
      u|U) run "$curve" table upload ;;
      d|D) run "$curve" table download ;;
      7) read -r -p "  handle (1-15 letters, digits or _; empty: none) [$handle]: " key || continue
         [ -n "$key" ] && handle=$key
         read -r -p "  submit solutions to ecdlp.live automatically? (y/n) [$([ "$submit" = 1 ] && echo y || echo n)]: " key || continue
         case "$key" in y|Y|yes) submit=1 ;; n|N|no) submit=0 ;; esac
         [ "$submit" = 1 ] && [ -z "$handle" ] && { echo "  submitting needs a handle"; submit=0; } ;;
      s|S) setup_env && { curve=${RHO_CURVE:-$curve} handle=${RHO_HANDLE-} submit=${RHO_SUBMIT:-0}; } ;;
      8) echo "  1) benchmark (~15 s)   2) re-tune (~1 min)"; read -r -p "  > " ch || continue
         case "$ch" in 1) run bench ;; 2) run tune ;; esac ;;
      9) run list ;;
      q|Q|quit|exit) break ;;
    esac
  done
  trap - INT
}

command -v python3 >/dev/null || die "python3 is required"

# ---------------------------------------------------------------- auto-tuning
# Short benches of each --k (then --bps at the best K), scored by expected solve time
# including the detection delay: (expected work + walks * 2^dp) / speed.
# Arguments are passed to the benches (--params, --dp). Sets TUNE_ARGS.
TUNE_CACHE=.tune-cache
autotune() {
  TUNE_ARGS=()
  case " ${RHO_ARGS:-} " in *" --k "*|*" --bps "*|*" --blocks "*) return ;; esac
  [ "${RHO_TUNE:-1}" = 0 ] && return
  # Small curves (under ~2^44 expected work) finish before a minute of tuning would: few walks, no tuning
  if [ -n "${PARAMS:-}" ] && [ "$(awk '$1=="n"{print length($2)}' "$PARAMS")" -lt 27 ]; then TUNE_ARGS=(--k 16); return; fi
  local secs=${RHO_TUNE_SECS:-6} gpus key hit
  [ "$secs" -ge 5 ] 2>/dev/null || secs=5   # the solver skips the first 2 s as warm-up
  gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)
  # per build, GPU set, curve (the best K depends on how long the search is) and dp; any key on the curve
  key="$(cut -d'|' -f2 .build-config)|$gpus|${CURVE:-eccp-109}|$(echo "$*" | sed -E 's/--params [^ ]+ ?//')|${RHO_ARGS:-}"
  if [ -z "${RHO_RETUNE:-}" ] && [ -f "$TUNE_CACHE" ]; then
    hit=$(awk -F'\t' -v k="$key" '$1 == k { v = $2 } END { print v }' "$TUNE_CACHE")
    if [ -n "$hit" ]; then
      # shellcheck disable=SC2206
      TUNE_ARGS=($hit)
      log "tuned settings for this machine: ${TUNE_ARGS[*]} (RHO_RETUNE=1 to re-measure)"
      return
    fi
  fi
  log "auto-tuning (~$((secs + 2))s per setting, once per machine)"
  local best="" best_s="" k b line t
  try() {   # try K BPS [bench args]
    local tk=$1 tb=$2; shift 2
    # shellcheck disable=SC2086
    line=$(./rho --bench "$secs" --k "$tk" --bps "$tb" "$@" ${RHO_ARGS:-} 2>/dev/null | grep '^tune:' || true)
    if [ -z "$line" ] || echo "$line" | grep -q 'rate=0\.0*e+00'; then log "  --k $tk --bps $tb: no result, skipped"; return; fi
    t=$(echo "$line" | grep -oE 'total_s=[^ ]+' | cut -d= -f2)
    log "$(echo "$line" | awk -v t="$t" '{ for (i = 2; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
      printf "  --k %-3s --bps %s: %.3e it/s, %6.2fM walks, dp %s -> expected %.2f days", v["K"], v["bps"], v["rate"], v["walks"] / 1e6, v["dp"], t / 86400 }')"
    if [ -z "$best_s" ] || awk -v a="$t" -v b="$best_s" 'BEGIN { exit !(a < b) }'; then best="--k $tk --bps $tb"; best_s=$t; fi
  }
  local extra=("$@")
  for k in 16 24 32 48 64 128 256; do try "$k" 2 "${extra[@]}"; done
  [ -n "$best" ] || die "auto-tune: every bench failed (run ./rho --bench 10 to see why)"
  k=$(echo "$best" | awk '{print $2}')
  for b in 1 4; do try "$k" "$b" "${extra[@]}"; done
  log "best: $best (expected $(awk -v t="$best_s" 'BEGIN { printf "%.2f", t / 86400 }') days)"
  printf '%s\t%s\n' "$key" "$best" >> "$TUNE_CACHE"
  # shellcheck disable=SC2206
  TUNE_ARGS=($best)
}

HDR_SIZE=160 REC_SIZE=48   # DP file layout (rho.cu: DPHeader, FileRec)
header_dp() { od -An -t u4 -j 152 -N 4 "$1" 2>/dev/null | tr -d ' '; }

case "${1:-}" in
  -h|--help|help) usage ;;
  setup)
    build
    echo "Ready. Start with ./run.sh <curve>   (./run.sh list shows the curves)"
    ;;
  bench)
    build
    autotune
    # shellcheck disable=SC2086
    ./rho --bench "${2:-15}" "${TUNE_ARGS[@]}" ${RHO_ARGS:-} | grep -E "^GPU|DP bits|bench|expected time"
    ;;
  tune)
    build
    RHO_RETUNE=1 autotune
    ;;
  pull)
    [ $# -ge 2 ] || usage
    SSH_CMD=$2; shift 2; setup_key "$@"
    if [ -z "${REMOTE_DIR:-}" ]; then   # find the project on the other machine
      REMOTE_DIR=$($SSH_CMD 'for d in /curves /workspace/curves "$HOME/curves" /root/curves /ECCp-109 /workspace/ECCp-109 "$HOME/ECCp-109" /root/ECCp-109; do [ -f "$d/run.sh" ] && { echo "$d"; break; }; done' 2>/dev/null | tail -1)
      [ -n "$REMOTE_DIR" ] || die "could not find the project on the remote machine (tried /curves, /workspace/curves, ~/curves and the old ECCp-109 paths); set REMOTE_DIR=/path"
    fi
    remote="$REMOTE_DIR/$DPFILE"
    name=remote-$(printf '%s' "$SSH_CMD" | grep -oE '[^ @]+$' | tr -d '\n' | tr -c 'A-Za-z0-9._-' '_')
    # vast.ai-style proxies put many machines behind one host, told apart by port: name by host-port
    # (a file from before this, named by host only, keeps being used)
    port=$(printf '%s' "$SSH_CMD" | grep -oE '(^| )-p *[0-9]+' | grep -oE '[0-9]+' | head -1 || true)
    [ -n "$port" ] && [ ! -f "$RUNDIR/imports/$name.bin" ] && name=$name-$port
    dest="$RUNDIR/imports/$name.bin"
    mkdir -p "$RUNDIR/imports"
    # Continue an existing file only if it holds the same remote run (same header and first
    # record). Another pod at the same address, or a run restarted from scratch, gets a new file.
    if [ -s "$dest" ]; then
      rhead=$($SSH_CMD "head -c $((HDR_SIZE + REC_SIZE)) '$remote' 2>/dev/null | od -An -v -tx1" 2>/dev/null | tr -d ' \n') || rhead=
      if [ -z "$rhead" ]; then
        echo "warning: could not read $remote to check which local file it belongs to; continuing $dest"
      else
        match=""
        for f in "$dest" "$RUNDIR/imports/$name"-*.bin; do
          [ -s "$f" ] || continue
          lhead=$(head -c $((HDR_SIZE + REC_SIZE)) "$f" | od -An -v -tx1 | tr -d ' \n')
          # same run if the local copy is a prefix of the remote file (the remote only grows)
          if [ "${rhead#"$lhead"}" != "$rhead" ]; then match=$f; break; fi
        done
        if [ -n "$match" ]; then dest=$match
        else
          dest="$RUNDIR/imports/$name-$(date +%Y%m%d-%H%M%S).bin"
          echo "The remote run is not in any existing file for this address; pulling into $dest"
        fi
      fi
    fi
    echo "Pulling $remote via '$SSH_CMD' into $dest every ${PULL_EVERY:-30}s (Ctrl-C to stop)"
    while true; do
      have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
      # one connection: file size on the first line, then the remote key if it has been found
      info=$($SSH_CMD "stat -c %s '$remote' 2>/dev/null || echo; cat '$remote.key' 2>/dev/null; true" 2>/dev/null) || info=
      size=$(printf '%s\n' "$info" | sed -n 1p)
      rkey=$(printf '%s\n' "$info" | sed -n 2p | tr -cd '0-9')
      if [ -n "$rkey" ]; then
        printf '%s\n' "$rkey" > "$KEYFILE"
        echo "$(date +%H:%M:%S) The remote machine found the key: k = $rkey"
        echo "Saved to $KEYFILE - sign with: ./run.sh sign \"message\"${*:+ $*}"
        exit 0
      fi
      if [ -n "$size" ] && [ "$size" -ge $HDR_SIZE ] 2>/dev/null; then
        whole=$(( HDR_SIZE + (size - HDR_SIZE) / REC_SIZE * REC_SIZE ))   # never take a half-written record
        if [ "$whole" -gt "$have" ]; then
          $SSH_CMD "tail -c +$((have + 1)) '$remote' | head -c $((whole - have))" >> "$dest" \
            && echo "$(date +%H:%M:%S) $(( ($(stat -c %s "$dest") - HDR_SIZE) / REC_SIZE )) DPs from remote" \
            || echo "$(date +%H:%M:%S) transfer interrupted, will continue"
        fi
      else
        echo "$(date +%H:%M:%S) could not reach $remote yet"
      fi
      sleep "${PULL_EVERY:-30}"
    done
    ;;
  list)
    python3 curves.py list
    for c in $CURVE_IDS; do printf '%-10s today: %s\n' "$c" "$(python3 curves.py today "$c" 2>/dev/null || echo '(drand unreachable)')"; done
    ;;
  proof)
    [ $# -ge 2 ] || usage
    HANDLE=$2; shift 2; setup_key "$@"
    proof "$HANDLE"
    ;;
  sign)
    [ $# -ge 2 ] || usage
    MSG=$2; shift 2; setup_key "$@"
    [ -f "$KEYFILE" ] || { echo "No private key found yet for this public key - run ./run.sh${*:+ $*} first"; exit 1; }
    python3 ecdsa.py sign --params "$PARAMS" --key "$KEYFILE" -m "$MSG"
    ;;
  verify)
    [ $# -ge 4 ] || usage
    MSG=$2 R=$3 S=$4; shift 4; setup_key "$@"
    python3 ecdsa.py verify --params "$PARAMS" -m "$MSG" --r "$R" --s "$S"
    ;;
  -i|--interactive|menu)
    interactive
    ;;
  setup-env|settings)
    setup_env
    ;;
  *)
    if [ $# -ge 2 ] && [ "${2,,}" = table ] && [[ "$CURVE_IDS" == *" ${1,,} "* ]]; then
      table_cmd "${1,,}" "${@:3}"; exit $?
    fi
    if [ $# -ge 3 ] && [ "${2,,}" = next ] && [[ "${3,,}" =~ ^(ram|table)$ ]] && [[ "$CURVE_IDS" == *" ${1,,} "* ]]; then
      next_armed "${1,,}" "${3,,}"; exit $?
    fi
    if [ $# -ge 2 ] && [ "${2,,}" = next ] && [[ "$CURVE_IDS" == *" ${1,,} "* ]]; then
      prepare_next "${1,,}"
      set -- "${NEXT_ARGS[@]}"
    fi
    setup_key "$@"
    if [ -f "$KEYFILE" ]; then
      echo "Already solved: k = $(cat "$KEYFILE")"
      [ -n "${RHO_HANDLE:-}" ] && proof "$RHO_HANDLE"
      exit 0
    fi
    pick_solver
    build
    # progress files from older program versions can't be resumed; keep them aside
    if [ -f "$DPFILE" ] && [ "$(head -c 7 "$DPFILE")" != "ECRHO03" ]; then
      mv "$DPFILE" "$DPFILE.old-version"; echo "Set aside old-format progress file ($DPFILE.old-version)"
    fi
    # Progress pulled from other machines: import it, and use the same DP rule so
    # walks on different machines catch each other's collisions.
    # The solver watches imports/ the whole run, so a pull started later is picked up too.
    mkdir -p "$RUNDIR/imports"
    IMPORT_ARGS=(--import-dir "$RUNDIR/imports") DP_ARGS=()
    shopt -s nullglob
    imps=("$RUNDIR"/imports/*.bin)
    pulled=("$RUNDIR"/imports/remote-*.bin)
    shopt -u nullglob
    if [ ${#imps[@]} -gt 0 ]; then
      want=""
      for f in "${pulled[@]}" "${imps[@]}"; do   # other machines' dp first, then set-aside local files
        [ -z "$want" ] && [ "$(head -c 7 "$f")" = "ECRHO03" ] && want=$(header_dp "$f")
      done
      if [ -n "$want" ]; then
        have=$( [ -f "$DPFILE" ] && header_dp "$DPFILE" || true )
        if [ -n "$have" ] && [ "$have" != "$want" ]; then
          keep="$RUNDIR/imports/local-dp$have-$(date +%Y%m%d-%H%M%S).bin"
          mv "$DPFILE" "$keep"
          echo "Local progress used --dp $have, the other machine uses $want: kept it as $keep and starting fresh with --dp $want"
        fi
        DP_ARGS=(--dp "$want")
        echo "Importing ${#imps[@]} file(s) from other machines (DP bits $want)"
      fi
    fi
    echo "Working directory for this key: $RUNDIR"
    # tune with the DP rule this run will use (imports, or the file being resumed)
    if [ ${#DP_ARGS[@]} -eq 0 ] && [ -f "$DPFILE" ]; then
      have=$(header_dp "$DPFILE"); [ -n "$have" ] && [ "$have" != 0 ] && DP_ARGS=(--dp "$have")
    fi
    autotune --params "$PARAMS" "${DP_ARGS[@]}"
    # shellcheck disable=SC2086
    "$SOLVER" --params "$PARAMS" --dpfile "$DPFILE" "${DP_ARGS[@]}" "${IMPORT_ARGS[@]}" "${TUNE_ARGS[@]}" ${RHO_ARGS:-} 2>&1 | tee -a "$RUNDIR/rho.log"
    if [ -f "$KEYFILE" ] && [ -n "${RHO_HANDLE:-}" ]; then echo; proof "$RHO_HANDLE"; fi
    ;;
esac
