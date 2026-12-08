#!/usr/bin/env bash
# Pollard rho on the ECCp-109 curve, on every NVIDIA GPU in the machine.
# Safe to Ctrl-C and re-run: progress is kept per key under runs/.
#   ./run.sh                                 solve the original Certicom ECCp-109 challenge key
#   ./run.sh <pubkey>                        solve for any public key on the ECCp-109 curve
#   ./run.sh setup                           detect GPUs, install the toolchain if needed, build, self-test
#   ./run.sh bench [seconds]                 measure speed and the expected solve time
#   ./run.sh tune                            re-measure the best --k / --bps for this machine
#   ./run.sh sign "message" [pubkey]         sign once that key is found
#   ./run.sh verify "message" R S [pubkey]   check a signature (needs only the public key)
#   ./run.sh pull "ssh -p PORT root@HOST" [pubkey]   keep fetching another machine's progress (run on
#                                            the collecting machine, in its own terminal; finds the
#                                            project at /ECCp-109, /workspace/ECCp-109 or ~/ECCp-109 there,
#                                            or set REMOTE_DIR=/path)
# <pubkey> forms:  X Y  |  X,Y  (decimal or 0x hex)  |  SEC1 hex 04XXYY / 02XX / 03XX
# Extra solver options can go in RHO_ARGS, e.g. RHO_ARGS="--gpus 0,1" ./run.sh
# Before solving, walks per thread (--k) and blocks per SM (--bps) are auto-tuned (~1 min, cached in
# .tune-cache). Skipped when RHO_ARGS sets --k/--bps/--blocks or RHO_TUNE=0; RHO_RETUNE=1 re-measures.
# Toolchain: existing nvcc > conda > python venv + pip > install Miniforge (force with RHO_TOOLCHAIN=system|conda|pip)
set -euo pipefail
cd "$(dirname "$0")"

ENV_NAME=${RHO_CONDA_ENV:-eccp109}
usage() { sed -n '2,15p' "$0"; exit 1; }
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
# Writes runs/<qx>/params.txt for the given pubkey (or the challenge key) and sets RUNDIR.
setup_key() {
  local tmp; tmp=$(mktemp)
  if [ $# -eq 0 ]; then
    python3 ecdsa.py params 44646769697405861057630861884284 522968098895785888047540374779097 > "$tmp"
  elif ! python3 ecdsa.py params "$@" > "$tmp"; then
    rm -f "$tmp"; exit 1
  fi
  local qx; qx=$(awk '$1=="qx"{print $2}' "$tmp")
  RUNDIR=runs/$qx
  mkdir -p "$RUNDIR"
  mv "$tmp" "$RUNDIR/params.txt"
  PARAMS=$RUNDIR/params.txt
  DPFILE=$RUNDIR/dps.bin
  KEYFILE=$DPFILE.key
  # progress from the earlier single-key run.sh (challenge key only)
  if [ $# -eq 0 ] && [ -f eccp109.bin ] && [ ! -f "$DPFILE" ]; then
    mv eccp109.bin "$DPFILE"
    [ -f eccp109.bin.key ] && mv eccp109.bin.key "$KEYFILE"
    [ -f eccp109.log ] && mv eccp109.log "$RUNDIR/rho.log"
    echo "Moved earlier progress into $RUNDIR"
  fi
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
  local secs=${RHO_TUNE_SECS:-6} gpus key hit
  [ "$secs" -ge 5 ] 2>/dev/null || secs=5   # the solver skips the first 2 s as warm-up
  gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)
  key="$(cut -d'|' -f2 .build-config)|$gpus|$(echo "$*" | sed -E 's/--params [^ ]+ ?//')|${RHO_ARGS:-}"   # same curve for every key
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
    echo "Ready. Start with ./run.sh or ./run.sh <pubkey>"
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
      REMOTE_DIR=$($SSH_CMD 'for d in /ECCp-109 /workspace/ECCp-109 "$HOME/ECCp-109" /root/ECCp-109 /curves /workspace/curves "$HOME/curves" /root/curves; do [ -f "$d/run.sh" ] && { echo "$d"; break; }; done' 2>/dev/null | tail -1)
      [ -n "$REMOTE_DIR" ] || die "could not find the project on the remote machine (tried /ECCp-109, /workspace/ECCp-109, ~/ECCp-109 and the old curves paths); set REMOTE_DIR=/path"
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
  *)
    setup_key "$@"
    if [ -f "$KEYFILE" ]; then
      echo "Already solved: k = $(cat "$KEYFILE")"
      exit 0
    fi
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
    ./rho --params "$PARAMS" --dpfile "$DPFILE" "${DP_ARGS[@]}" "${IMPORT_ARGS[@]}" "${TUNE_ARGS[@]}" ${RHO_ARGS:-} 2>&1 | tee -a "$RUNDIR/rho.log"
    ;;
esac
