#!/usr/bin/env bash
set -euo pipefail
: "${ROOT:?}" "${CODE:?}" "${LIB_BASE:?}" "${BASE:?}"
export FAMILY=$1 PHASE=$2 PRECISION=$3 SHARD=$4 TOTAL=$5 DEVICE_ID=$6 REV=$7 NAME=$8
[[ $FAMILY =~ ^(janus|show)$ && $PHASE =~ ^(check|test)$ && $PRECISION =~ ^fp32$ && $SHARD =~ ^[0-9]+$ && $TOTAL =~ ^[1-9][0-9]*$ && $DEVICE_ID =~ ^[0-7]$ && $NAME =~ ^t871_[a-zA-Z0-9_]+$ && $REV =~ ^[a-f0-9]{40}$ ]]
cd "$CODE"
sha256sum -c scripts/t871/bridge.sha256
findmnt -rn -M /group/40275/yihangli -t fuse.ceph-fuse,fuse.ceph-fuse3 -O rw -o TARGET
test "$(realpath -m "$ROOT")" = "$ROOT"
export RUN_DIR="$ROOT/$NAME" SCRATCH="/dockerdata/$NAME"
test -d "$ROOT"; test ! -e "$RUN_DIR"; test ! -e "$SCRATCH"
umask 022
mkdir "$RUN_DIR" "$SCRATCH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$SCRATCH" TMPDIR="$SCRATCH" TORCH_HOME="$SCRATCH" TRITON_CACHE_DIR="$SCRATCH/triton" CUDA_CACHE_PATH="$SCRATCH/cuda"
export CUDA_VISIBLE_DEVICES="$DEVICE_ID" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled WANDB_DIR="$SCRATCH" MPLCONFIGDIR="$SCRATCH/mpl" HF_HUB_DISABLE_TELEMETRY=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
if [[ $FAMILY == janus ]]; then
    export MODEL_ROOT="$BASE/t710-corl" LIB_ROOT="$BASE/t710-corl/ULM-R1"
    py=/root/venvs/corl/bin/python3
    if [[ -f $BASE/native.rev ]]; then NATIVE_ID=$(cat "$BASE/native.rev"); else NATIVE_ID=$(git -C "$LIB_ROOT" rev-parse HEAD); fi
    test "$NATIVE_ID" = 0c92629f9b307a32bb286ae3562809e941d1bb0b
else
    export MODEL_ROOT="$BASE/t210-showo2" LIB_ROOT="$LIB_BASE/showo2_admission/Show-o/show-o2"
    py=/root/venvs/showo2/bin/python3
    NATIVE_ID=$(cat "$LIB_ROOT/../.git/HEAD")
    if [[ $NATIVE_ID == ref:* ]];then NATIVE_ID=$(cat "$LIB_ROOT/../.git/${NATIVE_ID#ref: }");fi
    test "$NATIVE_ID" = 45a5a2de01d1ebd10cd5864d29310a76476cdf23
fi
export NATIVE_ID HF_HOME="$MODEL_ROOT/hf_cache" PYTHONPATH="$PWD/src"
if [[ -d $BASE/libs-$FAMILY ]];then export PYTHONPATH="$PWD/src:$BASE/libs-$FAMILY"; py=$(command -v python3); fi
"$py" -B scripts/model_storage_preflight.py --path "$MODEL_ROOT" --minimum-free-bytes 2000000000 --output "$RUN_DIR/storage.json"
nvidia-smi --query-gpu=index,name,memory.used,memory.free --format=csv | tee "$RUN_DIR/devices.txt"
used=$(nvidia-smi -i "$DEVICE_ID" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$used" =~ ^[0-9]+$ ]] && (( used==0 || (used>=300 && used<=400) )) || exit 31
if (( used>0 ));then pgrep -x train2.py >/dev/null || exit 32; fi
export DATA_ROOT="$BASE/t710-corl/assets"
exec "$py" -B -u -m comppareto.functional.mechanism_probe
