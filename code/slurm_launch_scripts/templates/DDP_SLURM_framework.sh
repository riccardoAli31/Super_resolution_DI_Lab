#!/usr/bin/env bash
# DDP_SLURM_framework.sh
#
# This file is sourced by each job script that uses PyTorch's DataDistributedParallel
# after it defines 
# SCRIPT - The python script that needs to be launched
# DESTDIR - Folder for archiving this SLURM job
# and any conda/env setup.
# It handles job archiving, environment propagation, master address/port setup, and the final torchrun_jsc launch.


# ------------------- Safety checks -------------------
if [ -z "$SCRIPT" ]; then
  echo "[ERROR] SCRIPT is not defined. Please set SCRIPT before sourcing DDP_SLURM_framework.sh."
  exit 1
fi

if [ -z "$DESTDIR" ]; then
  echo "[ERROR] DESTDIR is not defined. Please set DESTDIR before sourcing DDP_SLURM_framework.sh."
  exit 1
fi


# ------------------- Archiving & Logging -------------------
mkdir -p $DESTDIR
exec >"$DESTDIR/_${SLURM_JOB_ID}_.out" 2>&1
curr_file="$(scontrol show job "$SLURM_JOB_ID" | grep '^[[:space:]]*Command=' | head -n 1 | cut -d '=' -f 2-)"
curr_dir="$(dirname "$curr_file")"

# Snapshot the job script itself
if [ -n "$SLURM_JOB_ID" ] && [ -f "$0" ]; then
  ORIG_SCRIPT="$(realpath "$0")"      # full path to the .sh
  LAUNCH_DIR="$PWD"                   # where sbatch was invoked
  DEST="_$(basename "$0")_.sh"             # name of the copy

  {
    cat "$0"
    echo "# copied-from: $ORIG_SCRIPT"
    echo "# launched-from: $LAUNCH_DIR"
    echo   
  } > "$DESTDIR/$DEST"
  

 

  for ARG in "$@"; do
    case $ARG in
      --config=*) 
        C="$(printf "%s" "${ARG#--config=}" | tr -d \'\" )"
        cp "$(realpath "$C")" "$DESTDIR/" ;;
    esac
  done
fi

# ------------------- SLURM / PyTorch setup -------------------
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"


export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
if [ "$SYSTEMNAME" = juwelsbooster ] \
       || [ "$SYSTEMNAME" = juwels ] \
       || [ "$SYSTEMNAME" = jurecadc ] \
       || [ "$SYSTEMNAME" = jusuf ]; then
    # Allow communication over InfiniBand cells on JSC machines.
    MASTER_ADDR="$MASTER_ADDR"i
fi
export MASTER_PORT=$((54000 + $RANDOM % 300))

# Prevent NCCL not figuring out how to initialize.
export NCCL_SOCKET_IFNAME=ib0
# Prevent Gloo not being able to communicate.
export GLOO_SOCKET_IFNAME=ib0

# ------------------- Launch -------------------
PYTHON=$(which python)         
SRUN="srun env -u CUDA_VISIBLE_DEVICES"

$SRUN $PYTHON -u -m torchrun_jsc \
       --nproc_per_node=gpu \
       --nnodes="$SLURM_JOB_NUM_NODES" \
       --rdzv_id="$SLURM_JOB_ID" \
       --rdzv_endpoint="$MASTER_ADDR":"$MASTER_PORT" \
       --rdzv_backend=c10d \
       "$SCRIPT" "$@"

rm -f "${SLURM_JOB_ID}.out"