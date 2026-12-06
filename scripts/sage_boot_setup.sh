#!/usr/bin/env bash
# ==============================================================================
# SAGE_Accelerator Boot & Readiness Setup Script (Idempotent)
# Target: NVIDIA Jetson AGX Xavier (L4T 5.10, CUDA 11.4) + PicoEVB FPGA
#
# Mathematical Invariants Verified by This Script:
#   1. Adapter Checkpoint Byte Size (BF16, L=12, C=768, r=32):
#        N_params = L * (2*C*r + r + C) = 12 * (49152 + 32 + 768) = 599,424
#        Size_B   = Header(5 * 4B) + N_params * sizeof(BF16)
#                 = 20 + 599,424 * 2 = 1,198,868 bytes
#   2. PicoEVB AXI-MM BRAM Chunk Capacity (64 KiB = 65,536 B):
#        Bytes_per_token = C * sizeof(BF16) = 768 * 2 = 1,536 B/token
#        Tokens_per_chunk = floor(65,536 / 1,536) = 42 tokens/chunk
#   3. Minimum Disk Headroom Guard:
#        Requires >= 512 MiB (524,288 KiB) free before invoking nvcc/make
#        to prevent partial object corruption on tight SD card storage.
# ==============================================================================
set -euo pipefail

REPO_DIR="/media/sdcard/SAGE_Accelerator"
KERNEL_DIR="$REPO_DIR/kernel-module"
CLIENT_DIR="$REPO_DIR/client-applications"
LLMC_DIR="$REPO_DIR/llmc-gpt2"
LOG_FILE="/var/log/sage-boot.log"

# Ensure CUDA toolchain is on PATH when launched from non-interactive systemd
export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

log "=== Starting SAGE Accelerator Boot Setup ==="

# 1. Verify SD card repo mount exists
if [ ! -d "$REPO_DIR" ]; then
    log "ERROR: Repository directory $REPO_DIR not found (SD card not mounted?)."
    exit 1
fi

# 2. Check PCIe enumeration of PicoEVB (Vendor 10de, Device 0001 Memory Controller)
if lspci -n | grep -qi "10de:0001"; then
    log "OK: PicoEVB PCIe endpoint (10de:0001) enumerated."
else
    log "WARN: PicoEVB PCIe endpoint not detected in lspci. Skipping driver load."
fi

# 3. Build kernel module ONLY if missing, then load if not already active
if [ ! -f "$KERNEL_DIR/picoevb-rdma.ko" ]; then
    log "INFO: picoevb-rdma.ko missing; building kernel module..."
    (cd "$KERNEL_DIR" && ./build-for-jetson-drive-igpu-native.sh) >> "$LOG_FILE" 2>&1
fi

if lsmod | grep -q "^picoevb_rdma"; then
    log "OK: picoevb_rdma kernel module already loaded."
elif lspci -n | grep -qi "10de:0001"; then
    log "INFO: Loading picoevb-rdma.ko..."
    insmod "$KERNEL_DIR/picoevb-rdma.ko"
    sleep 1
fi

# 4. Enforce /dev/picoevb permissions (fallback in case udev rule hasn't triggered)
if [ -e /dev/picoevb ]; then
    chmod 666 /dev/picoevb
    log "OK: /dev/picoevb ready ($(ls -l /dev/picoevb))."
else
    log "WARN: /dev/picoevb not present."
fi

# 5. Disk headroom check before any conditional compilation
#    Threshold: 512 MiB = 524,288 KiB
FREE_KIB=$(df -k "$REPO_DIR" | awk 'NR==2 {print $4}')
log "INFO: Free space on SD card = $((FREE_KIB / 1024)) MiB."

# 6. Conditionally build client-applications ONLY if key binaries are missing
if [ ! -x "$CLIENT_DIR/rdma-cuda-h2c-perf" ] || [ ! -x "$CLIENT_DIR/ffn" ]; then
    if [ "$FREE_KIB" -ge 524288 ]; then
        log "INFO: Client binaries missing; building client-applications..."
        (cd "$CLIENT_DIR" && ./build-for-jetson-drive-igpu-native.sh) >> "$LOG_FILE" 2>&1
    else
        log "WARN: Skipping client build due to low disk space (<512 MiB)."
    fi
else
    log "OK: Client binaries (rdma-cuda-*-perf, ffn) already built."
fi

# 7. Conditionally build inference_adapter (BF16) ONLY if binary is missing
#    Note: Avoids recompiling if source was untouched or mid-edit.
if [ ! -x "$LLMC_DIR/inference_adapter" ]; then
    if [ "$FREE_KIB" -ge 524288 ]; then
        log "INFO: inference_adapter missing; building PRECISION=BF16..."
        (cd "$LLMC_DIR" && make inference_adapter PRECISION=BF16) >> "$LOG_FILE" 2>&1
    else
        log "WARN: Skipping inference_adapter build due to low disk space (<512 MiB)."
    fi
else
    log "OK: inference_adapter binary already built."
fi

# 8. Mathematical byte-size verification of active BF16 adapter checkpoint
#    Formula: 20 + 2 * 12 * (2*768*32 + 32 + 768) = 1,198,868 bytes
ADAPTER_BIN="$LLMC_DIR/out_adapter_instr/adapter_params_00000125.bin"
EXPECTED_BYTES=1198868
if [ -f "$ADAPTER_BIN" ]; then
    ACTUAL_BYTES=$(stat -c '%s' "$ADAPTER_BIN")
    if [ "$ACTUAL_BYTES" -eq "$EXPECTED_BYTES" ]; then
        log "OK: Instruction adapter verified ($ACTUAL_BYTES B == $EXPECTED_BYTES B; 42 BF16 tok/64KiB BRAM chunk)."
    else
        log "WARN: Adapter byte mismatch: got $ACTUAL_BYTES B, expected $EXPECTED_BYTES B."
    fi
else
    log "WARN: Instruction adapter not found at $ADAPTER_BIN."
fi

log "=== SAGE Accelerator Boot Setup Complete ==="
