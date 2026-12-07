# Intel Arc SYCL & Qwen4 Branch Guide

This fork maintains Intel Arc (Battlemage / SYCL + oneAPI 2026.1) optimizations for `llama.cpp`, especially for **Qwen4-35B-A3B** MoE + **MTP (`draft-mtp`)** speculative decoding.

## Branch Overview

| Branch | Purpose | Status / Notes |
|---|---|---|
| `sycl-pr-integrated` | **Full-featured daily driver** | Combines upstream SYCL PRs (**#33697** `TOP_K_MASK`, **#33696** Qwen4 `convert_unary_nc` overflow fix, **#32961** MMQ, **#33487** FA `kv_rows`) + `bf16_batched_vec` + **PR #33903** (`MoE MMVQ ne12 <= 8`). |
| `pr/sycl-moe-mmvq-multitoken` | **Upstream PR #33903** | Enables `ne12 <= 8` in `MUL_MAT_ID` MMVQ kernels (`ggml_sycl_mul_mat_id_mmvq_eligible` + reorder/non-reorder kernels + layout guards + `test-backend-ops` edge cases). |
| `pr/sycl-bf16-batched-vec` | **Standalone PR** (previously #33904) | Adds `ggml_sycl_mul_mat_bf16_batched_vec` and bypasses oneDNN for eligible batched BF16 vector shapes. Will be reopened after PR #33903 is processed. |
| `master` | Upstream tracking | Clean base (`ggml-org/llama.cpp` `master`). |

## Build (Linux + Intel oneAPI 2026.1)

```bash
source /opt/intel/oneapi/setvars.sh
cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_ENABLE_GRAPH=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build --target llama-server test-backend-ops -j$(nproc)
```

## Run & Known Gotchas

- **oneAPI 2026.1 (`libsycl.so.9`) crash workaround**: Set `SYCL_CACHE_PERSISTENT=0` to avoid a `SIGSEGV` in `PersistentDeviceCodeCache::getItemFromDisc`.
- **Enable SYCL Graph**: Set `GGML_SYCL_ENABLE_GRAPH=1` for MTP decode replay.

```bash
SYCL_CACHE_PERSISTENT=0 GGML_SYCL_ENABLE_GRAPH=1 ./build/bin/llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.75 \
  --parallel 1 -fa on -ngl 99 -ot "per_layer_token_embd=CPU" -c 32768
```

## Verified Results (Intel Arc Pro B70 32GB, Ubuntu Linux)

- **`test-backend-ops -b SYCL0 -o MUL_MAT_ID`**: `1140 / 1140` tests passed (`Backend SYCL0: OK`)
- **`Qwen4-35B-A3B-UD-Q4_K_XL` + `draft-mtp`** (`sycl-pr-integrated`):
  - Short Decode: **79.4 tok/s** (up from 70.7 tok/s without multi-token MMVQ; 2.4x faster than Vulkan)
  - 4K Decode: **76.4 tok/s** (Prefill: **1,947.1 tok/s**)
  - Code generation: **99.4 tok/s** • 7.7K context: **88.1 tok/s**
