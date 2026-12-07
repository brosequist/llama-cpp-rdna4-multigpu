# llama-cpp-rdna4-multigpu: patches on top of llama.cpp

This repository is [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) plus a small set of patches for one setup: two AMD RDNA4 cards of different sizes in one machine (RX 9070 XT, gfx1201 + RX 9060 XT, gfx1200), ROCm 10.x, `-sm layer` split over both cards.

It replaces [llama-cpp-turboquant-amd-and-multigpu-optimized](https://github.com/brosequist/llama-cpp-turboquant-amd-and-multigpu-optimized), which was based on the TurboQuant fork. That fork's mainline base was from 2026-08-06; every new model needed a hand port, and current mainline is faster on the models we run. TurboQuant KV types (turbo2-6), TQ weight quants and ConvRot types are not carried over.

The goal is to carry as few patches as possible. A patch is added only when a test on our hardware shows that mainline falls short, and it is dropped when mainline has an equivalent.

## Base

| | |
|---|---|
| Upstream | ggml-org/llama.cpp `master` |
| Current base | `aa16847d7` (2026-12-07) |
| Sync | merge `ggml-org/master` into `main` (no force-push) |

## Patches

| Commit | Change | Upstream status | Why |
|---|---|---|---|
| `250f597a8` | llama : split looped models by the layers that hold weights | [#33058](https://github.com/ggml-org/llama.cpp/pull/33058), open (tested on 2 GPUs: [comment](https://github.com/ggml-org/llama.cpp/pull/33058#issuecomment-7495791559)) | Inkling 2 (`inkling2_loop`) with `-sm layer -ts 1/1` otherwise puts its weights on one card and fails with "failed to allocate buffer for kv cache". Drop when #33058 is merged. |
| `927a479a1` | devops : ROCm 10.1 `-full` base for the ROCm image; `LLAMA_BUILD_TESTS` build arg | ours, not proposed | The default ROCm 7.2.1 image finds no GPU on ROCm 10.x hosts. ROCm 7.12+ (TheRock) dev images are tagged `-full`. Build with `--build-arg ROCM_VERSION=10.2.0 --build-arg AMDGPU_VERSION=10.2.0` for ROCm 10.2. |

## Not carried, because mainline has it

- DSpark draft with image input: the old fork skipped image rows, which broke every image request for Inkling 2 + DSpark (HTTP 500 "failed to process speculative batch"). Mainline injects image rows except pinned M-RoPE images.
- `response_format: json_object` constrains the output to a JSON object: mainline #28736.
- Most model ports from the old fork (Qwen4 `qwen4exp`, Inkling 2, DSpark, MTP fixes) came from mainline PRs and are in mainline.

## Under evaluation

Old-fork changes that are candidates only if tests show a gap on this hardware:

- Inkling 2 at 262K context with `-ub 128`: the old fork needed smaller attention-bias tables to fit two 16 GB cards.
- `qwen4exp` PLE n-gram history fixes for rejected drafts and multi-sequence ubatches.
- Mixed-arch (gfx1200 + gfx1201) fallbacks for F32 GEMM in a multi-GPU split. They may be obsolete with ROCm 10.x rocBLAS per-gfx libraries.
- RDNA4 HIP kernel tuning (MoE MMVQ, mmvf, fusions) and an MTP draft with a trimmed output head (#31037).

## Build

```sh
docker build -f .devops/rocm.Dockerfile --target server \
  --build-arg ROCM_DOCKER_ARCH='gfx1200;gfx1201' \
  --build-arg ROCM_VERSION=10.1.0 --build-arg AMDGPU_VERSION=10.1.0 .
```

## Validation

Each release is checked on both cards before use: full `test-backend-ops` on each card, `test-llama-archs` for the architectures we run, a replay of real requests against the previous build, and a smoke test of every model. Results for the current base are added here when they are done.
