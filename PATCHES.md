# llama-cpp-rdna4-multigpu: patches on top of llama.cpp

This repository is [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) plus a small set of patches for one setup: two AMD RDNA4 cards of different sizes in one machine (RX 9070 XT, gfx1201 + RX 9060 XT, gfx1200), ROCm 10.x, `-sm layer` split over both cards.

It replaces [llama-cpp-turboquant-amd-and-multigpu-optimized](https://github.com/brosequist/llama-cpp-turboquant-amd-and-multigpu-optimized), which was based on the TurboQuant fork. That fork's mainline base was from 2026-08-06; every new model needed a hand port, and current mainline is faster on the models we run. TurboQuant KV types (turbo2-6), TQ weight quants and ConvRot types are not carried over.

The goal is to carry as few patches as possible. A patch is added only when a test on our hardware shows that mainline falls short, and it is dropped when mainline has an equivalent.

## Base

| | |
|---|---|
| Upstream | ggml-org/llama.cpp `master` |
| Current base | `5b90097e9` (2026-12-28) |
| Sync | merge `ggml-org/master` into `main` (no force-push) |

## Patches

| Commit | Change | Upstream status | Why |
|---|---|---|---|
| `250f597a8` | llama : split looped models by the layers that hold weights | [#33058](https://github.com/ggml-org/llama.cpp/pull/33058), open (tested on 2 GPUs: [comment](https://github.com/ggml-org/llama.cpp/pull/33058#issuecomment-7495791559)) | Inkling 2 (`inkling2_loop`) with `-sm layer -ts 1/1` otherwise puts its weights on one card and fails with "failed to allocate buffer for kv cache". Since the `5b90097e9` merge, `llama_model_n_layer_offload()` (upstream's, added for GLM-5.4 `layer_reuse`) returns our count of layers that hold weights; `6ae0f2a25` keeps `load_tensors` giving a device to every cache slot. Drop when #33058 is merged. |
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
  --build-arg ROCM_VERSION=10.2.0 --build-arg AMDGPU_VERSION=10.2.0 .
```

We run ROCm 10.2. Run the binaries on a ROCm runtime of the same version as the build.

## Validation

Each release is checked on both cards before use: full `test-backend-ops` on each card, `test-llama-archs` for the architectures we run, a replay of real requests against the previous build, and a smoke test of every model.

### `5b90097e9` + patches, 2026-12-28 (ROCm 10.2)

Same hardware. 87 upstream commits, among them GLM-5.4 text support (#35707) and the disk-backed MoE host cache (#33248). The first build of this merge failed `test-llama-archs` (`inkling2_loop`: `GGML_ASSERT(device)` in the KV cache, cache slots without a device); fixed in `6ae0f2a25`.

| Check | Result |
|---|---|
| `test-backend-ops`, each card | 25647 / 25648. The one failure is the `MUL_MAT(f16, m=16, n=2105344, k=32)` precision case described below (ERR 0.0043 > 0.0005) |
| `test-llama-archs` | passes |
| Qwen4-35B-A3B UD-IQ4_XS, 320K pool, MTP, 6 slots, replay of 51 real requests | 279 s, 0 errors (previous build, same session: 282 s) |
| Muse Glimmer 1.5 30B UD-Q4_K_XL, 786K pool | loads and answers |
| 16 models | all load and answer, images and OCR correct |

### `122db2b14` + patches, 2026-12-23 (ROCm 10.2)

Same hardware as below. Adds Muse Glimmer 1.5 support from mainline. Six parallel slots share one unified KV pool.

| Check | Result |
|---|---|
| `test-backend-ops`, each card | 25232 / 25232 |
| Qwen4-35B-A3B UD-IQ4_XS, 320K pool, MTP, replay of 51 real requests | 299 s, 0 errors |
| Qwen4, 6 parallel agents | 25 t/s each (1 agent: 61); 6 x 50K-token chats read in 140 s, 18/18 facts recalled; tool tasks 24/24 |
| Muse Glimmer 1.5 30B UD-Q4_K_XL, 786K pool | 1 agent 22 t/s, 6 agents 12 t/s each; 6 x 119K-token chats read in 1626 s, 18/18 facts recalled; tool tasks 24/24 |
| 16 models | all load and answer, images and OCR correct |

Tested but not carried (open upstream): [#35400](https://github.com/ggml-org/llama.cpp/pull/35400) + [#35190](https://github.com/ggml-org/llama.cpp/pull/35190).
Muse Glimmer read the 6 x 119K chats in 891 s instead of 1626 s, but wrote slower in them (4.6 vs 6.5 t/s each, one run). Qwen4 with six agents: about +6% total throughput.

### `aa16847d7` + patches, 2026-12-07 (ROCm 10.1 and 10.2)

Hardware: RX 9070 XT (gfx1201, 16 GB) + RX 9060 XT (gfx1200, 16 GB), `-sm layer`. Compared with the old TurboQuant-based build on the same day.

| Check | Result |
|---|---|
| `test-backend-ops`, each card | 23040 / 23041 on both ROCm versions. The one failure is `MUL_MAT(type_a=f16, type_b=f32, m=16, n=2105344, k=32)`, ERR 0.0043 > 0.0005 (extreme shape, not used by our models) |
| `test-llama-archs` | `qwen4exp` 4/4, `inkling2_loop` 3/3, `inkling2` 3/3 |
| Qwen4-35B-A3B UD-IQ4_XS, `-ts 1/1`, MTP, replay of 51 real requests | 283 s on ROCm 10.2, 285 s on 10.1 (old build: 331 s); reasoning and tool checks unchanged |
| Qwen4 decode with MTP (code / prose / long prompt) | 83 / 72 / 70 t/s on 10.2, 80 / 69 / 65 on 10.1 (old build: 75 / 63 / 60) |
| Qwen4 `llama-bench` pp2048 / tg128 | 2754 / 45.3 on 10.2, 2845 / 45.8 on 10.1 (old build: 2784 / 45.1) |
| Inkling 2 Mini UD-Q4_K_XL, 262K context, `-ub 128`, DSpark draft (n=3) | code / prose / explanation 60.0 / 39.0 / 46.3 t/s (old build: 47.0 / 31.1 / 37.6); image input works with the draft; 160K-token prompt answered correctly at 312 t/s prefill; VRAM peak 13.8 / 15.1 GB |
| 16 other models (Gemma 3/4, Mistral 24B, Cohere North MoE on both cards, Qwen 3.8 27B with MTP on both cards, five vision models, two CPU models) | all load and answer, images and OCR correct. Ex-TurboQuant models run with a `q8_0` KV cache and in some cases a shorter context |

Notes: a build for ROCm 10.2 does not run on a ROCm 10.1 runtime ("invalid device"); the HIP runtime and rocBLAS come from the container image, so build and runtime versions must match. Mixed gfx1200 + gfx1201 splits work without the old fork's GEMM fallbacks on both ROCm versions.
