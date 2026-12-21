# Changelog

## v1.2.6 — Cap honors double-flag growth

- **Fixes v1.2.5's budget math:** the classify kernel can set split AND dup on
  one gaussian (small scale, big on screen, before `stop-screen-size-at`),
  a net gain of 2 and 3 append slots. v1.2.5 assumed +1/candidate, so near the
  cap it could overshoot and, with a tight buffer, append out of bounds. The
  budget now mirrors the kernel's split/dup rules (scale + screen tests),
  selects the highest-error candidates whose combined gain fits, and reserves
  the slots they actually use (+6 rounding slack). Ties at the boundary
  undergrow rather than overshoot.
- The uncapped reserve grows from 3N to 4N slots (the same double-flag case;
  pre-existing since the original cap), and the Metal-side dispatch bound
  follows.


## v1.2.5 — Exact --max-splats ceiling

- **`--max-splats` is now an exact ceiling with importance-ordered growth.**
  Previously the cap was only checked before a densify pass: the pass that
  crossed it admitted all its candidates (overshoot grows with scene density).
  Now, when a pass could cross the cap, `afterTrain` raises the effective
  gradient threshold to the budget-th largest candidate score (CPU
  `nth_element` over the accumulated gradients, same formula as the classify
  kernel): the highest-error gaussians grow first, the rest wait (budgeted
  growth as in Rota Bulò et al., ECCV 2024). At/above the cap the pass still
  prunes. No kernel change; capped passes also reserve less append capacity.
- Uncapped runs and non-binding caps are unchanged by construction (the
  budget branch only runs when `2*num_active > maxSplats`).

## v1.2.4 — Morton-ordered gaussians

- **Upstream PR #8's Morton commit (77567d7):** gaussian arrays (params + Adam
  moments) are sorted by Morton code of position at each densification, so the
  per-gaussian stages read neighbouring addresses. It was left out of 1.2.2 because,
  with the 2048-per-tile cap, Morton order turned the dropped gaussians into spatial
  clusters (-0.1 to -0.2 dB, ~20% fewer gaussians). With the cap gone in 1.2.3 it is
  quality-neutral: garden `-d 4` 7K PSNR 27.29 vs 27.26 (3 runs each), same gaussian
  count; `-d 1` 24.95 vs 24.98 (2 runs, within noise). Faster on every paired run:
  ~3.5% at `-d 4` (~165k gaussians), ~6% at `-d 1` (~730k).

## v1.2.3 — No per-tile cap

- **Tiles are no longer capped at 2048 gaussians.** The scatter kernel kept the first
  2048 intersections per tile (in index order) and dropped the rest. In downscaled
  phases a few tiles cover the whole scene: garden `-d 4` lost 42–67% of all
  intersections at 81x52 px (24 tiles, up to ~16k per tile) and 13–39% at 162x105.
  Now: exact per-tile counts (`count_tile_hits`) → prefix sum → keys scattered into
  one compact array (`scatter_to_tile_keys`) → per-tile sort. Tiles up to 2048 keys
  still sort in threadgroup memory; larger tiles sort 2048-key runs, then merge run
  pairs in device memory (rank by binary search in the partner run).
- The chunked rasterizers give the last depth chunk the rest of the tile, and the chunk
  count/size follow the largest observed tile (up to 16 chunks).
- `prealloc_bins` (`num_tiles * 2048 * 8` B, ~530 MB at 4K) is gone; intersection
  storage is ~56 B per actual intersection, sized adaptively as in 1.2.2.
- Removed the per-tile overflow warning and the `syncCB()` it forced every 100 steps.
- Garden `-d 4` 7K: PSNR 27.33 vs 27.20, 25 s vs 29 s, ~165k vs ~240k gaussians
  (missing gaussians had inflated the densify gradients). `-d 1` (default schedule)
  and full-res `--num-downscales 0`: parity (24.95 vs 24.97, 25.80 vs 25.79).
- Verified: per-tile depth order and uniqueness checked on GPU output (tiles up to
  16k keys, 0 violations); capacity forced to 20k/60k stays in bounds.
- CI: garden `-n 1500 -d 4 --eval` must reach PSNR > 26 (v1.2.2: ~23.9; now ~27.7).

## v1.2.2 — Adaptive intersection buffers + upstream rasterizer work

- **Intersection buffers sized from observed totals.** `gaussian_ids` + `packed_*`
  (~40 B/slot) were always `num_tiles * MAX_TILE_ELEMS` slots. They now follow the
  total the latest finished iteration produced (last `tile_offsets` entry, read
  without a sync): kept while 33–80% full, else resized to 1.5x observed; scaled by
  the tile ratio on a resolution change. Garden full-res 7K: 3.0M slots at the end
  vs 8.9M worst case (~120 MB vs ~356 MB); the gap grows with resolution (worst case
  was ~2.6 GB at 4K). PSNR 25.77 vs 25.79 (noise).
- **`bitonic_sort_per_tile` bounds its writes by capacity.** An undersized buffer
  (e.g. one or two iterations after a jump in scene size) drops the farthest
  gaussians of the overflowing tiles instead of writing past the end; verified safe
  with capacity forced to 20k slots.
- `K_max` is pinned to the per-tile maximum (it was derived from capacity, which only
  equalled the worst case by accident; a smaller capacity would have silently cut
  chunks).
- **Upstream PR #8, rasterizer commit (1c43c5d):** threadgroup reads instead of
  `simd_broadcast` and per-subtile candidate compaction in the rasterizers. Its Morton
  reordering commit was left out: at small renders every tile hits the 2048 cap, and
  Morton order turns the dropped gaussians into spatial clusters (garden `-d 4` 7K:
  ~190k vs ~237k gaussians, -0.1 to -0.2 dB).
- Upstream PR #6 (autorelease pool) not taken: RSS is flat at fixed splat count
  (2k/10k/20k steps: 732/736/733 MB) since the v1.1.4 MTensor ownership fix.
  Upstream PR #9 (core as a Swift package) not taken: the author marks it WIP and
  non-running, and it removes the CMake build that CI and gsplata depend on.

## v1.2.1 — Merge upstream v1.1.4

Brings upstream's v1.1.4 (rayanht/msplat) into the v1.2 line: `K_max` bounded by
the per-tile cap (faster downscaled phases), `MTensor` ownership/leak fixes (lower
peak RSS), nil-buffer allocation now throws, chunk-buffer resize on resolution
change, backward-rasterizer transmittance fix at the alpha cap, corrected
`PROFILE_STAGES` timing, and the `MSPLAT_GPUTRACE*` capture tooling. Details in
the v1.1.4 entry below. The v1.2 CLI contract (progress, jsonl, signals, exit
codes, flags) is unchanged. Fork-local trims on top: the `BENCHMARK` per-tile
`[diag]` intersection printout was dropped from the train-step hot path, and
`MTensor` assignment is a single copy-and-swap operator.

- **Fixes found in review:** a GPU capture that the run outlives (Ctrl-C, short
  `-n`, `MSPLAT_GPUTRACE_ITERS=0`) is now closed after the loop; `MSPLAT_GPUTRACE`
  must end in `.gputrace` (it was `removeItemAtPath`'d unchecked, so a mistyped
  folder path was deleted); `FusedTensorCache` commits buffer-size fields only after
  every allocation succeeds, so a caught allocation failure can't leave short
  buffers that the next step writes past.
- **CI:** a garden `-n 3200 -d 4` run asserts loss stays < 0.3 across the step-3000
  resolution change. v1.2.0 fails it (loss 0.08 -> 0.62: chunk buffers were not
  resized); v1.2.1 ends at 0.06.
- Known ceiling: intersection buffers are sized `num_tiles * 2048` (~0.4 GB at
  1.3 MP, ~2.6 GB at 4K) regardless of gaussian count — see the `ponytail:` note in
  `msplat_metal.mm` for the upgrade path.

## v1.2.0 — Pipeline-friendly CLI, resource governance, docs (unreleased)

Hardens the standalone binary into a well-behaved pipeline trainer (GSplata,
OpenSplat-style harnesses) and adds the test/doc/benchmark scaffolding the project
lacked. No change to the training math — the kernels are byte-for-byte v1.1.3.

**Process contract (observable & controllable)**
- **Streaming progress** on stdout, line-buffered and **off-TTY** (so it shows when
  piped): `--progress-every N` (default 100) →
  `step=i/n splats=C loss=L ms/it=T`, with `--progress-format {plain,jsonl}` for a
  parser-stable variant. The reported loss is real (a cheap pipeline drain at each
  progress cadence; <1% overhead).
- **Final summary line**: `Done: <n> iters, <count> Gaussians, PSNR <x>, wrote <abs>`.
- **Signal handling**: `SIGINT`/`SIGTERM` finish the in-flight iteration, write
  `<output>_interrupted.ply`, and exit 130/143. `SIGSTOP`/`SIGCONT` via the OS.
- **Deterministic exit codes**: 0 ok · 3 dataset-load · 5 write · 130/143 signals.
- `--quiet` / `--verbose`.

**Resource governance (runs well on a base M4 / 16 GB)**
- **`--max-splats N`** hard cap — above the cap the densify pass prunes only
  (growth disabled by raising the effective gradient threshold), bounding peak
  unified memory with no kernel change. Validated: cap 50k converges to 46,799
  vs 100,883 uncapped (garden, `-n 2000 -d 4`).
- **`--memory-budget GB`** advisory → derives `--max-splats`.
- **Default `--bg-color` is now black** (pipeline-safe; matches viewers). The old
  magenta debug background is available via **`--debug-bg`**. *Measured: black vs
  magenta are within noise on garden 7K (24.98 vs 24.95 PSNR), so the default change
  has no meaningful quality cost.*

**UX & packaging**
- **`--preset {draft,balanced,production}`** (7000/-d2/sh2 · 30000 · 100000, with
  matching `--max-splats`); explicit flags override the preset. Grouped `--help`.
- **`man` page** `docs/msplat.1`, installed to `share/man/man1`.
- **Shell completions** (bash + zsh) in `scripts/completions/`, installed by
  `cmake --install` to `share/bash-completion/completions` and
  `share/zsh/site-functions`; complete enum values for `--preset`/`--progress-format`
  and paths for file/dir flags.

**Tests, build, docs**
- **C++ unit tests** (doctest, header-only, no GPU): progress-line format, downscale
  schedule, SH basis counts, budget heuristic, and a PLY-header round-trip that
  guards the `--resume` step-comment prefix. `ctest` target, default ON.
- Testability refactor: pure shared logic moved to `core/include/cli_support.hpp`
  and `core/include/ply_header.hpp` (single tested source for CLI + model + loaders).
- **`scripts/build.sh`** — robust Release/Debug build with a Metal-toolchain
  preflight, runs the unit tests, prints artifacts.
- **`docs/`** — user getting-started, dev building/testing + internals +
  profile-driven optimization roadmap (with cited 3DGS research), and a dated
  benchmark ledger. **`gsplata_integration.md`** documents the now-satisfied trainer
  contract.

**Fixes**
- **`--resume` lost its step**: the writer emitted `comment msplat v<step>` but the
  reader parsed a stale prefix, so resuming restarted the LR/densification schedule
  from 1. Reader and writer now share the prefix (unit-test guarded).
- Tightened the PLY magic check to require a leading `ply` token.
- **PLY loader validates the header vertex count against file size** before
  allocating, so a corrupt/truncated/hostile header is rejected with a clear error
  instead of attempting a huge allocation.

**Robustness (training stability)**
- **Coarse-render warning**: training small-image datasets at an aggressive
  `--downscale-factor` (e.g. Tanks&Temples 979px at `-d4` → 244px render) destabilizes
  the optimizer and collapses to an empty render. The CLI now warns when the render
  long-side is < 400px and suggests a smaller `-d`. (`camera_math.hpp`, unit-tested.)
- **NaN/Inf gradient guard** in the Adam updates (`adam_update_element` +
  `fused_adam_kernel`): a non-finite gradient is zeroed so it can't poison a
  parameter and propagate. Safety net (no effect on healthy scenes).
- Verified + unit-tested the COLMAP intrinsics rescale (declared SfM resolution vs
  actual downscaled images) — it was already correct.
- Extended the C++ unit suite to 11 cases (intrinsics rescale, coarse-render guard).

**Validated on Mac16,1 (MacBook Pro M4, 16 GB)** — the constrained target machine:
garden 7K (`-d 1`, default progressive schedule) trains end-to-end in **174 s at
4.86 GB resident** (black bg 24.98 / magenta 24.95 PSNR — refactor is non-regressing;
the two backgrounds are within noise). Matching the README command exactly
(`--num-downscales 0`, full-res throughout) reproduces **25.67 / 0.7835** vs the
v1.1.3 README's 25.68 / 0.783 — i.e. **no quality regression** from the v1.2 work.

## v1.1.4 — Depth-chunk bounds

- **`K_max` bounded by the per-tile cap.** The number of 512-gaussian depth chunks
  a tile is split into was derived from `capacity` (`num_points * 16`), a buffer
  size rather than an intersection count. `scatter_to_prealloc_bins` clamps every
  tile to `MAX_TILE_ELEMS`, so 4 chunks cover any tile; it was dispatching ~190.
  **garden 7K at the default 2 downscales: 44s → 36s.** Full-resolution runs never
  chunk, so `--num-downscales 0` is unchanged.
- **Chunk buffers resize on a resolution change.** `ensure_chunks` compared against
  `img_height`/`img_width`, which `ensure_forward` had already updated, so the guard
  never fired and the buffers kept the previous resolution's size. Reachable
  whenever chunking is active at more than one resolution.
- **Packed buffers sized by a provable bound.** `num_tiles * MAX_TILE_ELEMS`
  replaces `num_points * 16`, which bounded nothing — a gaussian's tile footprint
  is unclamped, so the sort could write past the end of the packed buffers.
- **`MTensor` owns its buffer.** It held a retained `id<MTLBuffer>` with no
  destructor, no copy constructor and no move constructor, so every tensor that
  went out of scope leaked and every reallocation in `ensure_forward` /
  `ensureCapacity` dropped the old buffer's only reference. `reset()`'s
  `CFRelease` also sat behind `#ifdef __OBJC__`, so the same header freed memory
  when included from a `.mm` and silently did not from a `.cpp` — `model.cpp` and
  `input_data.cpp` are `.cpp`. Adds the full set plus an `_ownsBuffer` flag, so
  the non-owning alias from `view()` stays non-owning through a copy.
  **garden 7K peak RSS: 12.9 GB → 11.0 GB.**
- **Failed allocations throw.** `newBufferWithLength` returns nil rather than
  raising; the nil reached a compute encoder and faulted the kernel on a null
  dereference, reported as GPU corruption with no trace of the allocation that
  failed.
- **Transmittance recovered for capped gaussians.** The backward rasterizers skipped
  `T *= 1/(1-alpha)` when `alpha` hit the 0.999 cap, leaving T too small for every
  nearer gaussian on that pixel. The cap now zeroes only the sigma-routed gradients
  (`v_conic`, `v_xy`, `v_opacity`), which are genuinely zero there.
- **Per-stage GPU profiling reported real times.** `PROFILE_STAGES` applied the mach
  timebase to counter timestamps that are already nanoseconds, scaling every stage
  by 41.67x.
- Metal shaders compile with `-frecord-sources -gline-tables-only`, so a `.gputrace`
  carries shader source and per-line cost in Xcode. Neither flag changes codegen.
- `msplat_begin_gpu_capture` / `msplat_end_gpu_capture` write a `.gputrace`
  document; the CLI exposes them via `MSPLAT_GPUTRACE`, `MSPLAT_GPUTRACE_STEP`
  and `MSPLAT_GPUTRACE_ITERS`. Requires `METAL_CAPTURE_ENABLED=1`.
- `BENCHMARK=1` reports per-resolution-phase timings, refine/densify share, and
  intersection counts against the per-tile cap.

## v1.1.3 — Fused kernels + pre-allocated tile bins

- **Fused SH backward into Adam optimizer** — spherical harmonics gradients are now
  computed in registers and fed directly into Adam updates, eliminating a ~600 MB/iter
  device memory round-trip (at 1.5M gaussians).
- **Fused SSIM vertical-forward + horizontal-backward** — replaces two separate passes
  with a single kernel that recomputes V-conv from the H-buffer, saving ~130 MB/iter
  of intermediate buffer traffic.
- **Pre-allocated per-tile bins** — replaces the count→prefix-sum→scatter intersection
  pipeline with direct scatter to fixed-size per-tile bins. Eliminates 3 kernel
  dispatches and 3 memory barriers per iteration. `prefix_sort_pack` stage reduced
  from 19% to 10% of GPU time.
- **14–48% faster training** across mipnerf360 scenes. Improvement scales with gaussian
  count: garden 30K (3.5M gaussians) sees the largest speedup at 48%.
- **Per-stage GPU profiling** — `PROFILE_STAGES=1` enables Metal timestamp counter
  sampling per pipeline stage. Uses separate compute encoders on the same command buffer
  with `MTLComputePassDescriptor` for zero-overhead timestamp capture.
- **GPU timing instrumentation** — `PROFILE_GPU=1` adds completion handler timing to
  command buffers, reporting per-CB GPU execution time without affecting the
  `commitAndContinue` pipeline.

## v1.1.2

- Added `py.typed` marker (PEP 561) — type checkers now discover stubs automatically
- `TrainingConfig(bg_color=...)` now raises `ValueError` on wrong-size lists instead
  of silently falling back to the default

## v1.1.1

- Fixed `new[]`/`free()` mismatch in C API pixel buffer allocation — undefined
  behavior when Swift or other C callers freed render output with `free()`.
  Allocation now uses `malloc` consistently.
- Updated type stubs (`_core.pyi`) with `camera_pose` and `render_from_pose`
  methods added in v1.1.

## v1.1 — Arbitrary viewpoint rendering

- **`renderFromPose` API** — render from any camera-to-world matrix, not just dataset cameras.
  Uses intrinsics from a reference camera. Available across all surfaces:
  - C++: `trainer.renderFromPose(camToWorld, refCameraIndex)`
  - C API: `msplat_trainer_render_pose()`
  - Python: `trainer.render_from_pose(cam_to_world, ref_cam_idx=0)`
  - Swift: `trainer.renderFromPose(camToWorld:refCameraIndex:)`
- **`renderFromPoseToBuffer`** — zero-copy variant that writes directly into a
  caller-provided RGBA uint8 buffer. Eliminates intermediate float allocation for
  real-time display loops (400 FPS at full resolution on M4 Max).
  - C++: `trainer.renderFromPoseToBuffer(camToWorld, ref, outRGBA, &w, &h)`
  - C API: `msplat_trainer_render_pose_to_buffer()`
- **`cameraPose` accessor** — retrieve camera-to-world matrices from loaded datasets.
  - C++: `dataset.cameraPose(index, outMatrix)`
  - C API: `msplat_dataset_camera_pose()`
  - Python: `dataset.camera_pose(index)` → numpy `(4, 4)` float32
  - Swift: `dataset.cameraPose(at: index)` → `[Float]`
- **Demo app** (`demo/`) — macOS SwiftUI app for screen-recording hero videos.
  Live training with progress bar, then smooth circular camera orbit with FPS counter.

## v1.0 — Public release

Stable API across Python, Swift, and C++ surfaces.

## v0.6 — Bug fixes and API improvements

- Fixed SSIM Gaussian kernel — ported formula `floor((i - windowSize) / 2.0)`
  produced pairwise-duplicated values instead of a symmetric bell curve.
  Corrected to `i - windowSize / 2` in both Metal shader and CPU eval path.
- Fixed ASCII PLY reader — x coordinate used byte offset instead of token index,
  silently reading wrong values when x isn't the first property.
- Background color now configurable across all APIs (Python, Swift, C++, CLI).
  Default magenta `[0.613, 0.010, 0.398]` documented as intentional
  (high contrast for debugging under-reconstructed regions).
  - Python: `TrainingConfig(bg_color=[r, g, b])`
  - Swift: `config.bgColor = (r, g, b)`
  - CLI: `--bg-color R G B`
- `cleanup()` now safe to call multiple times (Python guard prevents double-free
  when manual call + atexit handler both fire)
- Added type stubs (`_core.pyi`) — IDEs now have autocompletion and type checking
  for the compiled extension module
- Documented `MTensor.view()` use-after-free risk (non-owning alias)

## v0.5 — Open-source cleanup

- Removed datasets from git (1+ GB of LFS-tracked files)
  - CI/release workflows now download garden dataset from Google Storage with caching
- Code quality fixes
  - `exit(1)` on image load failure → `throw std::runtime_error` (safe for library consumers)
  - Deduplicated `getCachedMTensorImage` (3 copies) into `Camera::getGPUImage()` method
  - Removed debug `printf` on metallib load, commented-out `printf` in Metal shader
  - Deleted dead `msplat_model.hpp` alias header
  - Error messages to `stderr` instead of `stdout`
- Python API improvements
  - Removed always-zero `loss`/`psnr` fields from `TrainingStats`
  - Added docstrings to all nanobind bindings (TrainingConfig, TrainingStats, Dataset, GaussianTrainer)
  - Fixed `requires-python` from `>=3.10` to `>=3.12` (only supported versions)
  - Fixed SPDX license / classifier conflict in `pyproject.toml`
- Swift package: added render and export PLY tests (3 → 5 tests)
- Apache 2.0 license
- Full PyPI metadata (author, classifiers, keywords, URLs)

## v0.4.1

- Swift XCFramework distribution: `scripts/build-xcframework.sh` builds a self-contained XCFramework
  - `msplat_set_metallib_path()` C API for explicit Metal library path configuration
  - Swift wrapper auto-configures metallib via `Bundle.module`
  - Replaced CMsplat bridge target with `.binaryTarget` pointing at XCFramework
- GitHub Actions CI/CD
  - `ci.yml`: build + test C++ CLI, Python wheels (3.12/3.13), Swift package on every push
  - `release.yml`: GitHub Releases + PyPI publishing on tagged commits
  - Version sync check (VERSION, pyproject.toml, `__init__.py`) gates all jobs
- Fixed OpenGL Y/Z flip in COLMAP pose conversion (negate columns, not rows)
- Removed `constants.hpp` — `APP_VERSION` from CMake, `PI` → `M_PI`

## v0.4 — Drop OpenCV dependency

- Replaced OpenCV with lightweight built-in implementations
  - `Image` struct (float32 RGB) replaces `cv::Mat` throughout
  - Area-based image resize (box filter) replaces `cv::resize(INTER_AREA)`
  - Brown-Conrady undistortion with alpha=0 crop replaces `cv::undistort`
  - CoreGraphics PNG writing replaces `cv::imwrite`
  - Dropped dead Linux/OpenCV fallback code (Metal is macOS-only)
- No external dependencies beyond system frameworks (Metal, CoreGraphics, ImageIO)
- Removed `brew install opencv` requirement

## v0.3 — Checkpoint system, clean-room loaders, CLI11

- Checkpoint save/resume (`trainer.save_checkpoint()` / `trainer.load_checkpoint()`)
  - Binary `.msplat` format: gaussian params + full Adam optimizer state
  - Bound in Python, Swift, and C API
  - 2 new tests (save/load + resume round-trip)
- Rewrote all dataset loaders from scratch
  - COLMAP binary format (cameras.bin, images.bin, points3D.bin)
  - Nerfstudio transforms.json
  - Polycam (keyframes/ and cameras.json layouts)
  - Dropped OpenSfM + OpenMVG (low adoption, trivially convertible to COLMAP)
  - PLY point cloud reader + COLMAP binary point reader
  - CoreGraphics image loading on macOS
- Moved Gaussian PLY/splat I/O out of model.cpp into `loaders/save_gaussians.cpp`
- Switched CLI from cxxopts to CLI11 (validation, subcommand-ready)
- Rewrote `utils.hpp` → `random_iter.hpp` (dropped `parallel_for`)
- Made `kdtree_tensor` header-only
- Removed `tensor_math.{cpp,hpp}` (unused)
- Loader code reorganized into `core/src/loaders/` subdirectory

## v0.2 — Swift Package + general cleanup

- Swift Package with C API bridge (3 tests: config, dataset loading, 10-step training)
- C API header (`msplat_c_api.h`) for Swift interop via opaque handles
- `msplat_api.{hpp,mm}` compiled into `libmsplat_core.a` (not SPM)

## v0.1 — Initial release

Standalone 3D Gaussian Splatting engine for Apple Silicon with 44 fused Metal
compute kernels and Python bindings via nanobind.

- C++ core with Metal backend (44 fused compute kernels)
- CMake build system: `libmsplat_core.a` static library + `msplat` CLI
- Python package (`pip install msplat`) via scikit-build-core + nanobind
- Full training pipeline: `GaussianTrainer.train()` with progress callbacks
- Multi-format dataset loading: COLMAP, Nerfstudio, OpenSfM, OpenMVG
- Evaluation on held-out test views (PSNR, SSIM, L1)
- PLY and .splat export
- Rendering API: `trainer.render(cam_idx)`
- Python CLI: `msplat-train path/to/dataset -n 7000 --eval`

### Numbers

Garden (mipnerf360), 7K steps, 24 test views:
- PSNR: 25.75 dB
- SSIM: 0.786
- 1.5M gaussians
- ~3 ms/iter at 4x downscale, ~17 ms/iter full res (M4 Max)
