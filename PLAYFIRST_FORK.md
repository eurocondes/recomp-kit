# Eurocondes PlayFirst / Apple Silicon Metal Fork

This repository (`eurocondes/recomp-kit`) is a specialized fork of [veritr1x/recomp-kit](https://github.com/veritr1x/recomp-kit) tailored for **PlayFirst (`pflib.dll`)** titles and **Apple Silicon (ARM64 + Metal)** performance, powering [eurocondes/dinerdash2-recomp](https://github.com/eurocondes/dinerdash2-recomp).

Upstream license (`LICENSE`) and notices (`NOTICE`) remain completely intact, with full credit to the original `veritr1x/recomp-kit` project.

## Enhancements Over Upstream (`veritr1x/recomp-kit@eb32cc4`)

1. **Unified-Memory Apple Silicon Metal GPU Backend (`host/gpu/metal/metal_device.mm`, `host/d3d_render.cpp`)**:
   - Uses `MTLStorageModeShared` on Apple Silicon (`device_.hasUnifiedMemory`) for non-depth 2D textures (`BGRA8`, `R8`, sprite textures), eliminating synchronous per-frame staging `MTLBuffer` allocations and blit command buffers under `RECOMP_LEGACY_WRITEBACK=1`.
   - Clears `last_committed_` after `waitUntilCompleted` to avoid redundant waits across readback/upload steps.
   - Safe GPU texture recycling via `pending_free_textures_` promoted after `wait_for_gpu()`.

2. **DirectDraw / Direct3D 8-Bit Palettized Texture Cache (`dx/ddraw.cpp`, `dx/d3d.cpp`, `host/d3d_render.cpp`, `host/texture_pixels.h`)**:
   - Separates `pixel_revision` from palette `revision` so `Surface_SetPalette` and `Palette_SetEntries` no longer invalidate pixel contents.
   - Adds a GPU decoded-variant cache (`decoded_cache_`, keyed by `(handle, pixel_revision, variant_hash)`) for 8-bit palettized sprites/customers, eliminating repeated CPU RGBA re-decoding and GPU uploads.
   - Tracks active DirectDraw surfaces with a `live_surfaces()` set and proper cleanup in `surface_destroy()`.
   - Reports `128 MB` total VRAM and dynamic free VRAM (`O(1)` via `heap_free_bytes()`) so PlayFirst texture caches do not thrash at 24 MB.

3. **`O(log F)` Guest Heap Allocator (`runtime/memory.h`, `runtime/memory.cpp`)**:
   - Adds size-indexed best-fit lookup (`g_free_by_size`) and `O(1)` `heap_free_bytes()` tracking, eliminating linear free-list scans under heavy texture/audio allocation.

4. **Dual-PE Auxiliary DLL & Win32 / DirectSound Refinements (`runtime/loader.cpp`, `runtime/kernel32.cpp`, `dx/dsound.cpp`, `host/audio/mixer.cpp`, `tools/recomp/translate.py`)**:
   - Clean IAT binding from main executable into auxiliary PlayFirst DLL (`pflib.dll`) exports.
   - `sched_checkpoint()` cooperation fix so main-thread single-instance mutex ownership does not starve secondary audio worker threads (`TSoundManager::ThreadProc`).
   - Cleaner `setjmp`/`longjmp` intrinsic emission and jump-table/config handling in `translate.py`.
