# eng-vulkan: a spike for cards other than NVIDIA

One question: can a small Blood package open `libvulkan` through FFI, upload a quantised matrix
exactly as it sits in a GGUF file, run llama.cpp's shader for that format unmodified, and get
our CPU product back?

`eng_vulkan.mul_mat_vec_q4_k` does that for Q4_K. It loads `libvulkan.so.1` with `dlopen`,
creates an instance and a device, puts the matrix bytes and the input vector in host-visible
buffers, runs `mul_mat_vec_q4_k_f32_f32.spv` once with a workgroup per row, and copies the
result out. The test compares it with `quant.Matrix.matvec` on the same bytes.

Result: yes, on a software device. On Mesa's llvmpipe, 3 rows of 512 Q4_K values match the CPU
product within 1e-4 relative. Flipping one bit of the weights for the Vulkan side only makes the
test fail, so the comparison is real. Not yet run on a physical graphics card.

```sh
VK_DRIVER_FILES="$VULKAN_ICD_JSON" HEMO_VULKAN_TEST=1 blood test . -k eng_vulkan.
```

Set `VULKAN_ICD_JSON` to your Mesa llvmpipe JSON file. `VK_DRIVER_FILES` keeps the loader to the software driver, so no vendor driver is opened. Without
`HEMO_VULKAN_TEST=1` the device tests are skipped. The card test also needs `HEMO_GPU_TEST=1`.

The shader sources in `shaders/` are llama.cpp's, MIT licensed, unmodified; see
`shaders/README.md` and `shaders/LICENSE`. The compiled SPIR-V is checked in, so nothing needs
a shader compiler to build or test. `glslangValidator` 15.1 compiles the sources as they are.

This is a spike. It builds and tears down the whole device for each call, uses the CPU-visible
memory type for every buffer, and knows one format. Nothing depends on it.

## What a backend has to provide

Reading what the 13 packages that use `eng_gpu.Session` call, a backend is five things:

1. **Memory.** One arena per session, carved into typed regions (`alloc_f32`, `alloc_u32`,
   `alloc_bytes`), plus the model region pool with eviction. The carving and the pool are plain
   arithmetic over offsets and are already backend-neutral. Only "get me N bytes on the device"
   and "free them" touch the driver.
2. **Upload and download.** Host slice to device region and back (`upload`, `upload_bytes`,
   `download`, `download_u32`), and the fast path: pinned staging slots filled by reader threads
   and copied asynchronously.
3. **Kernels by name.** Load a module, look a kernel up by name once, keep the handle.
4. **Launch.** Run a kernel over a grid with a list of arguments, each a scalar or a region.
5. **Sync.** Wait for everything queued, and report errors from it.

## What in eng-gpu is CUDA-only today

- **The kernels.** Eleven `*_ptx.blood` files hold PTX, NVIDIA's assembly, generated from
  `.cu` sources. Nothing else can load PTX. This is the bulk of the work for any other card.
- **The argument model.** `Arg` is a positional list and `cuFuncGetParamInfo` checks each width.
  Vulkan has no positional arguments: buffers are numbered bindings in a descriptor set and
  scalars are one push-constant block. A neutral `launch` has to take "these regions, these
  scalars" and let the backend lay them out.
- **Pointers into the arena.** `DevicePtr` resolves to `base + offset`, a raw device address
  handed to kernels. Vulkan binds a buffer plus an offset and a range. The owner and epoch
  bookkeeping carries over; the "address" does not.
- **Contexts and streams.** Push and pop of the CUDA context around every call, streams for
  the staging copies, `cuStreamQuery`. Vulkan has queues, command buffers and fences. The
  staging ring's shape (pinned slots, submit, recycle when done) maps over; its calls do not.
- **Discovery and limits.** `cuDeviceGetUuid`, `cuMemGetInfo` and the adapter selection.
- **28 `cu*` entry points** in all, every one behind `priv` operations of `Driver`. That part
  is contained already.
