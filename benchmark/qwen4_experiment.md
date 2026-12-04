# Qwen4 35B-A3B on RTX PRO 4000 Blackwell SFF

This experiment runs the text model through TinyStrata's tokenizer, chat template, and engine adapter. It uses a separate CUDA engine and needs neither an API server nor a UI installation.

## Prepare the engine and pack

- Check out [Strata 781d7d5](https://github.com/Niko1221/Strata/tree/781d7d55abe30e99eb9394a8601f68536cf99f6c), initialize its submodules and apply [qwen4_lite_upstream.patch](qwen4_lite_upstream.patch) at the Strata repository root. Strata's [MIT license](../third_party/strata-inkling/LICENSE) applies to the upstream code in the patch.
- In a Visual Studio x64 developer shell with CUDA 13.2, configure and build the `strata` target. From the Strata root:

  ```powershell
  cmake -S engine -B build-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120-real -DSTRATA_BUILD_TESTS=OFF
  cmake --build build-sm120 --target strata
  ```

- Download both `UD-IQ3_XXS` shards into one directory. The [tested Unsloth revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3/UD-IQ3_XXS) has SHA-256 `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb` and `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` in shard order. The second shard stays on SSD and is read directly.
- From the TinyStrata root, use the existing tokenizer extractor, then the patched packer with NumPy installed. In these examples `$model` is shard 1, `$engram` shard 2, `$strata` the Strata checkout, and `$pack` the output directory.

  ```powershell
  python -m serve.tokenizer --gguf $model --out $pack
  python "$strata/terminal/tools/iq_pack.py" --gguf $model --out $pack --compat-bf16
  $profile = Join-Path $pack 'expert-profile-40x256.bin'
  python -c "import sys; sys.path.insert(0, sys.argv[1]); import make_profile as m; m.N_LAYER = 40; m.write_profile(sys.argv[2], [(l, e) for e in range(256) for l in range(40)], 256)" "$strata/terminal/tools" $profile
  ```

The 40-layer trunk uses its original quantized Experts and Engram bytes. The packer's `conversions.json` records the conversion of auxiliary tensors to the formats needed by the engine, including 302 rounded BF16 conversions on this model.

## Run

With TinyStrata's API Python dependencies available, run from the TinyStrata root. Use a new report directory for each run.

```powershell
python -m benchmark.qwen4_experiment --engine "$strata/build-sm120/strata.exe" --lib-dir $cudaDlls --model $model --engram $engram --pack $pack --expert-profile $profile --prompt $short --prompt $prompt4k --prompt $prompt16k --out $report
```

The experiment defaults use 32K maximum context, INT8 KV, and on-demand GPU mapping from free VRAM. Prefill uses 4,096-token chunks and temporarily borrows expert-cache space for scratch buffers, restoring the slots for decode. The tested card has 24 GB. The runner accepts `--kv-placement resident` for full allocation, `grow` for lending Expert slots to KV, and `stream` for RAM backing with 4K of GPU cache. `--no-prefill-borrow` allocates dedicated prefill buffers for the entire session. The report includes the supplied engine flags, generation finish reason, token counts and timing. This is a greedy text experiment with draft generation disabled. The in-file MTP head and image projector are outside its scope.
