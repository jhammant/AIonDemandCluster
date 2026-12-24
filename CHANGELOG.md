# Changelog

Versions follow [semantic versioning](https://semver.org/). For 0.5.0 and earlier, see the
[commit history](https://github.com/jhammant/AIonDemandCluster/commits/v0.5.0).

## 0.6.0

### Added

- `aiod spin --context auto`, now the default: for a GGUF model, aiod estimates a context
  length from the rented box's spare VRAM instead of using a fixed 32,768. It never goes
  below 8,192 or above 262,144 tokens, so on a tight box the minimum can be more than the
  estimate. vLLM models still use the model's own maximum. Pass a number to set it yourself.
  Thanks to [@nathanmarlor](https://github.com/nathanmarlor).
- `aiod spin --kv-quant q8_0` (or `q4_0`) shrinks the llama.cpp KV cache, so a longer context
  fits on the same box. GGUF models only. Thanks to
  [@nathanmarlor](https://github.com/nathanmarlor).
- The RTX PRO 6000 (96 GB) is now considered when picking a GPU, so large GGUF models no
  longer skip it for dearer machines. Thanks to
  [@nathanmarlor](https://github.com/nathanmarlor).

### Fixed

- `--kv-quant` is refused with a clear message when the model is served by vLLM. Those flags
  belong to llama.cpp and would have stopped the server from starting.
- The README now leads with the one-line install from PyPI.
