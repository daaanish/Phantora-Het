# Transformer Engine fused cross-entropy (vendored source)

The two source files of NVIDIA Transformer Engine's fused cross-entropy, unmodified, plus its
licence (Apache-2.0):

- `transformer_engine/pytorch/cross_entropy.py` (autograd wrapper, `parallel_cross_entropy`)
- `transformer_engine/pytorch/triton/cross_entropy.py` (Triton kernels)

Source: PyPI `transformer_engine-2.9.0-py3-none-any.whl`
(sha256 `953147ed4c490e54c9884bb0d876a1341f05c5c5b7d304bf61f4740f6faee5af`), fetched 2026-11-30.

Why vendored: ult-trainer's Qwen3.5 recipe trains with `cross_entropy_loss_fusion = True`,
`cross_entropy_fusion_impl = "te"`, and its predictor profile times that loss. The loss is pure
Python + Triton and needs none of Transformer Engine's compiled libraries. Installing the full
package would also make Megatron switch other code paths (optimizer helpers) to Transformer
Engine, which would change more than the loss. `tests/test_megatron.py --te_cross_entropy`
loads only these two files.

Not known: which Transformer Engine version ult-trainer's container (`nvcr.io/nvidia/nemo:26.02`)
ships; 2.9.0 may differ from it.
