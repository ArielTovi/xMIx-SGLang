"""Interpretability hook kernels: the reads and writes that xMIx apps run at
hook slots inside a model's forward. Only the xMIx runtime in ``srt/xmix``
calls them."""

from sglang.kernels.registry import register_kernel
from sglang.kernels.spec import KernelBackend, KernelSpec

register_kernel(
    KernelSpec(
        op="interp.add_vector_masked",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.interp.add_vector:add_vector_masked",
    )
)
