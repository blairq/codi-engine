"""codi_dev — Modo development, exportador y oráculo de referencia de codi-engine."""

from .format_io import (
    BacodiFile,
    BacodiWriter,
    Dtype,
    FileHeader,
    Flags,
    HadamardCodiSection,
    TensorEntry,
    TrieSection,
    VocabSection,
)
from .hadamard import (
    DEFAULT_SIGN_SEED,
    apply_hadamard_blocks,
    apply_q_res,
    build_q_res,
    codi_kronecker_bridge,
    hadamard_20,
    hadamard_pow2,
    rotate_qwen35_model,
)
from .quant import (
    LLOYD_2B,
    LLOYD_3B,
    dequant_kv_int8_hadamard,
    gptq_quantize,
    pack_tensor,
    quant_kv_int8_hadamard,
    unpack_tensor,
)

__all__ = [
    "BacodiFile",
    "BacodiWriter",
    "DEFAULT_SIGN_SEED",
    "Dtype",
    "FileHeader",
    "Flags",
    "HadamardCodiSection",
    "LLOYD_2B",
    "LLOYD_3B",
    "TensorEntry",
    "TrieSection",
    "VocabSection",
    "apply_hadamard_blocks",
    "apply_q_res",
    "build_q_res",
    "codi_kronecker_bridge",
    "dequant_kv_int8_hadamard",
    "gptq_quantize",
    "hadamard_20",
    "hadamard_pow2",
    "pack_tensor",
    "quant_kv_int8_hadamard",
    "rotate_qwen35_model",
    "unpack_tensor",
]
