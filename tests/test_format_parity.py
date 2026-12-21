"""Test de paridad binaria C++20 (format.hpp) vs Python (format_io.py)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from codi_dev.format_io import (
    FILE_HEADER_FMT,
    HADAMARD_META_FMT,
    PAGE_ALIGN,
    TENSOR_ALIGN,
    TENSOR_ENTRY_FMT,
    TRIE_EDGE_FMT,
    TRIE_NODE_FMT,
    BacodiFile,
    BacodiWriter,
    Dtype,
    HadamardCodiSection,
    TrieSection,
    VocabSection,
)
from codi_dev.hadamard import DEFAULT_SIGN_SEED, hadamard_20, make_sign_vector, pack_sign_bitmask


def _py_struct_offsets(fmt_parts: list[tuple[str, str]]) -> dict[str, int]:
    offsets: dict[str, int] = {}
    cur = 0
    for name, f in fmt_parts:
        offsets[name] = cur
        cur += struct.calcsize("<" + f)
    return offsets


class TestFormatParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.bin_path = Path(cls._tmpdir.name) / "test_format_parity"
        cmd = [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'include'}",
            str(ROOT / "tests" / "test_format_parity.cpp"),
            "-o",
            str(cls.bin_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Compilación C++20 falló:\n{res.stderr}")
        out = subprocess.check_output([str(cls.bin_path)], text=True)
        cls.cpp_meta = json.loads(out)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_struct_sizes_match_cpp(self) -> None:
        sizes = self.cpp_meta["sizes"]
        self.assertEqual(sizes["FileHeader"], struct.calcsize(FILE_HEADER_FMT))
        self.assertEqual(sizes["TensorEntry"], struct.calcsize(TENSOR_ENTRY_FMT))
        self.assertEqual(sizes["HadamardCodiMeta"], struct.calcsize(HADAMARD_META_FMT))
        self.assertEqual(sizes["TrieNodeCSR"], struct.calcsize(TRIE_NODE_FMT))
        self.assertEqual(sizes["TrieEdgeCSR"], struct.calcsize(TRIE_EDGE_FMT))

    def test_file_header_offsets_match_cpp(self) -> None:
        py_off = _py_struct_offsets([
            ("magic", "4s"),
            ("version", "I"),
            ("flags", "I"),
            ("num_tensors", "I"),
            ("total_file_bytes", "Q"),
            ("manifest_json_off", "Q"),
            ("manifest_json_len", "Q"),
            ("tensor_dir_off", "Q"),
            ("tensor_dir_len", "Q"),
            ("hadamard_off", "Q"),
            ("hadamard_len", "Q"),
            ("vocab_off", "Q"),
            ("vocab_len", "Q"),
            ("weights_off", "Q"),
            ("weights_len", "Q"),
            ("snapshot_off", "Q"),
            ("snapshot_len", "Q"),
            ("extras_off", "Q"),
            ("extras_len", "Q"),
            ("header_and_dir_sha256", "32s"),
            ("reserved", "88s"),
        ])
        self.assertEqual(py_off, self.cpp_meta["FileHeader_offsets"])

    def test_tensor_entry_offsets_match_cpp(self) -> None:
        py_off = _py_struct_offsets([
            ("name", "64s"),
            ("data_offset", "Q"),
            ("data_bytes", "Q"),
            ("shape", "4I"),
            ("ndim", "H"),
            ("dtype", "H"),
            ("group_size", "I"),
            ("scale_tensor_idx", "Q"),
            ("xxh3_64", "Q"),
            ("reserved", "8s"),
        ])
        self.assertEqual(py_off, self.cpp_meta["TensorEntry_offsets"])

    def test_hadamard_meta_offsets_match_cpp(self) -> None:
        py_off = _py_struct_offsets([
            ("hidden_size", "I"),
            ("had_down_block", "I"),
            ("had_o_block", "I"),
            ("had_out_block", "I"),
            ("codi_k", "I"),
            ("sign_seed", "I"),
            ("rms_norm_eps", "f"),
            ("h_outer_dim", "I"),
        ])
        self.assertEqual(py_off, self.cpp_meta["HadamardCodiMeta_offsets"])

    def test_dtype_enums_match_cpp(self) -> None:
        for name, val in self.cpp_meta["dtypes"].items():
            self.assertEqual(int(Dtype[name]), val, f"Mismatch en Dtype.{name}")

    def test_write_read_bacodi_and_cpp_verify(self) -> None:
        out_file = Path(self._tmpdir.name) / "sample.bacodi"
        writer = BacodiWriter(manifest={"hidden_size": 2560, "codi_k": 4, "profile": "w4_smart_mix"})
        signs = make_sign_vector(2560, seed=DEFAULT_SIGN_SEED)
        h20 = hadamard_20().numpy().astype(np.float32)
        gamma = np.linspace(0.5, 1.5, 2560, dtype=np.float32)
        writer.set_hadamard(
            HadamardCodiSection(
                hidden_size=2560,
                had_down_block=512,
                had_o_block=256,
                had_out_block=128,
                codi_k=4,
                sign_seed=DEFAULT_SIGN_SEED,
                rms_norm_eps=1e-6,
                h_outer_dim=20,
                sign_bitmask=pack_sign_bitmask(signs),
                h_outer_matrix=h20,
                gamma_final=gamma,
            )
        )
        writer.set_vocab(
            VocabSection(
                full_vocab_size=1024,
                act_to_orig=np.array([0, 2, 5, 9], dtype=np.uint32),
                orig_to_act=np.full(1024, -1, dtype=np.int32),
            ),
            pruned=True,
        )
        writer.set_trie(TrieSection(nodes=[(0, 1, 1), (1, 0, 0)], edges=[(42, 1)]))
        payload = np.arange(128, dtype=np.float32).tobytes()
        writer.add_tensor("test.weight", payload, shape=(16, 8), dtype=Dtype.FP32)
        hdr = writer.write(out_file)

        # Validar en Python mmap + SHA-256 + XXH3-64
        with BacodiFile(out_file, verify_sha256=True) as bf:
            self.assertEqual(bf.header.total_file_bytes, hdr.total_file_bytes)
            self.assertEqual(bf.header.weights_off % PAGE_ALIGN, 0)
            e = bf.get_entry("test.weight")
            self.assertEqual(e.data_offset % TENSOR_ALIGN, 0)
            self.assertEqual(bytes(bf.get_tensor_view("test.weight")), payload)
            self.assertIsNotNone(bf.hadamard)
            assert bf.hadamard is not None
            self.assertTrue(np.allclose(bf.hadamard.h_outer_matrix, h20))
            self.assertTrue(np.allclose(bf.hadamard.gamma_final, gamma))
            self.assertIsNotNone(bf.trie)
            assert bf.trie is not None
            self.assertEqual(bf.trie.edges, [(42, 1)])

        # Validar el mismo archivo desde el binario C++20
        cpp_out = subprocess.check_output([str(self.bin_path), "--verify", str(out_file)], text=True)
        cpp_res = json.loads(cpp_out)
        self.assertTrue(cpp_res["ok"])
        self.assertEqual(cpp_res["num_tensors"], 1)
        self.assertEqual(cpp_res["total_file_bytes"], hdr.total_file_bytes)


if __name__ == "__main__":
    unittest.main()
