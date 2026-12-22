#!/usr/bin/env python3
"""Unit & integration tests for Hugging Face Hub distribution (`codi_runtime.hub`),
`codi_train.py` (`manifest`, `publish-hf`, `toolpack`), and `codi_server` Hub endpoints.

100% CPU / mock (zero GPU usage, zero external network calls, 100% domain-agnostic).
Emits linear @@TP progress compatible with `testspane-run`.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from codi_dev.format_io import BacodiWriter, Dtype, Flags, HadamardCodiSection, VocabSection
from codi_runtime import CodiRuntime, ContinuousBatchScheduler, PrometheusMetrics
from codi_runtime.hub import (
    MANIFEST_FILENAME,
    MANIFEST_FORMAT,
    CodiHubClient,
    build_codi_manifest,
    build_hf_model_card,
    check_manifest_compatibility,
)
from tools.train.toolpack_io import (
    LoraTargetId,
    RouterMode,
    ToolpackWriter,
    compute_base_fingerprint,
    write_codirouter,
)

CLI = ROOT / "tools" / "train" / "codi_train.py"


def tp(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


# ---------------------------------------------------------------------------
# Synthetic binary artifact builders (CPU-only, ~100 KB each)
# ---------------------------------------------------------------------------


def _make_synthetic_bacodi(
    path: Path,
    *,
    profile: str = "w4_lm8_g32",
    hidden_size: int = 160,
    intermediate_size: int = 64,
    num_layers: int = 4,
    codi_k: int = 4,
    sign_seed: int = 20260924,
    active_vocab: int = 1024,
) -> Path:
    rng = np.random.default_rng(42)
    manifest = {
        "architecture": "qwen3_5_hybrid",
        "profile": profile,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_layers": num_layers,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"][:num_layers],
        "codi_k": codi_k,
        "active_vocab_size": active_vocab,
    }
    writer = BacodiWriter(
        manifest=manifest,
        flags=int(Flags.HADAMARD_ROTATED | Flags.HAS_CODI_BRIDGE | Flags.PRUNED_LM_HEAD),
    )
    mask_len = (hidden_size + 7) // 8
    writer.set_hadamard(
        HadamardCodiSection(
            hidden_size=hidden_size,
            had_down_block=32,
            had_o_block=16,
            had_out_block=8,
            codi_k=codi_k,
            sign_seed=sign_seed,
            rms_norm_eps=1e-6,
            h_outer_dim=0,
            sign_bitmask=bytes([0xAA] * mask_len),
            h_outer_matrix=np.empty((0, 0), dtype=np.float32),
            gamma_final=np.ones(hidden_size, dtype=np.float32),
        )
    )
    a2o = np.arange(active_vocab, dtype="<u4")
    o2a = np.arange(active_vocab, dtype="<i4")
    writer.set_vocab(VocabSection(full_vocab_size=active_vocab, act_to_orig=a2o, orig_to_act=o2a))
    writer.add_tensor(
        "dummy.weight",
        rng.standard_normal((16, 16)).astype(np.float16).tobytes(),
        dtype=Dtype.FP16,
        shape=(16, 16),
    )
    writer.write(path)
    return path


def _make_synthetic_toolpack(
    path: Path,
    *,
    branch_name: str,
    base_fp: bytes,
    tools: list[str],
    parent_branch: str = "",
    profile: str = "toolpack_rich",
    hidden_size: int = 160,
    intermediate_size: int = 64,
    num_layers: int = 4,
    rank: int = 8,
    sign_seed: int = 20260924,
    seed: int = 1,
) -> Path:
    rng = np.random.default_rng(seed)
    proto = rng.standard_normal(hidden_size).astype(np.float32)
    proto /= np.linalg.norm(proto) + 1e-8
    a_fp16 = rng.standard_normal((rank, hidden_size)).astype(np.float16)
    b_fp16 = rng.standard_normal((intermediate_size, rank)).astype(np.float16)

    writer = ToolpackWriter(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=num_layers,
        lora_alpha=float(rank),
        hadamard_rotated=True,
        sign_seed=sign_seed,
        had_down_block=32,
        had_o_block=16,
        had_out_block=8,
        base_fingerprint_sha256=base_fp,
        metadata={
            "format": "codi_toolpack_v1",
            "branch_name": branch_name,
            "parent_branch": parent_branch,
            "profile": profile,
            "lora_r": rank,
            "tools": list(tools),
        },
    )
    writer.set_router(
        branch_name=branch_name,
        prototype=proto,
        parent_branch=parent_branch,
        router_mode=int(RouterMode.COSINE_PROTOTYPE),
    )
    writer.add_lora_pair(2, LoraTargetId.MLP_GATE, a_fp16, b_fp16)
    writer.set_trie(
        {
            "format": "codi_tool_trie_v1",
            "branch_name": branch_name,
            "tools": [{"name": t, "parameters": ["value"]} for t in tools],
        }
    )
    writer.write(path)
    return path


def _make_synthetic_router(
    path: Path,
    *,
    classes: list[str],
    parent_branch: str = "",
    hidden_size: int = 160,
    mlp_hidden: int = 32,
    sign_seed: int = 20260924,
    seed: int = 10,
) -> Path:
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((mlp_hidden, hidden_size)).astype(np.float32) * 0.05
    b1 = np.zeros(mlp_hidden, dtype=np.float32)
    w2 = rng.standard_normal((len(classes), mlp_hidden)).astype(np.float32) * 0.05
    b2 = np.zeros(len(classes), dtype=np.float32)
    return write_codirouter(
        path,
        classes=classes,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        parent_branch=parent_branch,
        rotate_hadamard=False,
        sign_seed=sign_seed,
    )


# ---------------------------------------------------------------------------
# Phase 1: Compile & domain-agnosticism
# ---------------------------------------------------------------------------


def step_py_compile() -> None:
    tp('fase=py_compile tope=20 detalle="Compiling hub.py, codi_train.py, server.py and checking domain-agnosticism"')
    files = [
        ROOT / "python" / "codi_runtime" / "hub.py",
        ROOT / "python" / "codi_runtime" / "__init__.py",
        ROOT / "tools" / "train" / "codi_train.py",
        ROOT / "examples" / "codi_server" / "server.py",
        Path(__file__).resolve(),
    ]
    total = len(files) + 1
    for idx, f in enumerate(files, start=1):
        py_compile.compile(str(f), doraise=True)
        tp(f'hecho={idx} total={total} unidad=archivos detalle="{f.name}"')

    # Domain-agnosticism check on newly created/modified core modules
    forbidden = ("broadcast-appliance", "BA_PERFIL", "vivo6", "huella.json")
    for f in (
        ROOT / "python" / "codi_runtime" / "hub.py",
        ROOT / "tools" / "train" / "codi_train.py",
        ROOT / "examples" / "codi_server" / "server.py",
    ):
        low = f.read_text(encoding="utf-8").lower()
        for bad in forbidden:
            assert bad.lower() not in low, f"Forbidden domain string {bad!r} found in {f}"

    tp(f'hecho={total} total={total} unidad=archivos detalle="Domain-agnosticism verified"')
    tp('resultado="ok py_compile"')


# ---------------------------------------------------------------------------
# Phase 2: Manifest creation, incremental merge, Model Card, compatibility
# ---------------------------------------------------------------------------


def step_manifest_and_compat() -> None:
    tp('fase=manifest_compat tope=40 detalle="Testing manifest build, incremental merge, Model Card & compatibility"')
    total_checks = 6

    with tempfile.TemporaryDirectory(prefix="codi_hub_test_") as tmp:
        repo_dir = Path(tmp) / "repo"
        base_dir = repo_dir / "base"
        tp_dir = repo_dir / "toolpacks"
        rt_dir = repo_dir / "routers"
        base_dir.mkdir(parents=True)
        tp_dir.mkdir(parents=True)
        rt_dir.mkdir(parents=True)

        # Build v1.0.0 artifacts
        bacodi_w4 = _make_synthetic_bacodi(base_dir / "base-w4_lm8_g32.bacodi", profile="w4_lm8_g32")
        bacodi_e8 = _make_synthetic_bacodi(base_dir / "base-e8_mlp_w3_gdn.bacodi", profile="e8_mlp_w3_gdn")
        base_fp = compute_base_fingerprint(bacodi_w4)
        base_fp_hex = base_fp.hex()

        _make_synthetic_toolpack(
            tp_dir / "audio.toolpack",
            branch_name="audio",
            base_fp=base_fp,
            tools=["set_volume", "mute_channel"],
            seed=101,
        )
        _make_synthetic_toolpack(
            tp_dir / "calendar.toolpack",
            branch_name="calendar",
            base_fp=base_fp,
            tools=["create_event"],
            seed=102,
        )
        _make_synthetic_router(
            rt_dir / "root.codirouter",
            classes=["prose", "audio", "calendar"],
            parent_branch="",
            seed=201,
        )

        # Check 1: Initial v1.0.0 manifest
        m1 = build_codi_manifest(
            base_bacodi=[bacodi_w4, bacodi_e8],
            toolpacks_dir=tp_dir,
            routers_dir=rt_dir,
            release_version="v1.0.0",
            revision="v1.0.0",
            base_model="Qwen/Qwen3.5-4B",
            language="en",
            notes="Initial release",
            repo_root=repo_dir,
        )
        assert m1["format"] == MANIFEST_FORMAT
        ec = m1["engine_compat"]
        assert ec["bacodi_version"] == 1
        assert ec["toolpack_version"] == 1
        assert ec["router_version"] == 1
        assert ec["arch"] == "qwen3_5_hybrid"
        assert ec["hidden_size"] == 160
        assert ec["num_layers"] == 4
        assert ec["is_rotated"] is True
        assert ec["sign_seed"] == 20260924
        assert ec["base_fingerprint_sha256"] == base_fp_hex
        assert set(m1["base"].keys()) == {"w4_lm8_g32", "e8_mlp_w3_gdn"}
        assert m1["base"]["w4_lm8_g32"]["filename"] == "base/base-w4_lm8_g32.bacodi"
        assert m1["base"]["w4_lm8_g32"]["codi_k"] == 4
        assert m1["base"]["w4_lm8_g32"]["active_vocab_size"] == 1024
        assert m1["toolpacks"]["audio"]["latest"] == "v1"
        assert m1["toolpacks"]["audio"]["versions"]["v1"]["profile"] == "toolpack_rich"
        assert m1["toolpacks"]["audio"]["versions"]["v1"]["lora_r"] == 8
        assert m1["toolpacks"]["audio"]["versions"]["v1"]["tools"] == ["set_volume", "mute_channel"]
        assert m1["toolpacks"]["calendar"]["latest"] == "v1"
        assert m1["routers"]["root"]["latest"] == "v1"
        assert m1["routers"]["root"]["versions"]["v1"]["classes"] == ["prose", "audio", "calendar"]
        assert m1["releases"]["v1.0.0"]["toolpacks"] == {"audio": "v1", "calendar": "v1"}
        assert m1["releases"]["v1.0.0"]["routers"] == {"root": "v1"}
        assert m1["releases"]["latest"] == m1["releases"]["v1.0.0"]
        tp(f'hecho=1 total={total_checks} unidad=casos detalle="Initial v1.0.0 manifest verified"')

        # Check 2: Incremental merge v1.0.0 -> v1.1.0 (audio v1 -> v2, calendar unchanged v1, new lighting v1)
        audio_v1_sha = m1["toolpacks"]["audio"]["versions"]["v1"]["sha256"]
        _make_synthetic_toolpack(
            tp_dir / "audio.toolpack",
            branch_name="audio",
            base_fp=base_fp,
            tools=["set_volume", "mute_channel", "set_eq"],
            seed=999,  # changed weights -> new sha256
        )
        _make_synthetic_toolpack(
            tp_dir / "lighting.toolpack",
            branch_name="lighting",
            base_fp=base_fp,
            tools=["set_brightness"],
            seed=303,
        )
        _make_synthetic_router(
            rt_dir / "root.codirouter",
            classes=["prose", "audio", "calendar", "lighting"],
            parent_branch="",
            seed=202,
        )

        m2 = build_codi_manifest(
            base_bacodi=base_dir,
            toolpacks_dir=tp_dir,
            routers_dir=rt_dir,
            release_version="v1.1.0",
            revision="v1.1.0",
            base_model="Qwen/Qwen3.5-4B",
            language="en",
            existing_manifest=m1,
            notes="Updated audio to v2 and added lighting",
            repo_root=repo_dir,
        )
        # Old release preserved
        assert "v1.0.0" in m2["releases"] and "v1.1.0" in m2["releases"]
        assert m2["releases"]["v1.0.0"]["toolpacks"] == {"audio": "v1", "calendar": "v1"}
        assert m2["releases"]["v1.1.0"]["toolpacks"] == {"audio": "v2", "calendar": "v1", "lighting": "v1"}
        assert m2["releases"]["latest"] == m2["releases"]["v1.1.0"]
        # Audio history preserved: v1 and v2 both exist
        assert set(m2["toolpacks"]["audio"]["versions"].keys()) == {"v1", "v2"}
        assert m2["toolpacks"]["audio"]["versions"]["v1"]["sha256"] == audio_v1_sha
        assert m2["toolpacks"]["audio"]["versions"]["v2"]["sha256"] != audio_v1_sha
        assert m2["toolpacks"]["audio"]["latest"] == "v2"
        # Calendar untouched: still only v1
        assert list(m2["toolpacks"]["calendar"]["versions"].keys()) == ["v1"]
        assert m2["toolpacks"]["calendar"]["latest"] == "v1"
        # Lighting added as v1
        assert list(m2["toolpacks"]["lighting"]["versions"].keys()) == ["v1"]
        # Router bumped to v2 while preserving v1
        assert set(m2["routers"]["root"]["versions"].keys()) == {"v1", "v2"}
        assert m2["routers"]["root"]["latest"] == "v2"
        tp(f'hecho=2 total={total_checks} unidad=casos detalle="Incremental merge v1.0.0 -> v1.1.0 OK"')

        # Check 3: HF Model Card YAML front-matter & sections
        card = build_hf_model_card(m2, repo_id="example-org/codi-demo", description="Domain-agnostic demo bundle.")
        assert card.startswith("---\n")
        fm_end = card.index("\n---\n", 4)
        front_matter = card[4:fm_end]
        assert "library_name: codi-engine" in front_matter
        assert "base_model: Qwen/Qwen3.5-4B" in front_matter
        for tag in ("codi-engine", "bacodi", "toolpack", "tool-calling"):
            assert f"- {tag}" in front_matter, f"Missing HF tag {tag}"
        assert "language:\n- en" in front_matter
        assert "license: apache-2.0" in front_matter
        assert "# example-org/codi-demo" in card
        assert "`audio`" in card and "`v2`" in card
        assert "`v1.1.0` (latest)" in card
        tp(f'hecho=3 total={total_checks} unidad=casos detalle="HF Model Card YAML & Markdown OK"')

        # Check 4: Compatibility checks (OK + rejections)
        ok, reasons = check_manifest_compatibility(
            m2,
            engine_info={"hidden_size": 160, "num_layers": 4, "arch": "qwen3_5_hybrid", "is_rotated": True},
            expected_sign_seed=20260924,
            expected_base_fp=base_fp_hex,
        )
        assert ok and reasons == [], f"Expected compatible, got {reasons}"

        # Reject hidden_size mismatch
        ok_h, reasons_h = check_manifest_compatibility(m2, engine_info={"hidden_size": 2560, "num_layers": 4})
        assert not ok_h and any("hidden_size" in r for r in reasons_h), f"Expected hidden_size rejection: {reasons_h}"

        # Reject sign_seed mismatch
        ok_s, reasons_s = check_manifest_compatibility(m2, expected_sign_seed=999999)
        assert not ok_s and any("sign_seed" in r for r in reasons_s), f"Expected sign_seed rejection: {reasons_s}"

        # Reject base_fingerprint_sha256 mismatch
        bad_fp = hashlib.sha256(b"different-base").hexdigest()
        ok_f, reasons_f = check_manifest_compatibility(m2, expected_base_fp=bad_fp)
        assert not ok_f and any("base_fingerprint_sha256" in r for r in reasons_f), (
            f"Expected base_fingerprint_sha256 rejection: {reasons_f}"
        )

        # Reject unsupported binary version / min_engine_version
        bad_m = json.loads(json.dumps(m2))
        bad_m["engine_compat"]["min_engine_version"] = "9.9.9"
        bad_m["engine_compat"]["toolpack_version"] = 2
        ok_v, reasons_v = check_manifest_compatibility(bad_m)
        assert not ok_v and len(reasons_v) >= 2
        tp(f'hecho=4 total={total_checks} unidad=casos detalle="Compatibility OK + hidden_size/seed/fp/version rejections OK"')

        # Check 5: CodiHubClient with mocked hf_hub_download & HfApi
        (repo_dir / MANIFEST_FILENAME).write_text(json.dumps(m2, indent=2), encoding="utf-8")
        (repo_dir / "README.md").write_text(card, encoding="utf-8")

        dl_calls: list[tuple[str, str, str]] = []

        def fake_hf_download(*, repo_id: str, filename: str, revision: str = "main", **_kw: Any) -> str:
            dl_calls.append((repo_id, filename, revision))
            p = repo_dir / filename
            if not p.is_file():
                raise FileNotFoundError(f"Mock HF missing {filename}")
            return str(p)

        api_events: list[tuple[str, Any]] = []

        class FakeHfApi:
            def __init__(self, token: str | None = None):
                self.token = token

            def create_repo(self, **kw: Any) -> None:
                api_events.append(("create_repo", kw))

            def upload_folder(self, **kw: Any) -> Any:
                api_events.append(("upload_folder", kw))
                return type("CommitInfo", (), {"commit_url": "https://huggingface.co/example-org/codi-demo/commit/abc"})()

            def create_tag(self, **kw: Any) -> None:
                api_events.append(("create_tag", kw))

        client = CodiHubClient(hf_hub_download_fn=fake_hf_download, hf_api_cls=FakeHfApi)
        fetched = client.fetch_manifest("example-org/codi-demo")
        assert fetched["format"] == MANIFEST_FORMAT
        assert dl_calls == [("example-org/codi-demo", MANIFEST_FILENAME, "main")]

        vers = client.list_versions(fetched)
        assert vers["releases"] == ["v1.0.0", "v1.1.0"]
        assert vers["toolpacks"]["audio"] == {"latest": "v2", "versions": ["v1", "v2"]}
        assert vers["routers"]["root"] == {"latest": "v2", "versions": ["v1", "v2"]}

        # Incompatible engine must fail BEFORE downloading the .toolpack weights
        dl_calls.clear()
        rejected = False
        try:
            client.download_toolpack(
                "example-org/codi-demo",
                "audio",
                version="latest",
                engine_info={"hidden_size": 9999},
            )
        except ValueError:
            rejected = True
        assert rejected, "Expected ValueError on incompatible engine"
        assert len(dl_calls) == 1 and dl_calls[0][1] == MANIFEST_FILENAME, (
            f"Weights should NOT be downloaded on mismatch, calls={dl_calls}"
        )

        # Compatible single-toolpack download
        dl_calls.clear()
        tp_downloaded = client.download_toolpack(
            "example-org/codi-demo",
            "audio",
            version="latest",
            engine_info={"hidden_size": 160, "num_layers": 4},
            expected_sign_seed=20260924,
            expected_base_fp=base_fp_hex,
        )
        assert tp_downloaded.is_file() and tp_downloaded.name == "audio.toolpack"
        assert dl_calls == [
            ("example-org/codi-demo", MANIFEST_FILENAME, "main"),
            ("example-org/codi-demo", "toolpacks/audio.toolpack", "v1.1.0"),
        ]

        # Download release with subset of branches
        rel_dl = client.download_release(
            "example-org/codi-demo",
            release="v1.1.0",
            base_profile="w4_lm8_g32",
            branches=["audio", "lighting"],
            engine_info={"hidden_size": 160, "num_layers": 4},
        )
        assert rel_dl["base"].name == "base-w4_lm8_g32.bacodi"
        assert set(rel_dl["toolpacks"].keys()) == {"audio", "lighting"}
        assert "root" in rel_dl["routers"]
        tp(f'hecho=5 total={total_checks} unidad=casos detalle="CodiHubClient fetch/list/download_toolpack/download_release OK"')

        # Check 6: publish_to_hf creates repo, uploads folder, and creates release + tp/* tags
        pub_res = client.publish_to_hf(
            "example-org/codi-demo",
            repo_dir,
            release_version="v1.1.0",
            create_repo=True,
            private=True,
        )
        assert pub_res["tags"] == ["v1.1.0", "tp/audio-v2", "tp/calendar-v1", "tp/lighting-v1"], pub_res
        tag_calls = [ev[1]["tag"] for ev in api_events if ev[0] == "create_tag"]
        assert tag_calls == ["v1.1.0", "tp/audio-v2", "tp/calendar-v1", "tp/lighting-v1"]
        assert any(ev[0] == "upload_folder" for ev in api_events)
        tp(f'hecho=6 total={total_checks} unidad=casos detalle="CodiHubClient publish_to_hf + Git tags OK"')

    tp('resultado="ok manifest_compat (6/6 checks)"')


# ---------------------------------------------------------------------------
# Phase 3: CLI `codi_train.py` help & manifest / publish-hf E2E
# ---------------------------------------------------------------------------


def step_cli_hub() -> None:
    tp('fase=cli_hub tope=30 detalle="Testing codi_train.py --help (manifest, publish-hf, toolpack) & CLI manifest E2E"')
    total_checks = 4

    # Check 1: --help on manifest & publish-hf
    for idx, sub in enumerate(("manifest", "publish-hf"), start=1):
        res = subprocess.run([sys.executable, str(CLI), sub, "--help"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"codi_train.py {sub} --help failed:\n{res.stderr}"
        assert "usage:" in res.stdout.lower()
        assert "--bacodi" in res.stdout and "--toolpacks" in res.stdout and "--repo-id" in res.stdout
        if sub == "publish-hf":
            assert "--dry-run" in res.stdout and "--private" in res.stdout and "--tag-toolpacks" in res.stdout
        tp(f'hecho={idx} total={total_checks} unidad=casos detalle="codi_train.py {sub} --help OK"')

    # Check 3: Verify toolpack --help documents toolpack_rich and all key options
    res_tp = subprocess.run([sys.executable, str(CLI), "toolpack", "--help"], capture_output=True, text=True, check=False)
    assert res_tp.returncode == 0
    for expected_opt in ("toolpack_rich", "--commit-steps", "--function-weight", "--param-weight", "--parent", "--tree-depth"):
        assert expected_opt in res_tp.stdout, f"Missing {expected_opt} in toolpack --help"
    tp(f'hecho=3 total={total_checks} unidad=casos detalle="codi_train.py toolpack --help options OK"')

    # Check 4: Run codi_train.py manifest + publish-hf --dry-run end-to-end on temp dir
    with tempfile.TemporaryDirectory(prefix="codi_cli_hub_") as tmp:
        out_dir = Path(tmp) / "hf_repo"
        (out_dir / "base").mkdir(parents=True)
        (out_dir / "toolpacks").mkdir(parents=True)
        (out_dir / "routers").mkdir(parents=True)

        b_path = _make_synthetic_bacodi(out_dir / "base" / "base-w4_lm8_g32.bacodi")
        bfp = compute_base_fingerprint(b_path)
        _make_synthetic_toolpack(out_dir / "toolpacks" / "audio.toolpack", branch_name="audio", base_fp=bfp, tools=["mute"])
        _make_synthetic_router(out_dir / "routers" / "root.codirouter", classes=["prose", "audio"])

        res_m = subprocess.run(
            [
                sys.executable,
                str(CLI),
                "manifest",
                "--bacodi", str(b_path),
                "--toolpacks", str(out_dir / "toolpacks"),
                "--routers", str(out_dir / "routers"),
                "--output-dir", str(out_dir),
                "--version", "v1.0.0",
                "--repo-id", "example-org/cli-demo",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_m.returncode == 0, f"codi_train.py manifest failed:\n{res_m.stdout}\n{res_m.stderr}"
        assert (out_dir / MANIFEST_FILENAME).is_file()
        assert (out_dir / "README.md").is_file()

        res_pub = subprocess.run(
            [
                sys.executable,
                str(CLI),
                "publish-hf",
                "--output-dir", str(out_dir),
                "--version", "v1.0.0",
                "--repo-id", "example-org/cli-demo",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_pub.returncode == 0, f"codi_train.py publish-hf --dry-run failed:\n{res_pub.stdout}\n{res_pub.stderr}"
        dry_json = json.loads(res_pub.stdout)
        assert dry_json["dry_run"] is True
        assert dry_json["planned_tags"] == ["v1.0.0", "tp/audio-v1"]
    tp(f'hecho=4 total={total_checks} unidad=casos detalle="CLI manifest + publish-hf --dry-run OK"')
    tp('resultado="ok cli_hub (4/4 checks)"')


# ---------------------------------------------------------------------------
# Phase 4: Server endpoints POST /v1/hub/inspect & POST /v1/hub/install
# ---------------------------------------------------------------------------


def _http_post(url: str, body: dict[str, Any], api_key: str | None = None) -> tuple[int, dict[str, Any]]:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def step_server_hub_endpoints() -> None:
    tp('fase=server_hub tope=30 detalle="Testing POST /v1/hub/inspect & POST /v1/hub/install on codi_server"')
    import importlib.util

    srv_path = ROOT / "examples" / "codi_server" / "server.py"
    spec = importlib.util.spec_from_file_location("codi_server_mod", srv_path)
    assert spec and spec.loader
    srv_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv_mod)

    total_checks = 4
    api_key = "hub-test-key"

    with tempfile.TemporaryDirectory(prefix="codi_srv_hub_") as tmp:
        repo_dir = Path(tmp) / "hub_repo"
        (repo_dir / "base").mkdir(parents=True)
        (repo_dir / "toolpacks").mkdir(parents=True)

        # Match mock runtime geometry (hidden_size=2560, num_layers=32) for compatible repo
        bacodi_ok = _make_synthetic_bacodi(
            repo_dir / "base" / "base-w4_lm8_g32.bacodi",
            hidden_size=2560,
            intermediate_size=64,
            num_layers=32,
        )
        bfp_ok = compute_base_fingerprint(bacodi_ok)
        _make_synthetic_toolpack(
            repo_dir / "toolpacks" / "calendar.toolpack",
            branch_name="calendar",
            base_fp=bfp_ok,
            tools=["create_event"],
            hidden_size=2560,
            intermediate_size=64,
            num_layers=32,
        )
        man_ok = build_codi_manifest(
            base_bacodi=bacodi_ok,
            toolpacks_dir=repo_dir / "toolpacks",
            routers_dir=None,
            release_version="v1.0.0",
            revision="v1.0.0",
            repo_root=repo_dir,
        )
        (repo_dir / MANIFEST_FILENAME).write_text(json.dumps(man_ok), encoding="utf-8")

        # Incompatible repo (hidden_size=128 != mock 2560)
        bad_dir = Path(tmp) / "bad_repo"
        bad_dir.mkdir(parents=True)
        man_bad = json.loads(json.dumps(man_ok))
        man_bad["engine_compat"]["hidden_size"] = 128
        (bad_dir / MANIFEST_FILENAME).write_text(json.dumps(man_bad), encoding="utf-8")

        def fake_dl(*, repo_id: str, filename: str, **_kw: Any) -> str:
            base = repo_dir if repo_id == "org/compat" else bad_dir
            p = base / filename
            if not p.is_file():
                raise FileNotFoundError(str(p))
            return str(p)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])

        rt = CodiRuntime(mock=True, max_slots=2)
        metrics = PrometheusMetrics()
        sched = ContinuousBatchScheduler(rt, metrics)
        sched.start()
        httpd = srv_mod.CodiHTTPServer(("127.0.0.1", port), rt, sched, metrics, api_key)
        httpd.hub_client = CodiHubClient(hf_hub_download_fn=fake_dl)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            # Check 1: Auth required
            code, _ = _http_post(f"{base_url}/v1/hub/inspect", {"repo_id": "org/compat"})
            assert code == 401, f"Expected 401 without auth, got {code}"
            tp(f'hecho=1 total={total_checks} unidad=casos detalle="Hub endpoints require auth (401)"')

            # Check 2: /v1/hub/inspect compatible & incompatible
            code, resp_ok = _http_post(f"{base_url}/v1/hub/inspect", {"repo_id": "org/compat"}, api_key=api_key)
            assert code == 200 and resp_ok["compatible"] is True and resp_ok["reasons"] == []
            assert "calendar" in resp_ok["toolpacks"] and "v1.0.0" in resp_ok["releases"]

            code, resp_bad = _http_post(f"{base_url}/v1/hub/inspect", {"repo_id": "org/incompat"}, api_key=api_key)
            assert code == 200 and resp_bad["compatible"] is False
            assert any("hidden_size" in r for r in resp_bad["reasons"])
            tp(f'hecho=2 total={total_checks} unidad=casos detalle="POST /v1/hub/inspect OK (compat + incompat)"')

            # Check 3: /v1/hub/install incompatible -> 422
            code, _ = _http_post(
                f"{base_url}/v1/hub/install",
                {"repo_id": "org/incompat", "branch": "calendar"},
                api_key=api_key,
            )
            assert code == 422, f"Expected 422 on incompatible install, got {code}"
            tp(f'hecho=3 total={total_checks} unidad=casos detalle="POST /v1/hub/install rejects incompatible (422)"')

            # Check 4: /v1/hub/install with load=True registers + hot-loads toolpack
            code, inst = _http_post(
                f"{base_url}/v1/hub/install",
                {"repo_id": "org/compat", "branch": "calendar", "version": "v1", "load": True},
                api_key=api_key,
            )
            assert code == 200, f"Install failed: {code} {inst}"
            assert inst["status"] == "loaded" and inst["loaded"] is True
            assert inst["toolpack"]["branch_name"] == "calendar"
            assert any(v["name"] == "calendar" for v in httpd.known_toolpacks.values())
            assert any(p.branch_name == "calendar" for p in rt.list_toolpacks())
            tp(f'hecho=4 total={total_checks} unidad=casos detalle="POST /v1/hub/install + live load OK"')
        finally:
            httpd.shutdown()
            httpd.server_close()
            sched.stop()
            rt.close()

    tp('resultado="ok server_hub (4/4 checks)"')


def main() -> int:
    tp("pasos=py_compile,manifest_compat,cli_hub,server_hub")
    step_py_compile()
    step_manifest_and_compat()
    step_cli_hub()
    step_server_hub_endpoints()
    print("[test_hub_manifest] ALL PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
