"""Synthetic release trees, no model or GPU required."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release = load("manager_release", ROOT / "tools/qwen_release.py")
native = load("native_release", ROOT / "llm/qwen4/qwen_release.py")


def pair(root, version):
    runtime, service = (
        root / name / "qwen4/releases" / version for name in ("runtime", "services")
    )
    runtime.mkdir(parents=True)
    service.mkdir(parents=True)
    files = [runtime / n for n in release.NATIVE] + [service / "radiance.yaml"]
    for p in files:
        p.write_text(version)
    (service / "native.sha256").write_text(
        "".join(f"{release.digest(p)}  {p}\n" for p in files)
    )
    return runtime, service


def test_selection_verifies_both_halves_and_keeps_previous(tmp_path):
    a = pair(tmp_path, "a")
    b = pair(tmp_path, "b")
    for name in ["a", "b"]:
        release.record(tmp_path, "qwen4", name)
        release.select(tmp_path, "qwen4", name)
    release.select(tmp_path, "qwen4", "b")
    for old, new in zip(a, b, strict=True):
        parent = old.parent.parent
        assert (parent / "current").resolve() == new
        assert (parent / "previous").resolve() == old
    (a[0] / "radiance").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        release.select(tmp_path, "qwen4", "a")
    assert (a[0].parent.parent / "current").resolve() == b[0]
    (b[1] / "radiance.yaml").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        release.verify(tmp_path, "qwen4", "b")


def test_reject_links_missing_native_pin_and_unsafe_release(tmp_path):
    runtime, service = pair(tmp_path, "a")
    for name in ("..", "x/y", "/"):
        with pytest.raises(ValueError):
            release.paths(tmp_path, "qwen4", name)
    (runtime / "indirect").symlink_to(service / "radiance.yaml")
    with pytest.raises(ValueError, match="symlink"):
        release.record(tmp_path, "qwen4", "a")
    (runtime / "indirect").unlink()
    (service / "native.sha256").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        release.record(tmp_path, "qwen4", "a")


def test_reject_diagnostic_and_mismatched_build(tmp_path):
    pair(tmp_path, "a")
    manifest = tmp_path / "build.json"
    manifest.write_text(json.dumps({"profile": "diagnostic"}))
    with pytest.raises(ValueError, match="production"):
        release.record(tmp_path, "qwen4", "a", manifest)
    manifest.write_text(
        json.dumps(
            {
                "profile": "production",
                "gpu_arch": "gfx1201",
                "binaries": {"radiance": "wrong"},
            }
        )
    )
    with pytest.raises(ValueError, match="does not match"):
        release.record(tmp_path, "qwen4", "a", manifest)


def test_build_receipt_includes_artifact_and_compiler(tmp_path, monkeypatch):
    monkeypatch.delenv("RAD_BUILD_PROFILE", raising=False)
    monkeypatch.delenv("RAD_SOURCE_REVISION", raising=False)
    build = tmp_path / "build-gfx1201"
    build.mkdir()
    for name in ("radiance", "hip-compiler.txt", "CMakeCache.txt"):
        (build / name).write_text(name)
    native.native_build(tmp_path, "test-image", ["radiance"])
    meta = json.loads((build / release.MANIFEST).read_text())
    assert meta["binaries"] == {"radiance": release.digest(build / "radiance")}
    assert meta["profile"] == "diagnostic"
    assert meta["compiler"] == "hip-compiler.txt"


def test_production_patch_sequence_and_dirty_source(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("RAD_BUILD_PROFILE", "production")
    monkeypatch.setenv("RAD_SOURCE_REVISION", "1" * 40)
    monkeypatch.setattr(native, "PRODUCTION", ["first"])
    for folder in ("source", "baseline", "build-gfx1201"):
        (tmp_path / folder).mkdir()
    (tmp_path / "baseline/file").write_text("a\n")
    (tmp_path / "source/file").write_text("b\n")
    (tmp_path / "first.patch").write_text(
        "--- a/file\n+++ b/file\n@@ -1 +1 @@\n-a\n+b\n"
    )
    build = tmp_path / "build-gfx1201"
    for name in (*release.NATIVE, "hip-compiler.txt", "CMakeCache.txt"):
        (build / name).write_text("a")
    native.native_build(tmp_path, "image", ["radiance"])
    pair(tmp_path, "a")
    release.record(tmp_path, "qwen4", "a", build / release.MANIFEST)
    release.verify(tmp_path, "qwen4", "a")
    (tmp_path / "source/file").write_text("diagnostic instrumentation\n")
    with pytest.raises(subprocess.CalledProcessError):
        native.native_build(tmp_path, "image", ["radiance"])


def test_chat_store_requires_pinned_sqlite_runtime(tmp_path):
    runtime, service = pair(tmp_path, "chat")
    build = tmp_path / "build.json"
    sqlite = runtime / "libsqlite3.so.0"
    sqlite.write_bytes(b"sqlite")
    build.write_text(
        json.dumps(
            {
                "profile": "production",
                "gpu_arch": "gfx1201",
                "source_revision": "4" * 40,
                "patches": {"chat-snapshots.patch": "d" * 64},
                "patch_evidence": "verified against baseline",
                "binaries": {p.name: release.digest(p) for p in runtime.iterdir()},
            }
        )
    )
    with pytest.raises(ValueError, match="Incomplete native manifest"):
        release.record(tmp_path, "qwen4", "chat", build)
    with (service / "native.sha256").open("a") as pins:
        pins.write(f"{release.digest(sqlite)}  {sqlite}\n")
    release.record(tmp_path, "qwen4", "chat", build)
    release.verify(tmp_path, "qwen4", "chat")
    sqlite.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        release.verify(tmp_path, "qwen4", "chat")


def test_2101_requires_matched_plugins_and_versioned_stack(tmp_path, monkeypatch):
    monkeypatch.setenv("RAD_SOURCE_REVISION", release.UPSTREAM_2101)
    monkeypatch.setenv("RAD_BUILD_PROFILE", "production")
    monkeypatch.setenv("RAD_PLUGIN_RUNTIME", str(tmp_path / "legacy"))
    source, base = tmp_path / "source", tmp_path / "baseline"
    source.mkdir()
    base.mkdir()
    for name in native.PRODUCTION_2101:
        (tmp_path / f"{name}.patch").write_text(
            f"diff --git a/{name} b/{name}\nnew file mode 100644\n"
            f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+{name}\n"
        )
        (source / name).write_text(name + "\n")
    with pytest.raises(ValueError, match="ABI 51"):
        native.native_build(tmp_path, "test", [])
    monkeypatch.delenv("RAD_PLUGIN_RUNTIME")
    build = tmp_path / "build-gfx1201"
    build.mkdir()
    for name in (
        "libsqlite3.so.0",
        "hip-compiler.txt",
        "CMakeCache.txt",
        "bin/radiance",
        "radiance_home/architectures/qwen4exp_fp8.so",
        "radiance_home/kernels/libr4d.so",
    ):
        (build / name).parent.mkdir(parents=True, exist_ok=True)
        (build / name).write_text(name)
    with pytest.raises(ValueError, match="Missing ABI 51"):
        native.native_build(tmp_path, "test", [])
    for plugin in release.PLUGINS_2101:
        (build / "radiance_home/kernels" / plugin).write_text(plugin)
    native.native_build(tmp_path, "test", [])
    record = json.loads((build / release.MANIFEST).read_text())
    assert list(record["patches"]) == [f"{s}.patch" for s in native.PRODUCTION_2101]
    assert record["source_revision"] == release.UPSTREAM_2101


def test_2101_verifies_both_auxiliary_kernel_pins(tmp_path):
    runtime, service = pair(tmp_path, "candidate")
    for name in release.PLUGINS_2101:
        path = runtime / name
        path.write_text(name)
        with pytest.raises(ValueError, match="Incomplete"):
            release.native_pins(runtime, service)
        with (service / "native.sha256").open("a") as pins:
            print(release.digest(path), path, file=pins)
    assert len(release.native_pins(runtime, service)) == 6


def test_2101_freezes_verified_files_outside_build(tmp_path):
    import runpy

    folder = Path(__file__).resolve().parents[1] / "llm/qwen4/upstream-2.10.1"
    try:
        module = runpy.run_path(str(folder / "bundle.py"))
    finally:
        sys.path.pop(0)
    source = tmp_path / "build"
    source.mkdir()
    for name in module["FILES"]:
        (source / name).write_text(name)
    record = {
        "source_revision": release.UPSTREAM_2101,
        "profile": "production",
        "gpu_arch": "gfx1201",
        "patches": {p.name: release.digest(p) for p in folder.glob("*.patch")},
        "binaries": {p.name: release.digest(p) for p in source.iterdir()},
    }
    (source / release.MANIFEST).write_text(json.dumps(record))
    target = tmp_path / "frozen"
    module["bundle"](source, target)
    (source / "radiance").write_text("other")
    assert (target / "bin/radiance").read_text() == "radiance"
    with pytest.raises(FileExistsError):
        module["bundle"](source, target)
    with pytest.raises(ValueError, match="Binary digest mismatch"):
        module["bundle"](source, tmp_path / "damaged")
    assert not (tmp_path / "damaged").exists()
