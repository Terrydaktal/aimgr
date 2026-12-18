"""Check the source indexes and signed-off artifacts without a GPU or live session."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "inference"
NATIVE = ROOT / "llm/qwen4"


def test_source_indexes_stay_inside_the_workspace():
    import runpy
    workspace = runpy.run_path(str(ROOT / "tools/link_workspace.py"))
    roots = list(workspace["roots"]().values())
    helper = (ROOT / "llm/shared/releases/qwen_release.py").resolve(strict=True)
    for engine in ("qwen3.8", "qwen4"):
        index = ROOT / "llm" / engine
        assert index.resolve(strict=True) == ROOT.parent / f"{engine}-r9700" / "llm" / engine
        expected = (index / "qwen_release.py").resolve(strict=True) if engine == "qwen4" else helper
        assert (index / "build/qwen_release.py").resolve(strict=True) == expected
        for name in ("build", "patches", "kernels", "instrumentation", "tests"):
            assert (index / name).is_dir()
    for index in (ROOT / "llm", ROOT / "radiance", ROOT / "runtime",
                  (ROOT / "llm/qwen3.8").resolve(), NATIVE.resolve()):
        for entry in index.rglob("*"):
            if entry.is_symlink():
                assert not entry.readlink().is_absolute()
                assert any(entry.resolve(strict=True).is_relative_to(root) for root in roots)


def test_qwen4_release_matches_the_live_qualification_receipt():
    receipt = json.loads((NATIVE / "qualification.json").read_text())
    from qwen_r9700_lab.kv_cache_store import QUALIFIED

    assert QUALIFIED[receipt["deployment_id"]] == receipt["fingerprint"]
    hashes = receipt["hashes"]
    assert receipt["release"] == "radiance-2.10.1-" + hashes["radiance"][:16]
    assert {"libref.so", "libgeneric.so", "libr4d.so", "qwen4exp_fp8.so"} <= hashes.keys()
    entries = [line.split() for line in (NATIVE / "native.sha256").read_text().splitlines()]
    assert len(entries) == len(hashes)
    assert {name: digest for digest, name in entries} == hashes
    assert hashlib.sha256((NATIVE / "radiance.yaml").read_bytes()).hexdigest() == hashes["radiance.yaml"]
    unit = NATIVE / "qwen4-radiance.service"
    assert hashlib.sha256(unit.read_bytes()).hexdigest() == receipt["verified_live_unit_sha256"]
    profile = json.loads((ROOT.parent / "aimgr/configs/profiles.json").read_text())
    assert profile["backends"]["qwen4"]["release"] == receipt["release"]
    if "snapshot-reference" in unit.read_text() or "snapshot_reference_sha256" in receipt:
        previous = json.loads(
            (ROOT / "benchmarks/results/qwen4-2101-live-20261217.json").read_text()
        )
        assert receipt["snapshot_reference_sha256"] == previous["hashes"]["radiance"]
        assert receipt["previous_release"] == previous["release"]
        assert receipt["tier_path"] == previous["tier_path"]
        assert receipt["fingerprint"] == previous["fingerprint"]
        assert f'{receipt["tier_path"]}:/snapshots ' in unit.read_text()
        assert "/snapshot-reference:/run/coherence-snapshot-reference:ro" in unit.read_text()
    for key in ("qwen4_service", "qwen4_runtime"):
        assert Path(receipt[key]).name == receipt["release"]
        assert receipt[key] in unit.read_text()


def test_publication_rejects_nonportable_source_links(tmp_path, monkeypatch):
    import runpy

    validate = runpy.run_path(str(ROOT / "tools/check_publication.py"))["indexed_source"]
    monkeypatch.setitem(validate.__globals__, "ROOT", tmp_path)
    source = tmp_path / "source"
    source.write_text("example")
    link = tmp_path / "index"
    chain = tmp_path / "alias"
    chain.symlink_to("index")
    tracked = {source, link, chain}
    link.symlink_to("source")
    assert validate(chain, tracked, set())
    assert not validate(chain, tracked - {source}, set())
    assert not validate(chain, tracked - {link}, set())
    for invalid in (source, "../outside", "alias", "missing"):
        link.unlink()
        link.symlink_to(invalid)
        assert not validate(chain, tracked, set())


def test_legacy_paths_do_not_nest_engine_sources():
    legacy = ROOT / "runtime/radiance"
    for engine in ("qwen3.8", "qwen4"):
        target = ROOT / "llm" / engine
        assert target.is_dir() and target.resolve() == ROOT.parent / f"{engine}-r9700" / "llm" / engine
        assert (ROOT / "radiance" / engine).resolve(strict=True) == target.resolve()
        other = ROOT / "llm" / ("qwen4" if engine == "qwen3.8" else "qwen3.8")
        for entry in target.rglob("*"):
            if entry.is_symlink():
                assert not entry.resolve(strict=True).is_relative_to(other.resolve())
    assert (legacy / "qwen4-native").resolve(strict=True) == NATIVE.resolve()
    assert all(p.is_symlink() for p in legacy.iterdir() if p.name != "__pycache__")


def test_worker_manifest_links_each_model_to_its_owner():
    runtime = ROOT / "runtime/python-workers"
    owners = {ROOT / "images" / name for name in ("clip", "face", "ocr")} | {ROOT / "text"}
    assert all(owner.is_dir() for owner in owners)
    manifest = json.loads((runtime / "sources.json").read_text())
    names = manifest["common"] + list(manifest["models"].values())
    for name in manifest["models"].values():
        folder = (runtime / name).resolve(strict=True).parent
        assert (folder / "pyproject.toml").is_file() and (folder / "uv.lock").is_file()
    sources = [(runtime / name).resolve(strict=True) for name in names]
    assert len(set(sources)) == len(names)
    assert set(sources) == {(runtime / name).resolve() for name in manifest["common"]} | {
        source.resolve() for owner in owners for source in owner.rglob("*.py") if ".venv" not in source.parts
    }
    assert ".config/aimgr" not in (runtime / "worker.py").read_text()
