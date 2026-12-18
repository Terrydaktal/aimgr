"""Record and check Qwen release contents. Selection never restarts a worker."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MANIFEST = "build-manifest.json"
NATIVE = ("radiance", "libr4d.so", "qwen4exp_fp8.so")
UPSTREAM_2101 = "fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949"
PLUGINS_2101 = ("libref.so", "libgeneric.so")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(folder):
    result = {}
    for p in sorted(folder.rglob("*")):
        name = p.relative_to(folder)
        if str(name) == MANIFEST or "__pycache__" in name.parts or p.suffix == ".pyc":
            continue
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink in release: {name}")
        if p.is_file():
            result[str(name)] = digest(p)
    if not result:
        raise ValueError(f"Empty release: {folder}")
    return result


def write_json(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)


def native_build(workspace, image, targets):
    """Retain the old build command while Qwen4 owns build qualification."""
    sibling = Path(__file__).resolve().parents[4] / "qwen4-r9700"
    engine = Path(os.environ.get("QWEN4_ROOT", sibling)).expanduser()
    driver = engine / "llm/qwen4/qwen_release.py"
    subprocess.run([sys.executable, driver, "build", workspace, image, *targets], check=True)


def elf_comments(folder):
    result = []
    for path in sorted(folder.rglob("*")):
        if path.name not in NATIVE and ".so" not in path.name:
            continue
        if path.is_file():
            proc = subprocess.run(
                ["readelf", "-p", ".comment", path],
                check=False,
                capture_output=True,
                text=True,
                errors="replace",
            )
            for line in proc.stdout.splitlines():
                if "]" in line and line.split("]", 1)[1].strip() not in result:
                    result.append(line.split("]", 1)[1].strip())
    return result


def paths(root, family, release):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", release):
        raise ValueError("Invalid release ID")
    pair = [
        root / part / family / "releases" / release for part in ("runtime", "services")
    ]
    if any(
        p.is_symlink() or not p.is_dir() or p.resolve() != p.absolute() for p in pair
    ):
        raise ValueError(f"Expected a real runtime and service directory for {release}")
    return pair


def native_pins(runtime, service):
    expected = {runtime / name for name in NATIVE} | {service / "radiance.yaml"}
    if any((runtime / name).exists() for name in PLUGINS_2101):
        expected.update(runtime / name for name in PLUGINS_2101)
    if (runtime / "libsqlite3.so.0").exists():
        expected.add(runtime / "libsqlite3.so.0")
    pinned = {}
    for line in (service / "native.sha256").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        p = Path(name)
        if p not in expected and not (
            p.name == "radiance" and p.parent.parent == runtime.parent
        ):
            raise ValueError(f"Invalid native path {p}")
        if p.resolve() != p or digest(p) != checksum:
            raise ValueError(f"Native hash mismatch for {p}")
        pinned[str(p)] = checksum
    if not expected.issubset(map(Path, pinned)):
        raise ValueError("Incomplete native manifest")
    return pinned


def record(root, family, release, build=None):
    runtime, service = paths(root, family, release)
    data = {
        "schema": 1,
        "release": release,
        "family": family,
        "gpu_arch": "gfx1201",
        "source_revision": None,
        "compiler": elf_comments(runtime),
        "patches": None,
        "provenance": "retrospective inventory",
    }
    if family == "qwen3.8":
        abi = service / "snapshot-abi-chat-cache-v1.json"
        cfg = json.loads(abi.read_text())
        meta = cfg["runtime"]
        patches = meta["chat_storage"]["modules"] | meta["release_files"]
        for name, expected in patches.items():
            path = service / "radiance-vllm-mxfp4" / name
            if not path.resolve().is_relative_to(service) or digest(path) != expected:
                raise ValueError(f"ABI mismatch for {name}")
        data.update(
            source_revision=meta["source_commit"],
            image=meta["image_id"],
            patches=patches,
            kernel_hashes=meta["kernel_hashes"],
            runtime_abi=digest(abi),
            data_abi=cfg["storage"]["data_abi"],
        )
    else:
        data["pins"] = native_pins(runtime, service)
        if build:
            info = json.loads(build.read_text())
            if info["profile"] != "production" or info["gpu_arch"] != "gfx1201":
                raise ValueError("A production build is required")
            required = set(NATIVE)
            if info.get("source_revision") == UPSTREAM_2101:
                required.update(PLUGINS_2101)
            if (
                "chat-snapshots.patch" in info.get("patches", {})
                or (runtime / "libsqlite3.so.0").exists()
            ):
                required.add("libsqlite3.so.0")
            if any(
                not (runtime / key).is_file()
                or info["binaries"].get(key) != digest(runtime / key)
                for key in required
            ):
                raise ValueError("Build does not match installed binaries")
            data.update(
                build=info,
                source_revision=info["source_revision"],
                patches=info["patches"],
                provenance=info["patch_evidence"],
            )
    data["runtime"] = inventory(runtime)
    data["services"] = inventory(service)
    for directory in (runtime, service):
        p = directory / MANIFEST
        if p.exists() and json.loads(p.read_text()) != data:
            raise ValueError(f"Manifest exists with different contents: {p}")
    for directory in (runtime, service):
        if not (directory / MANIFEST).exists():
            write_json(directory / MANIFEST, data)


def verify(root, family, release):
    runtime, service = paths(root, family, release)
    data = json.loads((runtime / MANIFEST).read_text())
    if (
        data["family"] != family
        or data["release"] != release
        or data != json.loads((service / MANIFEST).read_text())
    ):
        raise ValueError("Mismatched release pair")
    if data["runtime"] != inventory(runtime) or data["services"] != inventory(service):
        raise ValueError(f"Release contents changed: {release}")
    if family == "qwen4" and data["pins"] != native_pins(runtime, service):
        raise ValueError("Native pins changed")
    return runtime, service


def select(root, family, release, previous=None):
    # Services execute immutable, pinned paths. These pointers are for operators.
    with (root / ".release.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        selected = verify(root, family, release)
        parents = [p.parent.parent for p in selected]

        def read_links(name):
            values = set()
            for parent in parents:
                p = parent / name
                if p.is_symlink() and p.readlink().parent == Path("releases"):
                    values.add(p.readlink().name)
                elif p.exists() or p.is_symlink():
                    raise ValueError(f"Unsafe pointer: {p}")
                else:
                    values.add(None)
            if len(values) != 1:
                raise ValueError(f"Inconsistent {name} pointers")
            return values.pop()

        current = read_links("current")
        old = read_links("previous")
        previous = previous or (current if current != release else old)
        if previous:
            if previous == release:
                raise ValueError("Cannot use current as previous")
            verify(root, family, previous)
        changed = []

        def point(p, target):
            if not target:
                p.unlink(missing_ok=True)
                return
            temp = p.with_name(f".{p.name}.{os.getpid()}")
            temp.symlink_to(Path("releases") / target)
            temp.replace(p)

        try:
            for name, target, before in (
                ("previous", previous, old),
                ("current", release, current),
            ):
                if target == before:
                    continue
                for parent in parents:
                    point(parent / name, target)
                    changed.append((parent / name, before))
        except BaseException:
            for path, before in reversed(changed):
                point(path, before)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    b = commands.add_parser("build")
    b.add_argument("workspace", type=Path)
    b.add_argument("image")
    b.add_argument("targets", nargs="+")
    for name in ("record", "verify", "select"):
        p = commands.add_parser(name)
        p.add_argument("root", type=Path)
        p.add_argument("family", choices=("qwen3.8", "qwen4"))
        p.add_argument("release")
        if name == "record":
            p.add_argument("--build", type=Path)
        if name == "select":
            p.add_argument("--previous")
    args = vars(parser.parse_args())
    if args["action"] == "record" and args["family"] == "qwen4" and not args["build"]:
        parser.error(
            "Qwen4 requires --build pointing to its production build-manifest.json"
        )
    {"record": record, "build": native_build, "select": select, "verify": verify}[
        args.pop("action")
    ](**args)
