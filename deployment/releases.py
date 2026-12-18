"""Coordinate the manager, packaged inference adapters and installed desktop profile."""

import fcntl
import hashlib
import json
import re
import subprocess
from pathlib import Path

from deployment.rollback import Snapshot

LIFECYCLE = Path("integrations/pi/backend-lifecycle.json")
RECEIPT = Path.home() / ".local/state/aimgr/previous.json"


def client_paths():
    settings = json.loads(
        (Path.home() / ".config/qwen-r9700/pi-radiance/client.json").read_text()
    )
    return {
        "manifest": Path(__file__).resolve().parent.parent / "configs/profiles.json",
        "pi-source": Path(settings["clientRoot"]) / LIFECYCLE,
        "pi-installed": Path(settings["runtimeRoot"])
        / "install/desktop/current"
        / LIFECYCLE,
    }


def ssh(command, **kwargs):
    return (
        subprocess.check_output(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "ai",
                command,
            ],
            **kwargs,
        )
        .decode()
        .strip()
    )


def remote_build():
    build = ssh("readlink -f ~/.local/share/aimgr/current").split("/")[-1]
    if not re.fullmatch("[0-9a-f]{16}", build):
        raise ValueError("Unknown active manager release")
    return build


def activate(build):
    if not re.fullmatch("[0-9a-f]{16}", build):
        raise ValueError("Invalid release")
    ssh(
        f"cd ~/.local/share/aimgr/releases/{build} && python3 -c 'import deploy; deploy.verify_bundle(deploy.HERE)' && python3 deploy.py install --keep-releases"
    )


def transaction(name, rollback, prepare):
    import deploy
    from cli.commands.operations import desktop_checks, host
    from registry import sync_client

    if name != "all":
        if prepare:
            raise ValueError("--prepare stages the complete release")
        return deploy.deploy_one(name, rollback)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with RECEIPT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = client_paths()
        launcher_root = files["pi-source"].parents[2] / "launchers/radiance"
        profile = files["pi-installed"].parents[2]
        installer = launcher_root / "scripts/install-pi-client-profile"
        client_pins = launcher_root / "client/aimgr-v1.json"
        before = remote_build()
        current = profile.resolve(strict=True)
        snapshot = Snapshot(
            [
                files["pi-source"],
                profile,
                launcher_root / "scripts/pi-radiance-launch-helper",
                client_pins,
                RECEIPT,
            ]
        )
        previous = dict(manager=before, pi=current.name)
        if rollback:
            last = json.loads(RECEIPT.read_bytes())
            build = last["manager"]
            if not re.fullmatch("[0-9a-f]{64}", last["pi"]):
                raise ValueError("Unrecognised Pi release")
            prior = profile.parent / "releases" / last["pi"]
            subprocess.run([installer, "--verify-profile", prior], check=True)
            # A manager rollback cannot safely switch live model weights.
            if (prior / LIFECYCLE).read_bytes() != files["manifest"].read_bytes():
                raise RuntimeError(
                    "Previous release requires a different qualified engine"
                )
        else:
            data = deploy.bundle()
            build = hashlib.sha256(data).hexdigest()[:16]
            if build != before:
                dest = f".local/share/aimgr/releases/{build}"
                ssh(
                    f"mkdir -p {dest} && cd {dest} && tar xf -"
                    + (" && python3 deploy.py install --prepare" if prepare else ""),
                    input=data,
                )
            if prepare:
                if build == before:
                    ssh(
                        "cd ~/.local/share/aimgr/current && python3 -c 'import deploy; deploy.verify_bundle(deploy.HERE)'"
                    )
                print("Prepared", build)
                return
        if remote_build() != before:
            raise RuntimeError("Another deployment selected a different release")
        switched = False
        try:
            if build != before:
                activate(build)
                switched = True
            sync_client(files["pi-source"])
            if rollback:
                deploy.link(profile, prior.relative_to(profile.parent))
            elif files["pi-installed"].read_bytes() != files["manifest"].read_bytes() or (
                client_pins.exists() and (
                    not (current / "client/aimgr-v1.json").is_file()
                    or (current / "client/aimgr-v1.json").read_bytes() != client_pins.read_bytes()
                )
            ):
                subprocess.run(
                    [
                        installer,
                        "--staging",
                        "--install-root",
                        profile.parent.parent,
                        "--refresh-client",
                    ],
                    check=True,
                )
            subprocess.run(
                [installer, "--verify-profile", profile.resolve(strict=True)],
                check=True,
            )
            report = host("doctor")
            desktop_checks(report)
            if not report["ok"] or report["checks"]["manager"]["detail"] != build:
                raise RuntimeError(
                    f"Deployment verification failed: {report['checks']}"
                )
            if switched or current != profile.resolve():
                deploy.replace(RECEIPT, json.dumps(previous).encode())
        except BaseException:
            snapshot.restore()
            if switched and remote_build() == build:
                activate(before)
            raise
        print("Verified manager and Pi profile", build)
