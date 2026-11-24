#!/usr/bin/env python
"""Check workstation dependencies, CUDA, runtime provenance and external assets."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tomllib
from importlib import import_module, metadata, util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

SHARED_RELEASE = os.environ.get("ISAAC_SHARED_RELEASE")
SHARED_LAB_REVISION = "67fe12806afbdb8bf8e125866661dd201088a54d"
OFFICIAL_ISAAC_SIM_ROOT = Path(os.environ.get("ISAAC_SIM_DIR", Path.home() / "isaacsim"))
OFFICIAL_ISAAC_LAB_ROOT = Path(os.environ.get("ISAAC_LAB_DIR", Path.home() / "IsaacLab"))
EXPECTED_ISAAC_SIM_VERSION = "6.0.1"
EXPECTED_ISAAC_SIM_BUILD = "6.0.1-rc.7+release.42383.32955d8d.gl"
ISAAC_SIM_APP_FILE = OFFICIAL_ISAAC_SIM_ROOT / "apps" / "isaacsim.exp.full.kit"
EXPECTED_ISAAC_LAB_BRANCH = "release/3.0.0-beta2"
EXPECTED_ISAAC_LAB_REMOTE = "origin/release/3.0.0-beta2"
OFFICIAL_ISAAC_LAB_REMOTES = {
    "git@github.com:isaac-sim/IsaacLab.git",
    "https://github.com/isaac-sim/IsaacLab.git",
}
PURDUE_PACKAGE_MODULE = "ihmc_alex_isaaclab.robots.alex_purdue"
PURDUE_PACKAGE_MODULE_FILE = (
    Path(os.environ.get("ALEXDOOR_ALEX_ROOT", REPO_ROOT.parent / "Alex"))
    / "src"
    / "ihmc_alex_isaaclab"
    / "robots"
    / "alex_purdue.py"
)

PYTHON_PACKAGES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "h5py": "h5py",
    "Pillow": "PIL",
    "opencv-python-headless": "cv2",
    "trimesh": "trimesh",
    "gymnasium": "gymnasium",
}
REQUIRED_PACKAGES = ("isaaclab", "ihmc-alex-isaaclab", "torch", "warp-lang", *PYTHON_PACKAGES)


def _pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "MISSING"


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={repo.resolve()}", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _isaac_sim_version_failure(build: str, app_version: str) -> str | None:
    """Require NVIDIA's exact 6.0.1 GA archive identity and app version."""

    if build == EXPECTED_ISAAC_SIM_BUILD and app_version == EXPECTED_ISAAC_SIM_VERSION:
        return None
    return (
        f"Isaac Sim identity is build={build!r}, app={app_version!r}; expected "
        f"official GA build={EXPECTED_ISAAC_SIM_BUILD!r}, app={EXPECTED_ISAAC_SIM_VERSION!r}"
    )


def _cuda_failure(available: bool, probe_error: BaseException | None = None) -> str | None:
    """Require a visible CUDA device for the supported simulator and policy workflows."""

    if probe_error is not None:
        return f"CUDA probe failed: {probe_error.__class__.__name__}: {probe_error}"
    if not available:
        return "CUDA is not available from the supported Isaac Lab Python"
    return None


def _check_provenance() -> tuple[list[str], list[str]]:
    """Verify exact runtime provenance; returns (failures, warnings)."""
    failures: list[str] = []
    warnings: list[str] = []

    if SHARED_RELEASE:
        release = Path(SHARED_RELEASE).resolve()
        lab = (release / "IsaacLab").resolve()
        spec = util.find_spec("isaaclab")
        expected = lab / "source/isaaclab/isaaclab/__init__.py"
        if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
            failures.append(f"Expected the installed Isaac Lab module at {expected}")
        revision = _git(lab, "rev-parse", "HEAD") if (lab / ".git").exists() else None
        if revision is None and (receipt := os.environ.get("ALEXDOOR_LAB_RECEIPT")):
            try:
                deployment = json.loads(Path(receipt).read_text())
                if Path(deployment["release"]).resolve() == release:
                    revision = deployment["lab_revision"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                failures.append(f"Invalid deployment receipt: {error}")
        if revision != SHARED_LAB_REVISION:
            failures.append(f"Isaac Lab revision {revision!r}, expected {SHARED_LAB_REVISION}")
        if _pkg_version("isaacsim") != "6.2.0.0":
            failures.append("Expected Isaac Sim 6.2.0.0 in the active interpreter")
        else:
            installed = Path(metadata.distribution("isaacsim").locate_file("isaacsim")).resolve()
            if installed != OFFICIAL_ISAAC_SIM_ROOT.resolve() or not installed.is_relative_to(
                release
            ):
                failures.append(f"Unexpected installed Isaac Sim module at {installed}")
        print(f"  shared release    : {release}")
        print(f"  isaac lab revision: {revision}")
        return failures, warnings

    version_file = OFFICIAL_ISAAC_SIM_ROOT / "VERSION"
    if version_file.is_file():
        build = version_file.read_text().splitlines()[0].strip()
        try:
            app_version = str(tomllib.loads(ISAAC_SIM_APP_FILE.read_text())["package"]["version"])
        except (KeyError, OSError, tomllib.TOMLDecodeError):
            app_version = "unavailable"
        print(f"  isaac sim build   : {build}")
        print(f"  isaac sim app     : {app_version}")
        version_failure = _isaac_sim_version_failure(build, app_version)
        if version_failure is not None:
            failures.append(version_failure)
    else:
        print(f"  isaac sim VERSION : MISSING ({version_file})")
        failures.append(f"Isaac Sim VERSION file missing: {version_file}")

    branch = _git(OFFICIAL_ISAAC_LAB_ROOT, "rev-parse", "--abbrev-ref", "HEAD")
    describe = _git(OFFICIAL_ISAAC_LAB_ROOT, "describe", "--always", "--dirty")
    print(f"  isaac lab branch  : {branch or 'unavailable'}")
    print(f"  isaac lab describe: {describe or 'unavailable'}")
    if branch is None:
        failures.append("Isaac Lab git state unavailable (not a git checkout?)")
    elif branch != EXPECTED_ISAAC_LAB_BRANCH:
        failures.append(f"Isaac Lab branch is {branch!r}, expected {EXPECTED_ISAAC_LAB_BRANCH!r}")
    status = _git(OFFICIAL_ISAAC_LAB_ROOT, "status", "--porcelain")
    if status is None:
        failures.append("Isaac Lab worktree status is unavailable")
    elif status:
        failures.append("Isaac Lab worktree is not clean")
    head = _git(OFFICIAL_ISAAC_LAB_ROOT, "rev-parse", "HEAD")
    remote_head = _git(OFFICIAL_ISAAC_LAB_ROOT, "rev-parse", EXPECTED_ISAAC_LAB_REMOTE)
    if head is None or remote_head is None:
        failures.append(f"Isaac Lab cannot resolve HEAD and {EXPECTED_ISAAC_LAB_REMOTE}")
    elif head != remote_head:
        failures.append(
            f"Isaac Lab HEAD {head} differs from {EXPECTED_ISAAC_LAB_REMOTE} {remote_head}"
        )
    remote_url = _git(OFFICIAL_ISAAC_LAB_ROOT, "remote", "get-url", "origin")
    if remote_url not in OFFICIAL_ISAAC_LAB_REMOTES:
        failures.append(f"Isaac Lab origin is not the official NVIDIA repository: {remote_url!r}")

    symlink = OFFICIAL_ISAAC_LAB_ROOT / "_isaac_sim"
    if symlink.exists():
        target = symlink.resolve()
        print(f"  _isaac_sim -> {target}")
        if target != OFFICIAL_ISAAC_SIM_ROOT.resolve():
            failures.append(
                f"IsaacLab/_isaac_sim resolves to {target}, "
                f"not {OFFICIAL_ISAAC_SIM_ROOT} (launcher would run a different sim)"
            )
    else:
        print("  _isaac_sim        : absent")
        warnings.append("IsaacLab/_isaac_sim symlink absent (Isaac Lab not linked?)")

    return failures, warnings


def _purdue_module_failure() -> str | None:
    """Return an actionable failure when the Alex package is unavailable."""

    module_file = PURDUE_PACKAGE_MODULE_FILE
    try:
        spec = util.find_spec(PURDUE_PACKAGE_MODULE)
    except (AttributeError, ImportError, ModuleNotFoundError, ValueError) as error:
        detail = f"find_spec raised {error.__class__.__name__}: {error}"
    else:
        origin = getattr(spec, "origin", None) if spec is not None else None
        if origin is not None:
            try:
                resolved_origin = Path(origin).resolve()
            except (OSError, RuntimeError):
                resolved_origin = None
            if resolved_origin == module_file.resolve():
                return None
            detail = f"module origin is {resolved_origin}, expected {module_file.resolve()}"
        else:
            detail = "find_spec returned no module origin"
    file_detail = "present" if module_file.is_file() else "missing"
    return (
        f"{PURDUE_PACKAGE_MODULE} is not the installed external package "
        f"({detail}; module file {file_detail}: {module_file}). Install it with "
        f"/home/pacquadr/IsaacLab/isaaclab.sh -p -m pip install -e "
        f"/home/pacquadr/Desktop/Alex."
    )


def _check_assets() -> list[str]:
    from ihmc_alex_isaaclab._paths import REPOSITORY_ROOT as alex_root
    from ihmc_alex_isaaclab.sensors.zed_x_mini_dependency import resolve_zed_isaac_sim_root

    assets = (
        (
            "Purdue WSG URDF",
            alex_root
            / "assets/robots/alex_purdue/urdf/baseline/alex_purdue_wsg32_umi_v1_full_convex.urdf",
        ),
        ("Alex003 measurements", alex_root / "measurements.yaml"),
        (
            "Pedestal URDF",
            alex_root
            / "assets/platforms/purdue_alex003_pedestal/urdf/purdue_alex003_pedestal.urdf",
        ),
        ("ZED Wide", resolve_zed_isaac_sim_root().usd_path),
    )
    for name, path in assets:
        ok = path.exists()
        flag = "ok " if ok else "ERR"
        print(f"  [{flag}] {name}: {path}")

    return [f"Missing {name}: {path}" for name, path in assets if not path.exists()]


def main() -> int:
    print("== AlexDoor-XAS environment check ==")
    print(f"python      : {platform.python_version()}  ({sys.executable})")

    versions = {name: _pkg_version(name) for name in ("isaacsim", *REQUIRED_PACKAGES, "diffusers")}
    for name, ver in versions.items():
        print(f"{name:<12}: {ver}")
    print("diffusers is optional; required only for Diffusion policy components.")
    print(f"isaacsim dir: {OFFICIAL_ISAAC_SIM_ROOT}")
    print(f"isaaclab dir: {OFFICIAL_ISAAC_LAB_ROOT}")

    import_failures = []
    for package, module in PYTHON_PACKAGES.items():
        try:
            import_module(module)
        except Exception as error:
            import_failures.append(f"{package}: {type(error).__name__}: {error}")

    cuda_failure = None
    try:
        import torch

        if torch.cuda.is_available():
            print(f"cuda        : available ({torch.cuda.get_device_name(0)})")
        else:
            print("cuda        : NOT available")
            cuda_failure = _cuda_failure(False)
    except Exception as error:  # noqa: BLE001
        print(f"cuda        : could not probe ({error.__class__.__name__}: {error})")
        cuda_failure = _cuda_failure(False, error)

    print("-- install paths --")
    missing_paths = []
    for name, path in (
        ("official Isaac Sim", OFFICIAL_ISAAC_SIM_ROOT),
        ("official Isaac Lab", OFFICIAL_ISAAC_LAB_ROOT),
    ):
        ok = path.exists()
        print(f"  [{'ok ' if ok else 'ERR'}] {name}: {path}")
        if not ok:
            missing_paths.append(name)

    print("-- provenance --")
    provenance_failures, provenance_warnings = _check_provenance()
    purdue_module_failure = _purdue_module_failure()
    if purdue_module_failure is None:
        print(f"  [ok ] {PURDUE_PACKAGE_MODULE}")
    else:
        print(f"  [ERR] {PURDUE_PACKAGE_MODULE}")
        provenance_failures.append(purdue_module_failure)

    print("-- assets --")
    missing_pkgs = [name for name in REQUIRED_PACKAGES if versions[name] == "MISSING"]
    if SHARED_RELEASE:
        # Shared releases supply the external Alex source and the no-FFmpeg OpenCV wheel.
        if purdue_module_failure is None and "ihmc-alex-isaaclab" in missing_pkgs:
            missing_pkgs.remove("ihmc-alex-isaaclab")
        if (
            "opencv-python-headless" in missing_pkgs
            and _pkg_version("opencv-python-headless-noffmpeg") != "MISSING"
        ):
            missing_pkgs.remove("opencv-python-headless")
    asset_failures = []
    if purdue_module_failure is None:
        try:
            asset_failures = _check_assets()
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            asset_failures.append(f"{type(error).__name__}: {error}")
    else:
        print("  Skipped: external Alex package unavailable or from the wrong checkout")

    print("-- result --")
    if missing_pkgs:
        print(f"MISSING packages: {missing_pkgs}")
    if versions["isaacsim"] == "MISSING":
        print(
            "NOTE: isaacsim package metadata absent; "
            "the install-path and VERSION-file checks verify the sim instead."
        )
    if missing_paths:
        print(f"MISSING install paths: {missing_paths}")
    for failure in import_failures:
        print(f"IMPORT FAIL: {failure}")
    for failure in asset_failures:
        print(f"ASSET FAIL: {failure}")
    if cuda_failure is not None:
        print(f"CUDA FAIL: {cuda_failure}")
    for warning in provenance_warnings:
        print(f"WARN: {warning}")
    for failure in provenance_failures:
        print(f"PROVENANCE FAIL: {failure}")
    if (
        cuda_failure
        or missing_pkgs
        or missing_paths
        or import_failures
        or asset_failures
        or provenance_failures
    ):
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
