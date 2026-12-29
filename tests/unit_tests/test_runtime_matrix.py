from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement
import pytest

from installer.runtime_matrix import (
    constraints_filename,
    expected_python_version,
    normalize_python_version,
    resolve_runtime_spec,
    resolve_torch_install,
    torch_index_url,
)

_RUNTIME_DEPENDENCY_NAMES = {
    "numpy",
    "pillow",
    "opencv-python-headless",
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "peft",
    "urllib3",
    "certifi",
    "filelock",
    "setuptools",
}


def _dependency_name(requirement: str) -> str:
    match = re.match(r"^[A-Za-z0-9_.-]+", requirement.strip())
    assert match is not None, f"Could not parse dependency requirement: {requirement!r}"
    return match.group(0).lower()


def test_expected_python_version_switches_at_blender_51() -> None:
    assert expected_python_version((4, 2, 0)) == (3, 11)
    assert expected_python_version((5, 0, 9)) == (3, 11)
    assert expected_python_version((5, 1, 0)) == (3, 13)
    assert expected_python_version((5, 2, 0)) == (3, 13)


def test_constraints_filename_matches_supported_python_series() -> None:
    assert constraints_filename((3, 11)) == "runtime-py311.txt"
    assert constraints_filename((3, 13)) == "runtime-py313.txt"


def test_normalize_python_version_rejects_unsupported_versions() -> None:
    with pytest.raises(ValueError, match="Unsupported Python version"):
        normalize_python_version((3, 12))


def test_runtime_spec_rejects_blender_python_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"Unsupported Blender/Python combination: Blender 5\.0\.0 "
            r"requires Python 3\.11, got 3\.13\."
        ),
    ):
        resolve_runtime_spec(blender_version=(5, 0, 0), python_version=(3, 13))


def test_runtime_spec_for_blender_50_uses_numpy_1_constraints() -> None:
    spec = resolve_runtime_spec(blender_version=(5, 0, 0), python_version=(3, 11))

    assert spec.python_tag == "py311"
    assert spec.constraints_path.name == "runtime-py311.txt"
    assert "numpy>=1.26,<2.0" in spec.runtime_requirements
    assert "numpy>=2,<3" not in spec.runtime_requirements


def test_runtime_spec_for_blender_51_uses_numpy_2_constraints() -> None:
    spec = resolve_runtime_spec(blender_version=(5, 1, 0), python_version=(3, 13))

    assert spec.python_tag == "py313"
    assert spec.constraints_path.name == "runtime-py313.txt"
    assert "numpy>=2.3,<2.4" in spec.runtime_requirements
    assert "numpy>=1.26,<2.0" not in spec.runtime_requirements


def test_runtime_spec_for_blender_52_uses_python_313_constraints() -> None:
    spec = resolve_runtime_spec(blender_version=(5, 2, 0), python_version=(3, 13))

    assert spec.python_tag == "py313"
    assert spec.constraints_path.name == "runtime-py313.txt"
    assert "numpy>=2.3,<2.4" in spec.runtime_requirements


def test_runtime_constraints_files_exist() -> None:
    spec_311 = resolve_runtime_spec(blender_version=(4, 2, 0), python_version=(3, 11))
    spec_313 = resolve_runtime_spec(blender_version=(5, 1, 0), python_version=(3, 13))

    assert spec_311.constraints_path.is_file()
    assert spec_313.constraints_path.is_file()
    assert spec_311.constraints_path.parent == spec_313.constraints_path.parent


_PY311_LANE = ((5, 0, 0), (3, 11))
_PY313_LANE = ((5, 2, 0), (3, 13))


def _runtime_requirements_by_name(
    blender_version: tuple[int, int, int],
    python_version: tuple[int, int],
) -> dict[str, Requirement]:
    spec = resolve_runtime_spec(
        blender_version=blender_version,
        python_version=python_version,
    )
    return {
        requirement.name.lower(): requirement
        for text in spec.runtime_requirements
        for requirement in [Requirement(text)]
    }


@pytest.mark.parametrize(
    ("lane", "package", "vulnerable", "patched"),
    [
        (lane, *versions)
        for lane in (_PY311_LANE, _PY313_LANE)
        for versions in (
            ("pillow", "12.3.0", "13.0.0"),
            ("certifi", "2026.6.17", "2026.10.19"),
            ("filelock", "4.2.12", "4.3.0"),
            ("transformers", "5.24.1", "5.25.0"),
        )
    ]
    + [(_PY313_LANE, "setuptools", "84.0.0", "84.1.0")],
)
def test_runtime_requirements_exclude_vulnerable_dependency_versions(
    lane: tuple[tuple[int, int, int], tuple[int, int]],
    package: str,
    vulnerable: str,
    patched: str,
) -> None:
    requirements = _runtime_requirements_by_name(*lane)

    assert vulnerable not in requirements[package].specifier
    assert patched in requirements[package].specifier


@pytest.mark.parametrize(
    ("lane", "package", "incompatible", "compatible"),
    [
        (lane, *versions)
        for lane in (_PY311_LANE, _PY313_LANE)
        for versions in (
            # transformers>=5.25.0 requires huggingface-hub>=2.4.0, which
            # diffusers only accepts starting at 0.42.0.
            ("diffusers", "0.41.0", "0.42.0"),
            # transformers>=5.25.0 enforces MIN_PEFT_VERSION = "0.22.0".
            ("peft", "0.21.0", "0.22.0"),
        )
    ],
)
def test_runtime_requirements_enforce_transformers_compatibility_floors(
    lane: tuple[tuple[int, int, int], tuple[int, int]],
    package: str,
    incompatible: str,
    compatible: str,
) -> None:
    requirements = _runtime_requirements_by_name(*lane)

    assert incompatible not in requirements[package].specifier
    assert compatible in requirements[package].specifier


def test_py311_runtime_does_not_add_setuptools() -> None:
    # torch only depends on setuptools for Python 3.12+. Installing it into the
    # Python 3.11 target would also activate its distutils .pth hook in Blender.
    assert "setuptools" not in _runtime_requirements_by_name(*_PY311_LANE)


def test_resolve_torch_install_pins_windows_blender_50() -> None:
    channel, requirement, note = resolve_torch_install(
        "cu130",
        platform="win32",
        blender_version=(5, 0, 0),
    )

    assert channel == "cu129"
    assert requirement == "torch==2.8.0+cu129"
    assert "Pinned PyTorch to 2.8.0" in note


def test_resolve_torch_install_pins_blender_52_cpu() -> None:
    channel, requirement, note = resolve_torch_install(
        "cpu",
        platform="win32",
        blender_version=(5, 2, 0),
    )

    assert channel == "cpu"
    assert requirement == "torch==2.14.1+cpu"
    assert "verified 2.14.1 cpu baseline" in note


def test_resolve_torch_install_pins_blender_52_cu130() -> None:
    channel, requirement, note = resolve_torch_install(
        "cu130",
        platform="win32",
        blender_version=(5, 2, 0),
    )

    assert channel == "cu130"
    assert requirement == "torch==2.14.1+cu130"
    assert "verified 2.14.1 cu130 baseline" in note


def test_resolve_torch_install_pins_older_cuda_channel_without_pypi_fallback() -> None:
    channel, requirement, note = resolve_torch_install(
        "cu128",
        platform="win32",
        blender_version=(5, 2, 0),
    )

    assert channel == "cu128"
    assert requirement == "torch==2.9.1+cu128"
    assert "backend-correct wheel selection" in note


def test_resolve_torch_install_pins_rocm_without_pypi_fallback() -> None:
    channel, requirement, note = resolve_torch_install(
        "rocm6.3",
        platform="linux",
        blender_version=(5, 2, 0),
    )

    assert channel == "rocm6.3"
    assert requirement == "torch==2.9.0+rocm6.3"
    assert "backend-correct wheel selection" in note


def test_torch_index_url_maps_expected_channels() -> None:
    assert torch_index_url("cpu") == (
        "https://download.pytorch.org/whl/cpu",
        "PyTorch CPU",
    )
    assert torch_index_url("cu130") == (
        "https://download.pytorch.org/whl/cu130",
        "PyTorch CU130",
    )
    assert torch_index_url("rocm6.3") == (
        "https://download.pytorch.org/whl/rocm6.3",
        "PyTorch ROCm 6.3",
    )


def test_runtime_constraints_match_pyproject_dependency_policy() -> None:
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]

    expected_by_lane: dict[tuple[int, int], set[str]] = {
        (3, 11): set(),
        (3, 13): set(),
    }

    for dependency in dependencies:
        requirement, _, marker = dependency.partition(";")
        dependency_name = _dependency_name(requirement)
        if dependency_name not in _RUNTIME_DEPENDENCY_NAMES:
            continue

        cleaned_requirement = requirement.strip()
        cleaned_marker = marker.strip()
        if not cleaned_marker:
            expected_by_lane[(3, 11)].add(cleaned_requirement)
            expected_by_lane[(3, 13)].add(cleaned_requirement)
            continue

        if cleaned_marker == "python_version < '3.13'":
            expected_by_lane[(3, 11)].add(cleaned_requirement)
            continue

        if cleaned_marker == "python_version >= '3.13'":
            expected_by_lane[(3, 13)].add(cleaned_requirement)
            continue

        pytest.fail(
            "Unexpected runtime dependency marker in pyproject.toml: "
            f"{cleaned_marker!r} for {cleaned_requirement!r}"
        )

    spec_311 = resolve_runtime_spec(blender_version=(5, 0, 0), python_version=(3, 11))
    spec_313 = resolve_runtime_spec(blender_version=(5, 1, 0), python_version=(3, 13))

    assert set(spec_311.runtime_requirements) == expected_by_lane[(3, 11)]
    assert set(spec_313.runtime_requirements) == expected_by_lane[(3, 13)]
