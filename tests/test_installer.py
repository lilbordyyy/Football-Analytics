"""Tests for the Windows installer script and PowerShell launcher."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LAUNCH_SCRIPT = REPO_ROOT / "installer" / "launch.ps1"
ISS_SCRIPT = REPO_ROOT / "installer" / "football-analytics.iss"


def test_installer_files_and_static_guards() -> None:
    """Verify bundled installer sources exist and launch.ps1 avoids wildcard PATH checks."""
    launch_text = LAUNCH_SCRIPT.read_text(encoding="utf-8")
    iss_text = ISS_SCRIPT.read_text(encoding="utf-8")

    assert "-notlike" not in launch_text
    assert "ArchitecturesAllowed=x64compatible" in iss_text
    assert "ArchitecturesInstallIn64BitMode=x64compatible" in iss_text

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest tests/test_installer.py" in ci_text
    assert "APP_VERSION: ${{ steps.meta.outputs.version }}" in ci_text
    assert "$version = '${{ steps.meta.outputs.version }}'" not in ci_text
    assert "$version = $env:APP_VERSION" in ci_text

    for source_rel in re.findall(r'(?m)^Source:\s*"([^"]+)"', iss_text):
        cleaned = source_rel.replace("\\", "/")
        if cleaned.endswith("/*"):
            target = (ISS_SCRIPT.parent / cleaned[:-2]).resolve()
            assert target.is_dir(), f"Missing installer source dir: {source_rel}"
        else:
            target = (ISS_SCRIPT.parent / cleaned).resolve()
            assert target.is_file(), f"Missing installer source file: {source_rel}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 only")
def test_launcher_recovers_partial_venv_resyncs_on_upgrade_and_handles_brackets(
    tmp_path: Path,
) -> None:
    """Verify first-run failure recovery, offline steady-state, upgrade resync, and PATH safety."""
    ps_exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / (
        r"System32\WindowsPowerShell\v1.0\powershell.exe"
    )
    if not ps_exe.is_file():
        pytest.skip("Windows PowerShell 5.1 not available")

    app_dir = tmp_path / "app [v1]"
    (app_dir / "installer").mkdir(parents=True)
    shutil.copy2(LAUNCH_SCRIPT, app_dir / "installer" / "launch.ps1")
    (app_dir / "pyproject.toml").write_text('[project]\nversion = "1.0.2"\n', encoding="utf-8")
    (app_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (app_dir / ".python-version").write_text("3.12\n", encoding="utf-8")

    # Place fake uv.cmd in a bracketed bin dir on PATH to test literal PATH handling too.
    fake_bin = tmp_path / "uvbin [1]"
    fake_bin.mkdir()
    sync_log = tmp_path / "uv_calls.log"
    fake_uv = fake_bin / "uv.cmd"
    fake_uv.write_text(
        "@echo off\r\n"
        'echo %*>>"%FAKE_UV_LOG%"\r\n'
        'if not exist ".venv" mkdir ".venv"\r\n'
        'if "%FAKE_UV_FAIL%"=="1" exit /b 42\r\n'
        'if not exist ".venv\\Scripts" mkdir ".venv\\Scripts"\r\n'
        'echo fake>"%CD%\\.venv\\Scripts\\fma.exe"\r\n'
        "exit /b 0\r\n",
        encoding="utf-8",
    )

    def run_launcher(*, fail_uv: bool, extra_cmd: str = "") -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["FAKE_UV_LOG"] = str(sync_log)
        env["FAKE_UV_FAIL"] = "1" if fail_uv else "0"
        env["PATH"] = f"{fake_bin};{env.get('PATH', '')}"
        script_path = app_dir / "installer" / "launch.ps1"
        ps_body = f"& '{script_path}'"
        if extra_cmd:
            ps_body = f"{ps_body}; {extra_cmd}"
        return subprocess.run(
            [
                str(ps_exe),
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                ps_body,
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    # 1. Interrupted/failed first run leaves a partial .venv/ without fma.exe.
    first = run_launcher(fail_uv=True)
    assert first.returncode == 0, first.stderr
    assert "uv sync failed with exit code 42." in first.stdout
    assert "Football-Analytics Terminal ready." not in first.stdout
    assert (app_dir / ".venv").is_dir()
    assert not (app_dir / ".venv" / "Scripts" / "fma.exe").is_file()
    assert len(sync_log.read_text(encoding="utf-8").splitlines()) == 1

    # 2. Reopening recovers the broken .venv by re-running uv sync --frozen.
    second = run_launcher(
        fail_uv=False,
        extra_cmd="Write-Output ('PATH_CHECK=' + $env:PATH)",
    )
    assert second.returncode == 0, second.stderr
    assert "Football-Analytics Terminal ready." in second.stdout
    assert (app_dir / ".venv" / "Scripts" / "fma.exe").is_file()
    assert len(sync_log.read_text(encoding="utf-8").splitlines()) == 2
    expected_scripts = str(app_dir / ".venv" / "Scripts")
    assert expected_scripts in second.stdout

    # 3. Steady-state launch skips uv sync and does not duplicate .venv\Scripts on PATH.
    third = run_launcher(
        fail_uv=False,
        extra_cmd=(
            f"& '{app_dir / 'installer' / 'launch.ps1'}'; "
            "Write-Output ('COUNT=' + (($env:PATH -split ';' | "
            f"Where-Object {{ $_ -eq '{expected_scripts}' }}).Count))"
        ),
    )
    assert third.returncode == 0, third.stderr
    assert "Football-Analytics Terminal ready." in third.stdout
    assert len(sync_log.read_text(encoding="utf-8").splitlines()) == 2
    assert "COUNT=1" in third.stdout

    # 4. In-place upgrade modifying uv.lock triggers a fresh uv sync --frozen.
    (app_dir / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    fourth = run_launcher(fail_uv=False)
    assert fourth.returncode == 0, fourth.stderr
    assert "Football-Analytics Terminal ready." in fourth.stdout
    assert len(sync_log.read_text(encoding="utf-8").splitlines()) == 3

    # 5. Once synced, launcher starts cleanly offline even without uv on PATH.
    offline_env = os.environ.copy()
    offline_env["PATH"] = str(ps_exe.parent)
    offline_env["USERPROFILE"] = str(tmp_path / "empty [profile]")
    offline_env["LOCALAPPDATA"] = str(tmp_path / "empty [local]")
    fifth = subprocess.run(
        [
            str(ps_exe),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            f"& '{app_dir / 'installer' / 'launch.ps1'}'",
        ],
        capture_output=True,
        text=True,
        env=offline_env,
        check=False,
    )
    assert fifth.returncode == 0, fifth.stderr
    assert "Football-Analytics Terminal ready." in fifth.stdout
    assert len(sync_log.read_text(encoding="utf-8").splitlines()) == 3
