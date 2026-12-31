<#
.SYNOPSIS
    Launches a Football-Analytics terminal with the uv environment ready.
.DESCRIPTION
    Finds or installs uv, syncs the frozen virtual environment on first run,
    adds .venv\Scripts to PATH for the current session, and prints quick commands.
    Windows PowerShell 5.1+ compatible.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'

$appDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $appDir

function Resolve-UvPath {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) {
        return $cmd.Source
    }

    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates += (Join-Path -Path $env:USERPROFILE -ChildPath '.local\bin\uv.exe')
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates += (Join-Path -Path $env:LOCALAPPDATA -ChildPath 'Microsoft\WinGet\Links\uv.exe')
    }

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $binDir = Split-Path -Parent $candidate
            if ($env:PATH -notlike "*$binDir*") {
                $env:PATH = "$binDir;$env:PATH"
            }
            return $candidate
        }
    }
    return $null
}

$uvCmd = Resolve-UvPath
if (-not $uvCmd) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host 'uv not found. Installing uv via winget...' -ForegroundColor Yellow
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & winget install --id astral-sh.uv -e --source winget --accept-package-agreements --accept-source-agreements
            $wingetExit = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $prevEap
        }
        if ($wingetExit -ne 0) {
            Write-Host "winget exited with code $wingetExit." -ForegroundColor Yellow
        }
        $uvCmd = Resolve-UvPath
    }
}

if (-not $uvCmd) {
    Write-Host ''
    Write-Host 'Could not find uv on this machine.' -ForegroundColor Red
    Write-Host 'Install uv from: https://docs.astral.sh/uv/getting-started/installation/'
    Write-Host 'Then reopen Football-Analytics Terminal from the Start Menu.'
    return
}

$venvDir = Join-Path -Path $appDir -ChildPath '.venv'
if (-not (Test-Path -LiteralPath $venvDir -PathType Container)) {
    Write-Host 'Setting up Football-Analytics environment with uv (first run only)...' -ForegroundColor Cyan
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $uvCmd sync --frozen
        $syncExit = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevEap
    }
    if ($syncExit -ne 0) {
        Write-Host ''
        Write-Host "uv sync failed with exit code $syncExit." -ForegroundColor Red
        Write-Host 'Check your internet connection and reopen Football-Analytics Terminal.'
        return
    }
}

$scriptsDir = Join-Path -Path $venvDir -ChildPath 'Scripts'
if (Test-Path -LiteralPath $scriptsDir -PathType Container) {
    $env:PATH = "$scriptsDir;$env:PATH"
}

Write-Host ''
Write-Host 'Football-Analytics Terminal ready.' -ForegroundColor Green
Write-Host "Working directory: $appDir"
Write-Host ''
Write-Host 'Quick commands:'
Write-Host '  fma --help'
Write-Host '  fma analyze tests/fixtures/sample_match_events.json'
Write-Host '  fma report tests/fixtures/sample_match_events.json --out outputs/match_dossier.html'
Write-Host ''
