<#
.SYNOPSIS
    Launches a Football-Analytics terminal with the uv environment ready.
.DESCRIPTION
    Finds or installs uv when setup or upgrade is needed, syncs the frozen virtual
    environment and verifies fma.exe exists, adds .venv\Scripts to PATH for the
    current session, and prints quick commands.
    Windows PowerShell 5.1+ compatible.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'

$appDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $appDir

function Normalize-PathEntry {
    param([string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return ''
    }
    $trimmed = $Value.Trim()
    if ($trimmed -match '^[A-Za-z]:\\$') {
        return $trimmed
    }
    return $trimmed.TrimEnd('\')
}

function Add-PathEntryOnce {
    param([Parameter(Mandatory = $true)][string]$Directory)

    $normalized = Normalize-PathEntry -Value $Directory
    if ([string]::IsNullOrWhiteSpace($normalized)) {
        return
    }
    $entries = @()
    if (-not [string]::IsNullOrWhiteSpace($env:PATH)) {
        $entries = $env:PATH -split ';'
    }
    foreach ($entry in $entries) {
        if ((Normalize-PathEntry -Value $entry).Equals($normalized, [System.StringComparison]::OrdinalIgnoreCase)) {
            return
        }
    }
    if ([string]::IsNullOrWhiteSpace($env:PATH)) {
        $env:PATH = $Directory
    } else {
        $env:PATH = "$Directory;$env:PATH"
    }
}

function Find-UvInPathString {
    param([string]$PathValue)

    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        return $null
    }
    foreach ($rawDir in ($PathValue -split ';')) {
        $dir = Normalize-PathEntry -Value $rawDir
        if ([string]::IsNullOrWhiteSpace($dir)) {
            continue
        }
        $candidate = Join-Path -Path $dir -ChildPath 'uv.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            Add-PathEntryOnce -Directory $dir
            return $candidate
        }
    }
    return $null
}

function Resolve-UvPath {
    $cmd = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source) {
        return $cmd.Source
    }

    $candidates = [System.Collections.Generic.List[string]]::new()
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates.Add((Join-Path -Path $env:USERPROFILE -ChildPath '.local\bin\uv.exe'))
        $candidates.Add((Join-Path -Path $env:USERPROFILE -ChildPath '.cargo\bin\uv.exe'))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates.Add((Join-Path -Path $env:LOCALAPPDATA -ChildPath 'Microsoft\WinGet\Links\uv.exe'))
    }

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            Add-PathEntryOnce -Directory (Split-Path -Parent $candidate)
            return $candidate
        }
    }
    return $null
}

function Get-SyncFingerprint {
    param([Parameter(Mandatory = $true)][string]$RootDir)

    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $parts = [System.Collections.Generic.List[string]]::new()
        foreach ($name in @('pyproject.toml', 'uv.lock', '.python-version')) {
            $filePath = Join-Path -Path $RootDir -ChildPath $name
            if (Test-Path -LiteralPath $filePath -PathType Leaf) {
                $stream = [System.IO.File]::OpenRead($filePath)
                try {
                    $hashBytes = $sha256.ComputeHash($stream)
                } finally {
                    $stream.Dispose()
                }
                $hash = [System.BitConverter]::ToString($hashBytes).Replace('-', '')
                $parts.Add("${name}:${hash}")
            } else {
                $parts.Add("${name}:missing")
            }
        }
        return ($parts -join '|')
    } finally {
        $sha256.Dispose()
    }
}

$uvCmd = Resolve-UvPath

$venvDir = Join-Path -Path $appDir -ChildPath '.venv'
$scriptsDir = Join-Path -Path $venvDir -ChildPath 'Scripts'
$fmaExe = Join-Path -Path $scriptsDir -ChildPath 'fma.exe'
$stampPath = Join-Path -Path $venvDir -ChildPath '.fma-sync-state'
$expectedStamp = Get-SyncFingerprint -RootDir $appDir

$currentStamp = $null
if (Test-Path -LiteralPath $stampPath -PathType Leaf) {
    try {
        $currentStamp = ([System.IO.File]::ReadAllText($stampPath, [System.Text.Encoding]::UTF8)).Trim()
    }
    catch {
        $currentStamp = $null
    }
}

$needsSync = (-not (Test-Path -LiteralPath $fmaExe -PathType Leaf)) -or ($currentStamp -ne $expectedStamp)
if ($needsSync) {
    if (-not $uvCmd) {
        $winget = Get-Command winget -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($winget) {
            Write-Host 'uv not found. Installing uv via winget...' -ForegroundColor Yellow
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                & $winget.Source install --id astral-sh.uv -e --source winget --accept-package-agreements --accept-source-agreements
                $wingetExit = $LASTEXITCODE
            }
            finally {
                $ErrorActionPreference = $prevEap
            }
            if ($wingetExit -ne 0) {
                Write-Host "winget exited with code $wingetExit." -ForegroundColor Yellow
            }
            $uvCmd = Resolve-UvPath
            if (-not $uvCmd) {
                $uvCmd = Find-UvInPathString -PathValue ([System.Environment]::GetEnvironmentVariable('Path', 'User'))
            }
            if (-not $uvCmd) {
                $uvCmd = Find-UvInPathString -PathValue ([System.Environment]::GetEnvironmentVariable('Path', 'Machine'))
            }
        }
    }

    if (-not $uvCmd) {
        Write-Host ''
        Write-Host 'Could not find uv on this machine.' -ForegroundColor Red
        Write-Host 'Install uv from: https://docs.astral.sh/uv/getting-started/installation/'
        Write-Host 'Then reopen Football-Analytics Terminal from the Start Menu.'
        return
    }

    if (Test-Path -LiteralPath $venvDir -PathType Container) {
        Write-Host 'Updating Football-Analytics environment with uv...' -ForegroundColor Cyan
    } else {
        Write-Host 'Setting up Football-Analytics environment with uv (first run only)...' -ForegroundColor Cyan
    }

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

    if (-not (Test-Path -LiteralPath $fmaExe -PathType Leaf)) {
        Write-Host ''
        Write-Host "Expected CLI executable not found after sync: $fmaExe" -ForegroundColor Red
        Write-Host 'Reopen Football-Analytics Terminal to retry setup.'
        return
    }

    [System.IO.File]::WriteAllText($stampPath, $expectedStamp, [System.Text.UTF8Encoding]::new($false))
}

Add-PathEntryOnce -Directory $scriptsDir

Write-Host ''
Write-Host 'Football-Analytics Terminal ready.' -ForegroundColor Green
Write-Host "Working directory: $appDir"
Write-Host ''
Write-Host 'Quick commands:'
Write-Host '  fma --help'
Write-Host '  fma analyze tests/fixtures/sample_match_events.json'
Write-Host '  fma report tests/fixtures/sample_match_events.json --out outputs/match_dossier.html'
Write-Host ''
