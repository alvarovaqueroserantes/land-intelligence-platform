param(
    [ValidateSet("check", "winget", "manual")]
    [string]$Mode = "check",
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\\..")).Path,
    [string]$InstallRoot = ""
)

$ErrorActionPreference = "Stop"

function Read-DotEnvValue {
    param(
        [string]$Root,
        [string]$Key
    )

    $envPath = Join-Path $Root ".env"
    if (-not (Test-Path $envPath)) {
        return $null
    }

    $pattern = '^\s*' + [regex]::Escape($Key) + '\s*=\s*"?(.+?)"?\s*$'
    foreach ($line in Get-Content $envPath -ErrorAction SilentlyContinue) {
        $match = [regex]::Match($line, $pattern)
        if ($match.Success) {
            return $match.Groups[1].Value
        }
    }
    return $null
}

function Resolve-PopplerCandidate {
    param([string]$Root)

    $dotenvPoppler = Read-DotEnvValue -Root $Root -Key "REOS_POPPLER_PATH"
    $dotenvGeneric = Read-DotEnvValue -Root $Root -Key "POPPLER_PATH"

    $candidates = @(
        $dotenvPoppler,
        $dotenvGeneric,
        $env:REOS_POPPLER_PATH,
        $env:POPPLER_PATH,
        (Join-Path $Root "tools\\poppler\\Library\\bin"),
        (Join-Path $Root "tools\\poppler\\bin"),
        "C:\\Program Files\\poppler\\Library\\bin",
        "C:\\Program Files\\poppler\\bin",
        "C:\\poppler\\Library\\bin",
        "C:\\poppler\\bin"
    ) | Where-Object { $_ }

    foreach ($candidate in $candidates) {
        if (Test-Path (Join-Path $candidate "pdftoppm.exe")) {
            return (Resolve-Path $candidate).Path
        }
    }

    $wingetPackagesRoot = Join-Path $env:LOCALAPPDATA "Microsoft\\WinGet\\Packages"
    if (Test-Path $wingetPackagesRoot) {
        $wingetBinary = Get-ChildItem $wingetPackagesRoot -Recurse -Filter "pdftoppm.exe" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($wingetBinary) {
            return $wingetBinary.Directory.FullName
        }
    }

    $resolvedCommand = Get-Command pdftoppm -ErrorAction SilentlyContinue
    if ($resolvedCommand -and $resolvedCommand.Source) {
        $commandPath = $resolvedCommand.Source
        if (Test-Path $commandPath) {
            return (Split-Path -Parent $commandPath)
        }
    }

    return $null
}

function Write-EnvHint {
    param([string]$ResolvedPath)

    $portablePath = $ResolvedPath -replace "\\", "/"
    Write-Host ""
    Write-Host "Add this to your .env or machine environment:" -ForegroundColor Cyan
    Write-Host "REOS_POPPLER_PATH=""$portablePath""" -ForegroundColor Yellow
    Write-Host ""
}

$resolved = Resolve-PopplerCandidate -Root $RepoRoot

if ($Mode -eq "check") {
    if ($resolved) {
        Write-Host "Poppler ready: $resolved" -ForegroundColor Green
        Write-EnvHint -ResolvedPath $resolved
        exit 0
    }

    Write-Host "Poppler not detected." -ForegroundColor Yellow
    Write-Host "Options:" -ForegroundColor Cyan
    Write-Host "1. winget install --id oschwartz10612.Poppler -e"
    Write-Host "2. unpack a Poppler zip into .\\tools\\poppler"
    Write-Host "3. set REOS_POPPLER_PATH to the folder containing pdftoppm.exe"
    exit 1
}

if ($Mode -eq "winget") {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "winget is not available on this machine."
    }

    Write-Host "Installing Poppler via winget..." -ForegroundColor Cyan
    & winget install --id oschwartz10612.Poppler -e --accept-package-agreements --accept-source-agreements

    $resolved = Resolve-PopplerCandidate -Root $RepoRoot
    if (-not $resolved) {
        Write-Host "winget install completed, but Poppler was not auto-detected yet." -ForegroundColor Yellow
        Write-Host "On some Windows machines the package is registered but the executable alias is not usable yet." -ForegroundColor Yellow
        Write-Host "Recommended fallback: use the portable repo-local setup." -ForegroundColor Cyan
        Write-Host "Run:" -ForegroundColor Cyan
        Write-Host "pwsh -File .\\ops\\windows\\install-poppler.ps1 -Mode manual"
        Write-Host ""
        Write-Host "If you want to retry shell discovery first, open a new terminal and run:" -ForegroundColor Cyan
        Write-Host "pwsh -File .\\ops\\windows\\install-poppler.ps1 -Mode check"
        exit 1
    }

    Write-Host "Poppler installed successfully: $resolved" -ForegroundColor Green
    Write-EnvHint -ResolvedPath $resolved
    exit 0
}

if ($Mode -eq "manual") {
    $target = if ($InstallRoot) { $InstallRoot } else { Join-Path $RepoRoot "tools\\poppler" }
    Write-Host "Manual portable setup:" -ForegroundColor Cyan
    Write-Host "1. Download a Windows Poppler build, e.g. from:"
    Write-Host "   https://github.com/oschwartz10612/poppler-windows/releases"
    Write-Host "2. Extract it into:"
    Write-Host "   $target"
    Write-Host "3. Ensure pdftoppm.exe ends up in one of these folders:"
    Write-Host "   $target\\Library\\bin"
    Write-Host "   $target\\bin"
    Write-Host "4. Add to .env:"
    $portableTarget = ($target -replace "\\", "/") + "/Library/bin"
    Write-Host "   REOS_POPPLER_PATH=""$portableTarget"""
    exit 0
}
