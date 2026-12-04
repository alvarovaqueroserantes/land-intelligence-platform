param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$TestArgs
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python"
}

Push-Location $projectRoot
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot "cache\pytest-temp") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot "cache\pytest-state") | Out-Null
    $baseTemp = Join-Path $projectRoot ("cache\pytest-temp\" + [guid]::NewGuid().ToString("N"))
    & $python -m pytest "--basetemp=$baseTemp" @TestArgs
}
finally {
    Pop-Location
}
