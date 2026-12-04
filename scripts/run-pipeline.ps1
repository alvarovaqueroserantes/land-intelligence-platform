param(
    [switch]$SkipMachinePrep,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PipelineArgs
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$machinePrep = Join-Path $projectRoot "ops\windows\prepare-machine.ps1"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python"
}

Push-Location $projectRoot
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $showingHelp = $PipelineArgs -contains "--help" -or $PipelineArgs -contains "-h"
    if (-not $SkipMachinePrep -and -not $showingHelp -and (Test-Path $machinePrep)) {
        & $machinePrep -ApplyDefaults -NonInteractive
    }
    & $python -m src.pipeline_orchestrator @PipelineArgs
}
finally {
    Pop-Location
}
