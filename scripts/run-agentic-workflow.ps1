param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$UserPrompt,
    [switch]$AllowWebEnrichment,
    [string]$City,
    [string]$RunRef
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python"
}

$cliArgs = @("-m", "src.agentic_layer.graph.workflow")
if ($City) {
    $cliArgs += @("--city", $City)
}
if ($RunRef) {
    $cliArgs += @("--run-ref", $RunRef)
}
if ($AllowWebEnrichment) {
    $cliArgs += "--allow-web-enrichment"
}
$cliArgs += $UserPrompt

Push-Location $projectRoot
try {
    & $python @cliArgs
}
finally {
    Pop-Location
}
