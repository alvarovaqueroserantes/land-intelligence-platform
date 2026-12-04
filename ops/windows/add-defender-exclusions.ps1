$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$targets = @(
    (Join-Path $repoRoot "data"),
    (Join-Path $repoRoot "cache"),
    (Join-Path $repoRoot ".venv")
)

foreach ($target in $targets) {
    if (Test-Path $target) {
        Add-MpPreference -ExclusionPath $target
        Write-Host "Added Defender exclusion: $target"
    }
}
