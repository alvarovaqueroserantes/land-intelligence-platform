param(
    [switch]$IncludeCaches
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot

$pathsToRemove = @(
    (Join-Path $projectRoot "data\scenarios"),
    (Join-Path $projectRoot "data\01_raw"),
    (Join-Path $projectRoot "data\02_interim"),
    (Join-Path $projectRoot "data\03_processed"),
    (Join-Path $projectRoot "data\legacy_city_manifest.json"),
    (Join-Path $projectRoot "logs\legacy")
)

if ($IncludeCaches) {
    $pathsToRemove += @(
        (Join-Path $projectRoot "cache\raw_topology"),
        (Join-Path $projectRoot "cache\metric_projection"),
        (Join-Path $projectRoot "cache\poi_registry"),
        (Join-Path $projectRoot "cache\osmnx"),
        (Join-Path $projectRoot "cache\pytest"),
        (Join-Path $projectRoot "cache\test-manual")
    )
}

foreach ($target in $pathsToRemove) {
    if (-not (Test-Path -LiteralPath $target)) {
        continue
    }

    try {
        $resolved = (Resolve-Path -LiteralPath $target).Path
        if (-not $resolved.StartsWith($projectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to delete path outside project root: $resolved"
        }

        Remove-Item -LiteralPath $resolved -Recurse -Force
        Write-Output ("removed: " + $resolved)
    }
    catch {
        Write-Output ("failed: " + $target + " :: " + $_.Exception.Message)
    }
}

foreach ($directory in @("data\scenarios", "data\01_raw", "data\02_interim", "data\03_processed")) {
    $fullPath = Join-Path $projectRoot $directory
    if (-not (Test-Path -LiteralPath $fullPath)) {
        New-Item -ItemType Directory -Path $fullPath -Force | Out-Null
    }
}
