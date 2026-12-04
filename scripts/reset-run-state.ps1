param(
    [string]$ScenarioSlug = "region_a_countryc_macro_region"
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$runsPath = Join-Path $projectRoot ("data\scenarios\" + $ScenarioSlug + "\runs")
$manifestPath = Join-Path $projectRoot ("data\scenarios\" + $ScenarioSlug + "\city_manifest.json")
$cacheTargets = @(
    (Join-Path $projectRoot "cache\raw_topology"),
    (Join-Path $projectRoot "cache\metric_projection"),
    (Join-Path $projectRoot "cache\poi_registry")
)

function Remove-ChildrenSafely {
    param(
        [Parameter(Mandatory = $true)]
        [string]$TargetPath
    )

    if (-not (Test-Path -LiteralPath $TargetPath)) {
        return
    }

    $resolved = (Resolve-Path -LiteralPath $TargetPath).Path
    if (-not $resolved.StartsWith($projectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to delete path outside project root: $resolved"
    }

    Get-ChildItem -LiteralPath $resolved -Force | ForEach-Object {
        Remove-Item -LiteralPath $_.FullName -Recurse -Force
        Write-Output ("removed: " + $_.FullName)
    }
}

if (Test-Path -LiteralPath $runsPath) {
    Remove-ChildrenSafely -TargetPath $runsPath
} else {
    New-Item -ItemType Directory -Path $runsPath -Force | Out-Null
}

foreach ($cacheTarget in $cacheTargets) {
    if (-not (Test-Path -LiteralPath $cacheTarget)) {
        New-Item -ItemType Directory -Path $cacheTarget -Force | Out-Null
        continue
    }
    Remove-ChildrenSafely -TargetPath $cacheTarget
}

if (Test-Path -LiteralPath $manifestPath) {
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $manifest.active_run_ref = $null
    $manifest.latest_successful_run_ref = $null
    $manifest.active_runs = @()
    $manifest.available_runs = @()
    $manifest.updated_at = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $manifest | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    Write-Output ("reset manifest: " + $manifestPath)
}

Write-Output ("preserved: " + (Join-Path $projectRoot "cache\faiss_index"))
