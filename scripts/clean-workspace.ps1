param(
    [switch]$IncludeGitCaches
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    $lockFile = Join-Path $projectRoot ".git\index.lock"
    if (Test-Path $lockFile) {
        Remove-Item -LiteralPath $lockFile -Force
        Write-Output "removed: .git/index.lock"
    }

    $paths = @(
        ".pytest-tmp",
        ".pytest_cache",
        ".pytest-local",
        "pytest_temp_local_01",
        "tmpm92u36xx"
    )
    $paths += @(Get-ChildItem -Force -Directory -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -like "manual-test-*" -or
        $_.Name -like "pytest-cache-files-*" -or
        $_.Name -like "pytest_temp_local_*" -or
        $_.Name -like "tmp*"
    } | ForEach-Object { $_.FullName })

    foreach ($target in $paths | Select-Object -Unique) {
        if (-not $target -or -not (Test-Path $target)) { continue }
        try {
            Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction Stop
            Write-Output ("removed: " + $target)
        }
        catch {
            Write-Output ("failed: " + $target + " :: " + $_.Exception.Message)
        }
    }

    Get-ChildItem -Path $projectRoot -Recurse -Directory -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notlike (Join-Path $projectRoot ".venv*") } |
        Where-Object { $_.Name -eq "__pycache__" } |
        ForEach-Object {
            try {
                Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction Stop
                Write-Output ("removed: " + $_.FullName)
            }
            catch {
                Write-Output ("failed: " + $_.FullName + " :: " + $_.Exception.Message)
            }
        }

    if ($IncludeGitCaches) {
        Get-ChildItem -Path $projectRoot -Recurse -Force -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -notlike (Join-Path $projectRoot ".venv*") } |
            Where-Object { $_.Extension -in ".pyc", ".pyo" } |
            ForEach-Object {
                try {
                    Remove-Item -LiteralPath $_.FullName -Force -ErrorAction Stop
                    Write-Output ("removed: " + $_.FullName)
                }
                catch {
                    Write-Output ("failed: " + $_.FullName + " :: " + $_.Exception.Message)
                }
            }
    }
}
finally {
    Pop-Location
}
