param(
    [switch]$ApplyDefaults,
    [switch]$AuditOnly,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-PerformanceSchemeCandidate {
    $rawOutput = powercfg /L 2>$null
    if (-not $rawOutput) {
        return $null
    }

    $candidates = foreach ($line in $rawOutput) {
        if ($line -match 'Power Scheme GUID:\s+([A-Fa-f0-9\-]+)\s+\((.+?)\)') {
            $name = $matches[2].Trim()
            $priority = switch -Regex ($name.ToLowerInvariant()) {
                'ultimate performance' { 4; break }
                'high performance' { 3; break }
                'best performance' { 2; break }
                'performance' { 1; break }
                default { 0; break }
            }

            [pscustomobject]@{
                Guid = $matches[1]
                Name = $name
                Priority = $priority
            }
        }
    }

    return $candidates |
        Where-Object { $_.Priority -gt 0 } |
        Sort-Object Priority -Descending |
        Select-Object -First 1
}

function Get-PageFileState {
    try {
        $computerSystem = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
        $usage = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction SilentlyContinue)
        $allocatedMb = ($usage | Measure-Object -Property AllocatedBaseSize -Sum).Sum
        if (-not $allocatedMb) {
            $allocatedMb = 0
        }
    }
    catch {
        return [pscustomobject]@{
            AutomaticManaged = $null
            AllocatedGb = $null
            Ready = $false
            Accessible = $false
        }
    }

    [pscustomobject]@{
        AutomaticManaged = [bool]$computerSystem.AutomaticManagedPagefile
        AllocatedGb = [math]::Round(($allocatedMb / 1024), 2)
        Ready = ([bool]$computerSystem.AutomaticManagedPagefile) -or (($allocatedMb / 1024) -ge 32)
        Accessible = $true
    }
}

function Get-DefenderState {
    $repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $targets = @(
        (Join-Path $repoRoot "data"),
        (Join-Path $repoRoot "cache"),
        (Join-Path $repoRoot ".venv")
    )

    try {
        $existing = @((Get-MpPreference).ExclusionPath)
    }
    catch {
        $existing = @()
    }

    $normalizedExisting = @{}
    foreach ($path in $existing) {
        $normalizedExisting[$path.ToLowerInvariant()] = $true
    }

    $missing = @()
    foreach ($target in $targets) {
        if (-not (Test-Path $target)) {
            continue
        }
        if (-not $normalizedExisting.ContainsKey($target.ToLowerInvariant())) {
            $missing += $target
        }
    }

    [pscustomobject]@{
        Targets = $targets
        Missing = $missing
        Ready = ($missing.Count -eq 0)
    }
}

function Set-BestPowerScheme {
    $candidate = Get-PerformanceSchemeCandidate
    if ($null -eq $candidate) {
        Write-Warning "No High/Ultimate performance power scheme was found."
        return $false
    }

    powercfg /SETACTIVE $candidate.Guid | Out-Null
    Write-Host ("Power scheme set to: {0}" -f $candidate.Name)
    return $true
}

function Enable-RecommendedDefaults {
    $isAdmin = Test-IsAdmin

    Write-Host "Applying recommended machine defaults..."
    [void](Set-BestPowerScheme)

    $pageFileState = Get-PageFileState
    if (-not $pageFileState.Accessible) {
        Write-Warning "Page-file state could not be queried in this session."
    }
    elseif (-not $pageFileState.Ready) {
        if ($isAdmin) {
            & (Join-Path $PSScriptRoot "set-pagefile-systemmanaged.ps1")
        }
        else {
            Write-Warning "Page file is below target and cannot be changed without administrator rights."
        }
    }
    else {
        Write-Host ("Page file already ready (automatic={0}, allocated={1} GB)." -f $pageFileState.AutomaticManaged, $pageFileState.AllocatedGb)
    }

    $defenderState = Get-DefenderState
    if (-not $defenderState.Ready) {
        if ($isAdmin) {
            & (Join-Path $PSScriptRoot "add-defender-exclusions.ps1")
        }
        else {
            Write-Warning "Defender exclusions are missing and cannot be added without administrator rights."
        }
    }
    else {
        Write-Host "Defender exclusions already cover data, cache, and .venv."
    }

    Write-Host ""
    Write-Host "OEM-only reminder:"
    Write-Host "- Enable OEM performance/turbo cooling mode."
    Write-Host "- Prefer discrete GPU / MUX mode when available."
    Write-Host "- Run on AC power."
}

Write-Host "WTB machine preparation"
Write-Host ""
& (Join-Path $PSScriptRoot "audit-machine.ps1")

if ($AuditOnly) {
    return
}

if ($ApplyDefaults -or -not $PSBoundParameters.ContainsKey("ApplyDefaults")) {
    Write-Host ""
    Enable-RecommendedDefaults
}
