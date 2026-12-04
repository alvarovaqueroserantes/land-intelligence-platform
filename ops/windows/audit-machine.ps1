$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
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

    return [pscustomobject]@{
        AutomaticManaged = [bool]$computerSystem.AutomaticManagedPagefile
        AllocatedGb = [math]::Round(($allocatedMb / 1024), 2)
        Ready = ([bool]$computerSystem.AutomaticManagedPagefile) -or (($allocatedMb / 1024) -ge 32)
        Accessible = $true
    }
}

function Get-DefenderState {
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

    return [pscustomobject]@{
        Missing = $missing
        Ready = ($missing.Count -eq 0)
    }
}

Write-Host "== Power Scheme =="
powercfg /GETACTIVESCHEME

Write-Host ""
Write-Host "== Session Privilege =="
Write-Host ("Elevated: {0}" -f (Test-IsAdmin))

Write-Host ""
Write-Host "== Page File =="
$pageFile = Get-PageFileState
if (-not $pageFile.Accessible) {
    Write-Warning "Page-file state could not be queried in this session."
}
else {
    Write-Host ("Automatic managed: {0}" -f $pageFile.AutomaticManaged)
    Write-Host ("Allocated total: {0} GB" -f $pageFile.AllocatedGb)
    Write-Host ("Ready (automatic or >= 32 GB): {0}" -f $pageFile.Ready)
}

Write-Host ""
Write-Host "== Defender Exclusions =="
$defender = Get-DefenderState
Write-Host ("Ready: {0}" -f $defender.Ready)
if (-not $defender.Ready) {
    Write-Host "Missing exclusions:"
    foreach ($path in $defender.Missing) {
        Write-Host ("- {0}" -f $path)
    }
}

Write-Host ""
Write-Host "== Python / CUDA =="
if (Test-Path $venvPython) {
    & $venvPython -c "import json, psutil, shutil, torch; print(json.dumps({'torch': torch.__version__, 'cuda_available': bool(torch.cuda.is_available()), 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'ram_available_gb': round(psutil.virtual_memory().available / (1024**3), 2), 'pagefile_gb': round(psutil.swap_memory().total / (1024**3), 2), 'disk_free_gb': round(shutil.disk_usage('.').free / (1024**3), 2)}, indent=2))"
} else {
    Write-Warning "Repository venv python not found."
}

Write-Host ""
Write-Host "== OEM Reminders =="
Write-Host "- Use AC power."
Write-Host "- Enable OEM performance/turbo cooling mode."
Write-Host "- Prefer discrete GPU / MUX mode when available."
