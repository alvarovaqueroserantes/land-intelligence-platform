$ErrorActionPreference = "Stop"

Write-Host "Setting page file to system-managed mode..."
Get-CimInstance -ClassName Win32_ComputerSystem | Set-CimInstance -Property @{ AutomaticManagedPagefile = $true }
Write-Host "Windows may require a reboot before the new page file policy is fully applied."
