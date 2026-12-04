# Windows Operations Toolkit

These scripts prepare the laptop for sustained pipeline execution. The repo launchers call machine preparation automatically in best-effort mode before starting the pipeline or the platform.

## Scripts

- `audit-machine.ps1`: prints power, page-file, CUDA, RAM, and disk readiness checks.
- `prepare-machine.ps1`: audits the machine and best-effort applies recommended defaults.
- `set-pagefile-systemmanaged.ps1`: sets the Windows page file to system-managed mode.
- `add-defender-exclusions.ps1`: adds Defender exclusions for `data`, `cache`, and `.venv`.
- `remove-defender-exclusions.ps1`: removes the same Defender exclusions.

## Notes

- Power profile changes are attempted automatically when a suitable performance plan exists.
- Page-file changes may require administrator rights and a reboot.
- Defender exclusion changes may require administrator rights.
- OEM-only controls such as fan turbo mode or discrete GPU mode must still be enabled manually in the vendor control software.
