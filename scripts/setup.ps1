# Create the virtual environment and install the project with its dev tools.
# Safe to run again, for example after dependencies change.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = "$root\.venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    python -m venv "$root\.venv"
    if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Is Python 3.11 or newer installed?' }
}

& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Upgrading pip failed.' }

& $python -m pip install -e "$root[dev]"
if ($LASTEXITCODE -ne 0) { throw 'Installing the project failed.' }

if (-not (Test-Path "$root\.env")) {
    Copy-Item "$root\.env.example" "$root\.env"
    Write-Host 'Created .env from .env.example.'
}

Write-Host 'Done. Next: .\scripts\test.ps1, then .\scripts\run.ps1'
