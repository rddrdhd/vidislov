# Check code style. Use .\scripts\lint.ps1 -Fix to repair what can be repaired.
param([switch]$Fix)
. "$PSScriptRoot\_python.ps1"
Push-Location $root
try {
    if ($Fix) {
        & $python -m ruff check --fix .
        $failed = $LASTEXITCODE
        & $python -m ruff format .
    } else {
        & $python -m ruff check .
        $failed = $LASTEXITCODE
        & $python -m ruff format --check .
    }
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
} finally { Pop-Location }
exit $failed
