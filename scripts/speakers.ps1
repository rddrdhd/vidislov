# List the speakers saved by the lab, or delete one: .\scripts\speakers.ps1 --delete NICKNAME
. "$PSScriptRoot\_python.ps1"
Push-Location $root
try { & $python -m vidislov_lab.speakers @args } finally { Pop-Location }
exit $LASTEXITCODE
