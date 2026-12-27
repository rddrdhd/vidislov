# Start live transcription. Arguments go to the app: .\scripts\run.ps1 --model base
. "$PSScriptRoot\_python.ps1"
Push-Location $root
try { & $python -m vidislov.cli @args } finally { Pop-Location }
exit $LASTEXITCODE
