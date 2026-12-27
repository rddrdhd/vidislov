# Run the tests. Arguments go to pytest: .\scripts\test.ps1 -k segmenter
. "$PSScriptRoot\_python.ps1"
Push-Location $root
try { & $python -m pytest @args } finally { Pop-Location }
exit $LASTEXITCODE
