# Start the lab web page on this computer. Ctrl+C stops it.
. "$PSScriptRoot\_python.ps1"
& $python -c 'import vidislov_lab'
if ($LASTEXITCODE -ne 0) { throw 'The lab is not installed. Run .\scripts\setup-lab.ps1 first.' }
Push-Location $root
try { & $python -m vidislov_lab.app @args } finally { Pop-Location }
exit $LASTEXITCODE
