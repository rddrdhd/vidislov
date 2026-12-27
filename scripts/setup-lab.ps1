# Install the lab (web page) into the same .venv. Run .\scripts\setup.ps1 first.
. "$PSScriptRoot\_python.ps1"

# Both in one command, so pip uses the local vidislov and never looks for it online.
& $python -m pip install -e $root -e "$root\lab"
if ($LASTEXITCODE -ne 0) { throw 'Installing the lab failed.' }

Write-Host 'Done. Next: .\scripts\test.ps1, then .\scripts\lab.ps1'
