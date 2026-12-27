# Shared by the other scripts: go to the project root and find the venv's Python.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = "$root\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw 'No .venv found. Run .\scripts\setup.ps1 first.' }
