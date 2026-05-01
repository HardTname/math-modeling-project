$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:PYTHONPATH = "$Root\src;$env:PYTHONPATH"
$Python = "python"
if (Test-Path ".\.venv\Scripts\python.exe") {
  $Python = ".\.venv\Scripts\python.exe"
} elseif (Test-Path "..\.venv\Scripts\python.exe") {
  $Python = "..\.venv\Scripts\python.exe"
}

& $Python -m pytest
