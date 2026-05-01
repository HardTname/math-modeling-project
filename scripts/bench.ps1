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
$InputFile = Get-ChildItem -Path "data" -Filter "*.xlsx" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $InputFile) {
  $InputFile = Get-ChildItem -Path "..\data" -Filter "*.xlsx" -ErrorAction SilentlyContinue | Select-Object -First 1
}
if ($null -eq $InputFile) {
  throw "No .xlsx input file found in data or ..\data."
}

Measure-Command {
  & $Python -m campus_social.cli --config configs\default.yaml --input $InputFile.FullName --output runs\bench
}
