$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:PYTHONPATH = "$Root\src;$env:PYTHONPATH"
$Python = "python"
if (Test-Path ".\.venv\Scripts\python.exe") {
  $Python = ".\.venv\Scripts\python.exe"
} elseif (Test-Path "..\.venv\Scripts\python.exe") {
  $Python = "..\.venv\Scripts\python.exe"
}

& $Python -m pip install -U scikit-build-core pybind11 cmake ninja

$Gxx = Get-Command g++ -ErrorAction SilentlyContinue
$Gcc = Get-Command gcc -ErrorAction SilentlyContinue
if ($null -ne $Gxx) {
  $env:CMAKE_GENERATOR = "Ninja"
  $env:CXX = $Gxx.Source
  if ($null -ne $Gcc) {
    $env:CC = $Gcc.Source
  }
}

& $Python -m pip install --no-build-isolation -e .

if ($LASTEXITCODE -ne 0) {
  Write-Warning "Native extension build failed. The Python fallback will be used automatically."
  exit 0
}

Write-Host "Native extension built successfully."
