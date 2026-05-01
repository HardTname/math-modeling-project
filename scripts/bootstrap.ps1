$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv")) {
  $oldPreference = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  & py -3.12 -c "import sys; print(sys.version)" 1>$null 2>$null
  $py312Exit = $LASTEXITCODE
  $ErrorActionPreference = $oldPreference
  if ($py312Exit -eq 0) {
    & py -3.12 -m venv .venv
  } else {
    & python -m venv .venv
  }
}

.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -r requirements-dev.txt

Write-Host "Bootstrap complete. Activate with: .\.venv\Scripts\Activate.ps1"
