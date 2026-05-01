param(
  [string]$Config = "configs\default.yaml",
  [string]$Input = "",
  [string]$Output = "runs\final",
  [switch]$NoProgress,
  [Nullable[int]]$Q3Iterations = $null,
  [Nullable[int]]$Q3CandidateIterations = $null,
  [Nullable[int]]$Q4CandidatePoolSize = $null,
  [Nullable[int]]$Q4GreedyIterations = $null,
  [Nullable[int]]$Q4PythonIterations = $null,
  [Nullable[int]]$Q4FinalIterations = $null,
  [Nullable[int]]$Q4StabilityIterations = $null,
  [Nullable[int]]$Q4StabilitySeeds = $null,
  [Nullable[int]]$Q4ProgressChunks = $null,
  [switch]$NoQ4LocalSearch,
  [Nullable[int]]$Q4LocalSearchIterations = $null,
  [Nullable[int]]$Q4LocalSearchPythonIterations = $null,
  [Nullable[double]]$Q4LocalSearchMinImprovement = $null,
  [Nullable[int]]$Q4LocalSearchRounds = $null,
  [switch]$NoQ4PlanValidation,
  [Nullable[int]]$Q4PlanValidationIterations = $null,
  [Nullable[int]]$Q4PlanValidationSeeds = $null,
  [Nullable[int]]$Q4PlanValidationTopK = $null
)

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

if ([string]::IsNullOrWhiteSpace($Input)) {
  $InputFile = Get-ChildItem -Path "data" -Filter "*.xlsx" -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($null -eq $InputFile) {
    $InputFile = Get-ChildItem -Path "..\data" -Filter "*.xlsx" -ErrorAction SilentlyContinue | Select-Object -First 1
  }
  if ($null -eq $InputFile) {
    throw "No .xlsx input file found in data or ..\data."
  }
  $Input = $InputFile.FullName
}

$CliArgs = @(
  "-m", "campus_social.cli",
  "--config", $Config,
  "--input", $Input,
  "--output", $Output
)

if ($NoProgress) { $CliArgs += "--no-progress" }
if ($null -ne $Q3Iterations) { $CliArgs += @("--q3-iterations", "$Q3Iterations") }
if ($null -ne $Q3CandidateIterations) { $CliArgs += @("--q3-candidate-iterations", "$Q3CandidateIterations") }
if ($null -ne $Q4CandidatePoolSize) { $CliArgs += @("--q4-candidate-pool-size", "$Q4CandidatePoolSize") }
if ($null -ne $Q4GreedyIterations) { $CliArgs += @("--q4-greedy-iterations", "$Q4GreedyIterations") }
if ($null -ne $Q4PythonIterations) { $CliArgs += @("--q4-python-iterations", "$Q4PythonIterations") }
if ($null -ne $Q4FinalIterations) { $CliArgs += @("--q4-final-iterations", "$Q4FinalIterations") }
if ($null -ne $Q4StabilityIterations) { $CliArgs += @("--q4-stability-iterations", "$Q4StabilityIterations") }
if ($null -ne $Q4StabilitySeeds) { $CliArgs += @("--q4-stability-seeds", "$Q4StabilitySeeds") }
if ($null -ne $Q4ProgressChunks) { $CliArgs += @("--q4-progress-chunks", "$Q4ProgressChunks") }
if ($NoQ4LocalSearch) { $CliArgs += "--no-q4-local-search" }
if ($null -ne $Q4LocalSearchIterations) { $CliArgs += @("--q4-local-search-iterations", "$Q4LocalSearchIterations") }
if ($null -ne $Q4LocalSearchPythonIterations) {
  $CliArgs += @("--q4-local-search-python-iterations", "$Q4LocalSearchPythonIterations")
}
if ($null -ne $Q4LocalSearchMinImprovement) {
  $CliArgs += @("--q4-local-search-min-improvement", "$Q4LocalSearchMinImprovement")
}
if ($null -ne $Q4LocalSearchRounds) { $CliArgs += @("--q4-local-search-rounds", "$Q4LocalSearchRounds") }
if ($NoQ4PlanValidation) { $CliArgs += "--no-q4-plan-validation" }
if ($null -ne $Q4PlanValidationIterations) {
  $CliArgs += @("--q4-plan-validation-iterations", "$Q4PlanValidationIterations")
}
if ($null -ne $Q4PlanValidationSeeds) { $CliArgs += @("--q4-plan-validation-seeds", "$Q4PlanValidationSeeds") }
if ($null -ne $Q4PlanValidationTopK) { $CliArgs += @("--q4-plan-validation-top-k", "$Q4PlanValidationTopK") }

Write-Host "[campus_social] $Python $($CliArgs -join ' ')"
& $Python @CliArgs
