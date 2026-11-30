param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -m pytest tests -q -p no:cacheprovider
    $testExitCode = $LASTEXITCODE
    exit $testExitCode
} finally {
    Pop-Location
}
