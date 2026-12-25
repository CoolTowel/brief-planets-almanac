# Run the formal suite with temporary files inside the writable workspace.
# This only changes the current process environment, restored on exit.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$testTempRoot = Join-Path $projectRoot 'output/test-temp'
$originalEnvironment = @{}
foreach ($name in @('TEMP', 'TMP', 'PYTHONIOENCODING')) {
    $originalEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

New-Item -ItemType Directory -Force -Path $testTempRoot | Out-Null
Push-Location $projectRoot
try {
    $env:TEMP = $testTempRoot
    $env:TMP = $testTempRoot
    $env:PYTHONIOENCODING = 'utf-8'
    & conda run --no-capture-output -n almanac python -m unittest discover -s tests -p 'test_*.py'
    $testExitCode = $LASTEXITCODE
}
finally {
    foreach ($name in $originalEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $originalEnvironment[$name], 'Process')
    }
    Pop-Location
}
exit $testExitCode
