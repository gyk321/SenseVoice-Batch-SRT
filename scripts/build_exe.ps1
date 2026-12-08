param(
    [string]$OutputName = "SenseVoice-Batch-SRT"
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$uv = Join-Path $PSScriptRoot "uv.ps1"
$packageVenv = Join-Path $projectRoot ".venv-package"
$packagePython = Join-Path $packageVenv "Scripts\python.exe"
$requirements = Join-Path $projectRoot "requirements.txt"
$spec = Join-Path $projectRoot "packaging\sensevoice_batch.spec"

if (-not (Test-Path -LiteralPath $packagePython)) {
    & $uv venv --python 3.12 --managed-python $packageVenv
}

& $uv pip install --python $packagePython -r $requirements

$env:PYTHONUTF8 = "1"
$env:SENSEVOICE_BATCH_NAME = $OutputName
Push-Location $projectRoot
try {
    & (Join-Path $packageVenv "Scripts\pyinstaller.exe") `
        --noconfirm `
        --clean `
        $spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "`nBuild complete:"
Get-Item -LiteralPath (Join-Path $projectRoot ("dist\{0}.exe" -f $OutputName)) |
    Select-Object FullName, Length
