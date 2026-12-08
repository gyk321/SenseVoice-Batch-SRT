$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$uvCommand = Get-Command uv -ErrorAction Stop
$uvDirectory = [System.IO.Path]::GetFullPath((Split-Path -Parent $uvCommand.Source))
$originalPath = $env:Path

$env:UV_CACHE_DIR = Join-Path $projectRoot ".uv-cache"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot ".uv-python"
try {
    $env:Path = (($env:Path -split ";" | Where-Object {
        $_ -and ([System.IO.Path]::GetFullPath($_.Trim()) -ne $uvDirectory)
    }) -join ";")

    & $uvCommand.Source @args
    $exitCode = $LASTEXITCODE
}
finally {
    $env:Path = $originalPath
}

exit $exitCode
