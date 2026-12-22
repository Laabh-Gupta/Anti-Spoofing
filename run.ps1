[CmdletBinding()]
param([switch]$Build, [switch]$Stop, [ValidateRange(1,65535)][int]$Port = 8000)

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    $command = '"{0}" -m uvicorn main:app --app-dir unified-backend --host 127.0.0.1 --port {1}' -f $python, $Port
    $server = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -eq $command }
    if ($Stop) {
        if ($server) {
            foreach ($instance in $server) { Stop-Process -Id $instance.ProcessId }
            Write-Output "Stopped Trace on port $Port."
        } else {
            Write-Output "No matching Trace process on port $Port."
        }
        return
    }
    if ($server -and -not $Build) {
        Write-Output "Trace is already running at http://127.0.0.1:$Port/"
        return
    }
    if (-not (Test-Path -LiteralPath $python)) {
        throw "Create the local environment using README.md first."
    }
    if ($Build -or -not (Test-Path -LiteralPath "unified-frontend\build\index.html")) {
        if (-not (Test-Path -LiteralPath "unified-frontend\node_modules\react-scripts")) {
            npm.cmd --prefix unified-frontend ci --no-audit --no-fund
            if ($LASTEXITCODE) { throw "Unable to install frontend dependencies." }
        }
        npm.cmd --prefix unified-frontend run build
        if ($LASTEXITCODE) { throw "Frontend build failed." }
    }
    & $python unified-backend/prepare_models.py
    if ($LASTEXITCODE) { throw "Unable to prepare model files." }
    if ($server) {
        Write-Output "Reload http://127.0.0.1:$Port/ to use the new frontend."
        return
    }
    & $python -m uvicorn main:app --app-dir unified-backend --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
