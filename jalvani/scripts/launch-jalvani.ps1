[CmdletBinding()]
param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $projectRoot 'logs'
$servers = @(
    @{ Name = 'JALVANI AI'; Module = 'deployment.indic_app:app'; Port = 8517; Log = 'jalvani-dashboard' }
    @{ Name = 'Research API'; Module = 'backend.api:app'; Port = 8518; Log = 'jalvani-research-api' }
    @{ Name = 'CPU inference'; Module = 'deployment.app:app'; Port = 7860; Log = 'jalvani-cpu' }
)

function Get-LocalListener($server) {
    Get-NetTCPConnection -LocalPort $server.Port -State Listen -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalAddress -in @('127.0.0.1', '0.0.0.0', '::') } |
        Select-Object -First 1
}

function Test-ServerHealth($server) {
    try {
        $ping = Invoke-RestMethod -Uri "http://127.0.0.1:$($server.Port)/health" -TimeoutSec 2
        $ping.status -eq 'ok'
    } catch {
        $false
    }
}

$lock = [System.Threading.Mutex]::new($false, 'Local\JalvaniAI-Laptop-Launcher')
$held = $false
try {
    try { $held = $lock.WaitOne([TimeSpan]::FromSeconds(60)) }
    catch [System.Threading.AbandonedMutexException] { $held = $true }
    if (-not $held) { throw 'Another jalvani command is still starting the app.' }

    foreach ($server in $servers) {
        $listener = Get-LocalListener $server
        if ($listener) {
            $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
            if ($owner.CommandLine -notmatch ('\buvicorn\s+' + [regex]::Escape($server.Module) + '(?:\s|$)')) {
                throw "Port $($server.Port) is already in use by another application (PID $($listener.OwningProcess))."
            }
            $server.AlreadyRunning = $true
        }
    }

    foreach ($server in $servers) {
        if ($server.AlreadyRunning) { continue }
        $python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
        $server.Process = Start-Process -FilePath $python -WorkingDirectory $projectRoot `
            -ArgumentList @('-B', '-m', 'uvicorn', $server.Module, '--host', '127.0.0.1', '--port', "$($server.Port)") `
            -RedirectStandardOutput (Join-Path $logDir "$($server.Log).stdout.log") `
            -RedirectStandardError (Join-Path $logDir "$($server.Log).stderr.log") -WindowStyle Hidden -PassThru
    }

    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    foreach ($server in $servers) {
        while (-not (Test-ServerHealth $server)) {
            if ($server.Process -and $server.Process.HasExited) {
                throw "$($server.Name) exited during startup. See logs/$($server.Log).stderr.log."
            }
            if ([DateTime]::UtcNow -ge $deadline) {
                throw "$($server.Name) did not pass its health check on port $($server.Port)."
            }
            Start-Sleep -Milliseconds 400
        }
        Write-Host "$($server.Name) ready at http://127.0.0.1:$($server.Port)"
    }
} finally {
    if ($held) { $lock.ReleaseMutex() }
    $lock.Dispose()
}

if (-not $NoBrowser) { Start-Process 'http://127.0.0.1:8517/' }

