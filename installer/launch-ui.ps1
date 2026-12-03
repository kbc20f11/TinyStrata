#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateRange(1, 65535)][int]$Port,
    [ValidateRange(1, 65535)][int]$ApiPort,
    [switch]$NoBrowser,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot 'python\python.exe'
$launcher = Join-Path $PSScriptRoot 'TinyStrata\portable_ui.py'
$logDirectory = Join-Path $PSScriptRoot 'TinyStrata-work\runtime'
$log = Join-Path $logDirectory 'desktop-launch.log'
$arguments = @('-B', $launcher)
if ($Port) { $arguments += @('--port', $Port) }
if ($ApiPort) { $arguments += @('--api-port', $ApiPort) }
if ($NoBrowser) { $arguments += '--no-browser' }
if ($Stop) { $arguments += '--stop' }

try {
    [IO.Directory]::CreateDirectory($logDirectory) | Out-Null
    if (-not (Test-Path -LiteralPath $python -PathType Leaf) -or
        -not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
        throw 'Required files are missing. Run TinyStrata UI Setup again.'
    }
    $ErrorActionPreference = 'Continue'
    & $python @arguments 2>&1 | ForEach-Object {
        [IO.File]::AppendAllText($log, "$_`r`n", [Text.UTF8Encoding]::new($false))
        if ($NoBrowser) { Write-Output $_ }
    }
    if ($LASTEXITCODE -eq 0) { exit 0 }
    $ErrorActionPreference = 'Stop'
    throw (Get-Content -LiteralPath $log -Encoding UTF8 -Tail 1)
} catch {
    if ($NoBrowser) { Write-Error -ErrorAction Continue $_ }
    else {
        Add-Type -AssemblyName System.Windows.Forms
        [Windows.Forms.MessageBox]::Show("$($_.Exception.Message)`r`n`r`n$log", 'TinyStrata', 'OK', 'Error') | Out-Null
    }
    exit 1
}
