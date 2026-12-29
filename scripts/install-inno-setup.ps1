#Requires -Version 5.1
# Install the same compiler in the CI upgrade test and the packaging job.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Directory)

$ErrorActionPreference = 'Stop'
$installer = Join-Path $env:RUNNER_TEMP 'innosetup-6.7.4.exe'
Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/jrsoftware/issrc/releases/download/is-6_7_4/innosetup-6.7.4.exe' -OutFile $installer
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $installer).Hash -ne 'a549929319f9120716677c685535ca4671e4b937b5fdc87e2585f32d8eb30e8c') {
    throw 'Unexpected Inno Setup download hash.'
}
$parameters = '/CURRENTUSER /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="' + $Directory + '"'
$process = Start-Process -FilePath $installer -ArgumentList $parameters -WindowStyle Hidden -Wait -PassThru
if ($process.ExitCode -ne 0) { throw 'Inno Setup installer failed.' }
