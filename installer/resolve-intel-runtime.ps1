#Requires -Version 5.1
[CmdletBinding()]
param([Parameter(Mandatory)][string]$StatusFile)

$ErrorActionPreference = 'Stop'
$catalogUrl = 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/cmake/intel-runtime-catalog.json'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$response = Invoke-WebRequest -Uri $catalogUrl -Headers @{'Cache-Control'='no-cache'} -UseBasicParsing -MaximumRedirection 0 -TimeoutSec 10
if ($response.StatusCode -ne 200 -or $response.Content -isnot [string] -or $response.Content.Length -gt 1048576) {
    throw 'The published Intel catalog response is invalid.'
}
$catalog = $response.Content | ConvertFrom-Json
$bundle = $catalog.bundle
$officialZip = '\Ahttps://github\.com/kbc20f11/TinyStrata/releases/download/[a-zA-Z0-9._-]+/(TinyStrata-api-windows-x64-sycl-[a-f0-9]{7,40}\.zip)\z'
if ($catalog.schema -ne 1 -or $catalog.backend -cne 'sycl' -or $catalog.availability -cne 'published' -or
    $bundle.url -isnot [string] -or $bundle.url -cnotmatch $officialZip) {
    throw 'No valid Intel SYCL ZIP is published in the TinyStrata runtime catalog.'
}
$name = $Matches[1]
if ($bundle.sha256 -isnot [string] -or $bundle.sha256 -cnotmatch '\A[a-f0-9]{64}\z' -or
    ($bundle.bytes -isnot [long] -and $bundle.bytes -isnot [int]) -or
    ($bundle.unpacked_bytes -isnot [long] -and $bundle.unpacked_bytes -isnot [int]) -or
    $bundle.bytes -lt 1 -or $bundle.bytes -gt 4294967296 -or
    $bundle.unpacked_bytes -lt 1 -or $bundle.unpacked_bytes -gt 8589934592) {
    throw 'The published Intel SYCL ZIP has an invalid checksum or size.'
}
[IO.File]::WriteAllLines($StatusFile, [string[]]@($name, $bundle.url, $bundle.sha256, $bundle.bytes, $bundle.unpacked_bytes),
    (New-Object Text.UTF8Encoding($false)))
