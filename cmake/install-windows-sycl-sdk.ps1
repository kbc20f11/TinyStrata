#Requires -Version 5.1
# Bootstrap the Windows release runner. No graphics driver or Intel GPU is needed.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$CacheDirectory,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'

# https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit-download.html
# Deep Learning Essentials contains DPC++ 2026.2.0+864, OCLOC 2026.2.0+59,
# MKL 2026.2.0+882 and their TBB, TCM and UMF dependencies.
$toolkitUrl = 'https://registrationcenter-download.intel.com/akdlm/IRC_NAS/b177a006-5cd9-4cb2-807f-8199cc73d53c/intel-deep-learning-essentials-2026.2.0.638_offline.exe'
$toolkitHash = '0e9afca3bea736fc562309a39afd75e350a044417e8ac170d3830d95dc224a49'
$levelZeroUrl = 'https://github.com/oneapi-src/level-zero/releases/download/v1.36.0/level-zero-win-sdk-1.36.0.zip'
$levelZeroHash = 'd1eb590f20f075d3921a5cac4e620d0ab20527bb6e07b168e36354f6126753c5'

function Get-VerifiedSyclSdkFile {
    param([string]$Url, [string]$Sha256)
    $path = Join-Path $CacheDirectory ([IO.Path]::GetFileName($Url))
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        & curl.exe --fail --silent --show-error --location --proto '=https' --retry 3 --connect-timeout 30 --max-time 900 --output $path $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed ($LASTEXITCODE) for $Url" }
    }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $Sha256) {
        throw "SDK checksum mismatch for $Url"
    }
    return $path
}

Write-Host "Intel oneAPI SDK $toolkitUrl (SHA-256 $toolkitHash)"
Write-Host "Level Zero SDK $levelZeroUrl (SHA-256 $levelZeroHash)"
if ($DryRun) { return }

$CacheDirectory = [IO.Path]::GetFullPath($CacheDirectory)
[void][IO.Directory]::CreateDirectory($CacheDirectory)
$levelZero = Join-Path $CacheDirectory 'level-zero-1.36.0'
$archive = Get-VerifiedSyclSdkFile $levelZeroUrl $levelZeroHash
Expand-Archive -LiteralPath $archive -DestinationPath $levelZero -Force
foreach ($file in 'include\level_zero\ze_api.h', 'lib\ze_loader.lib') {
    if (-not (Test-Path -LiteralPath (Join-Path $levelZero $file) -PathType Leaf)) {
        throw "Missing Level Zero SDK file $file"
    }
}

$installer = Get-VerifiedSyclSdkFile $toolkitUrl $toolkitHash
# Intel's documented silent installation. Remove the extracted package before
# staging the multi-gigabyte SYCL redistributables. Skip Visual Studio plug-ins.
$installArgs = @('-s', '-r', 'yes', '-a', '--silent', '--eula', 'accept',
                 '-p=NEED_VS2022_INTEGRATION=0', '-p=NEED_VS2026_INTEGRATION=0')
$process = Start-Process -FilePath $installer -ArgumentList $installArgs -WindowStyle Hidden -PassThru -Wait
if ($process.ExitCode -ne 0) { throw "oneAPI installation failed (exit $($process.ExitCode))." }
Remove-Item -LiteralPath $installer

$oneApi = 'C:\Program Files (x86)\Intel\oneAPI'
foreach ($file in 'setvars.bat', 'compiler\latest\bin\icx.exe', 'ocloc\latest\bin\ocloc.exe',
         'mkl\latest\lib\mkl_sycl_blas_dll.lib', 'tbb\latest\bin\tbb12.dll',
         'tcm\latest\bin\libhwloc-15.dll', 'umf\latest\bin\umf.dll') {
    if (-not (Test-Path -LiteralPath (Join-Path $oneApi $file) -PathType Leaf)) {
        throw "Incomplete Intel oneAPI installation. Missing $file under $oneApi."
    }
}
$env:TINYSTRATA_LEVEL_ZERO_ROOT = $levelZero
if ($env:GITHUB_ENV) {
    [IO.File]::AppendAllText($env:GITHUB_ENV, "TINYSTRATA_LEVEL_ZERO_ROOT=$levelZero" + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
}
