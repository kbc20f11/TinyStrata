#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Compiler,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$HipPackage,
    [string]$IntelPackage,
    [string]$HipUrl,
    [string]$IntelUrl
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Get-PackageDefines {
    param([string]$Prefix, [string]$File, [string]$Url, [string]$Backend)
    if (-not $File) {
        if ($Url) { throw "A pinned $Backend ZIP is required when configuring a download URL." }
        return
    }
    $fileInfo = Get-Item -LiteralPath $File
    if ($fileInfo.Name -notmatch "^TinyStrata-api-windows-x64-$Backend-[A-Za-z0-9.-]+\.zip$") {
        throw "Unexpected $Backend ZIP filename: $($fileInfo.Name)"
    }
    if ($Url -and ($Url -notmatch '^https://github\.com/kbc20f11/TinyStrata/releases/download/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$' -or
                   -not $Url.EndsWith('/' + $fileInfo.Name, [StringComparison]::Ordinal))) {
        throw "Provide the TinyStrata release URL for $($fileInfo.Name)."
    }

    $archive = [IO.Compression.ZipFile]::OpenRead($fileInfo.FullName)
    try {
        $manifest = $archive.GetEntry('TinyStrata/package-runtime.json')
        if (-not $manifest -or $manifest.Length -gt 4096) { throw 'The ZIP is missing portable runtime metadata.' }
        $reader = New-Object IO.StreamReader($manifest.Open())
        try { $package = $reader.ReadToEnd() | ConvertFrom-Json }
        finally { $reader.Dispose() }
        if ($package.schema -ne 1 -or $package.backend -ne $Backend) { throw "Expected a $Backend package." }
        [long]$unpacked = ($archive.Entries | Measure-Object -Property Length -Sum).Sum
    } finally { $archive.Dispose() }

    $hash = (Get-FileHash -LiteralPath $fileInfo.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "/D${Prefix}RuntimeZip=$($fileInfo.Name)"
    "/D${Prefix}RuntimeSha256=$hash"
    "/D${Prefix}RuntimeBytes=$($fileInfo.Length)"
    "/D${Prefix}RuntimeUnpackedBytes=$unpacked"
    if ($Url) { "/D${Prefix}RuntimeUrl=$Url" }
}

$compilerPath = (Resolve-Path -LiteralPath $Compiler).Path
$output = [IO.Path]::GetFullPath($OutputDirectory)
[void][IO.Directory]::CreateDirectory($output)
$defines = @(Get-PackageDefines 'Hip' $HipPackage $HipUrl 'hip') +
           @(Get-PackageDefines 'Intel' $IntelPackage $IntelUrl 'sycl')
$source = Join-Path (Split-Path -Parent $PSScriptRoot) 'installer\TinyStrataSetup.iss'
& $compilerPath "/O$output" @defines $source
if ($LASTEXITCODE -ne 0) { throw "The TinyStrata Setup build failed ($LASTEXITCODE)." }
