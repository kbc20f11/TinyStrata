#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Compiler,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$CudaPackage,
    [string]$HipPackage,
    [string]$IntelPackage,
    [string]$CudaUrl,
    [string]$HipUrl,
    [string]$IntelUrl,
    [string]$UiPackage,
    [string]$UiUrl,
    [ValidatePattern('^[a-f0-9]{7,40}$')][string]$RequiredEngineCommit,
    [ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$')][string]$SetupVersion = '1.0.0.0',
    [switch]$Beta
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$repository = Split-Path -Parent $PSScriptRoot

$releaseTag = "v$SetupVersion"
if ($Beta) {
    if ($HipPackage -or $HipUrl -or -not ($CudaPackage -and $CudaUrl -and $IntelPackage -and $IntelUrl)) {
        throw 'The beta requires only CUDA and Intel runtime ZIPs and their pinned URLs.'
    }
    $releaseTag += '-beta.1'
}
$releaseRoot = "https://github.com/kbc20f11/TinyStrata/releases/download/$releaseTag/"
foreach ($part in $SetupVersion.Split('.')) {
    if ($part.Length -gt 5 -or [int]$part -gt 65535 -or [string][int]$part -cne $part) {
        throw "Invalid Windows version: $SetupVersion"
    }
}

function Read-ZipMetadata {
    param([IO.Compression.ZipArchive]$Archive, [string]$Name)
    $entry = $Archive.GetEntry("TinyStrata/$Name")
    if (-not $entry -or $entry.Length -gt 1048576) { throw "The ZIP is missing valid $Name metadata." }
    $reader = New-Object IO.StreamReader($entry.Open())
    try { $reader.ReadToEnd() | ConvertFrom-Json }
    finally { $reader.Dispose() }
}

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
    if ($Url -and $Url -cne ($releaseRoot + $fileInfo.Name)) {
        throw "Provide the TinyStrata release URL for $($fileInfo.Name)."
    }

    $archive = [IO.Compression.ZipFile]::OpenRead($fileInfo.FullName)
    try {
        if ($Backend -eq 'cuda') {
            $package = Read-ZipMetadata $archive 'cuda-build.json'
            if (($package.architectures -join ',') -ne '86,89,120') { throw 'Expected a CUDA API distribution ZIP.' }
        } else {
            $package = Read-ZipMetadata $archive 'package-runtime.json'
            if ($package.schema -ne 1 -or $package.backend -ne $Backend) { throw "Expected a $Backend package." }
        }
        # New installers must not silently reuse an older CUDA/HIP API ZIP
        # with no local proofreader. Existing installed versions can upgrade.
        if ($Backend -in @('cuda','hip')) {
            foreach ($file in @('serve/proofread_runtime.py','proofread-cpu/llama-server.exe',
                                'proofread-cpu/NOTICE.txt','proofread-cpu/LICENSE-LLVM-OpenMP')) {
                if (-not $archive.GetEntry("TinyStrata/$file")) {
                    throw "Rebuild the $Backend API ZIP with the Qwen4 CPU proofreader. Missing $file."
                }
            }
        }
        if ($Backend -eq 'sycl') {
            $intel = Read-ZipMetadata $archive 'intel-build.json'
            $version = Read-ZipMetadata $archive 'VERSION.json'
            if ($intel.native_source -eq 'source-build') {
                if ($intel.revision -cnotmatch '^[a-f0-9]{40}$' -or $intel.revision -cne $version.revision -or
                    $intel.api_revision -cne $version.revision -or
                    ($RequiredEngineCommit -and $intel.revision -cne $RequiredEngineCommit)) {
                    throw 'The SYCL build must match the requested API revision.'
                }
            } else {
                # Only the first stable release uses the already tested B390 build.
                $known = '104b0ef46d53e2d84cdb20ce4d0d134ccaf4251c462d5acb86847b7b896b8227'
                if ($Beta -or $SetupVersion -ne '1.0.0.0' -or $intel.native_source -ne 'pinned-intel-runtime-catalog' -or
                    (Get-FileHash -LiteralPath $fileInfo.FullName -Algorithm SHA256).Hash -ne $known) {
                    throw 'Unexpected prebuilt Intel runtime. Use a source build from the combined CI run.'
                }
            }
        }
        if ($RequiredEngineCommit -and $Backend -in @('cuda','hip')) {
            $receipt = if ($Backend -eq 'hip') { Read-ZipMetadata $archive 'hip-build.json' } else { $package }
            $version = Read-ZipMetadata $archive 'VERSION.json'
            if ($receipt.revision -notmatch '^[a-f0-9]{40}$' -or $version.revision -ne $receipt.revision) {
                throw "The $Backend package source and native build receipt disagree."
            }
            git -C $repository merge-base --is-ancestor $RequiredEngineCommit $receipt.revision
            if ($LASTEXITCODE -ne 0) {
                throw "The $Backend package from $($receipt.revision) is missing required commit $RequiredEngineCommit."
            }
        }
        [long]$unpacked = ($archive.Entries | Measure-Object -Property Length -Sum).Sum
    } finally { $archive.Dispose() }

    $hash = (Get-FileHash -LiteralPath $fileInfo.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "/D${Prefix}RuntimeZip=$($fileInfo.Name)"
    "/D${Prefix}RuntimeSha256=$hash"
    "/D${Prefix}RuntimeBytes=$($fileInfo.Length)"
    "/D${Prefix}RuntimeUnpackedBytes=$unpacked"
    if ($Url -or $Backend -eq 'cuda') { "/D${Prefix}RuntimeUrl=$Url" }
}

function Get-UiPackageDefines {
    if (-not $UiPackage -and -not $UiUrl) { return }
    if (-not $UiPackage -or -not $UiUrl) { throw 'The desktop setup requires a pinned UI ZIP and its release URL.' }

    $fileInfo = Get-Item -LiteralPath $UiPackage
    if ($fileInfo.Name -cnotmatch '^TinyStrata-ui-windows-x64-([a-f0-9]{12})\.zip$') {
        throw "Unexpected UI ZIP filename: $($fileInfo.Name)"
    }
    $revisionPrefix = $Matches[1]
    if ($UiUrl -cne ($releaseRoot + $fileInfo.Name)) {
        throw "Provide the TinyStrata release URL for $($fileInfo.Name)."
    }

    $archive = [IO.Compression.ZipFile]::OpenRead($fileInfo.FullName)
    try {
        $package = Read-ZipMetadata $archive 'ui/VERSION.json'
        if ($package.schema -ne 1 -or $package.revision -cnotmatch '^[a-f0-9]{40}$' -or
            -not $package.revision.StartsWith($revisionPrefix, [StringComparison]::Ordinal) -or
            $package.python -cnotmatch '^3\.12\.\d+$' -or -not $package.packages.ddgs) {
            throw 'Expected a Windows desktop UI package with the published Python ABI and DDGS.'
        }
        $installerRevision = git -C $repository rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $package.revision -cne $installerRevision) {
            throw 'The desktop UI package source and the setup source must be from the same revision.'
        }
        foreach ($file in @('TinyStrataNative.exe', 'TinyStrata/ui/native/desktop.py',
                             'TinyStrata/portable_ui.py', 'TinyStrata/ui/server.py', 'TinyStrata/ui/desktop_update.py',
                             'TinyStrata/ui/web/index.html',
                             'TinyStrata/ui-packages/ddgs/__init__.py')) {
            if (-not $archive.GetEntry($file)) { throw "The desktop UI ZIP is missing $file." }
        }
        [long]$unpacked = ($archive.Entries | Measure-Object -Property Length -Sum).Sum
    } finally { $archive.Dispose() }

    $hash = (Get-FileHash -LiteralPath $fileInfo.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    '/DDesktopUi=1'
    "/DUiPackageZip=$($fileInfo.Name)"
    "/DUiPackageUrl=$UiUrl"
    "/DUiPackageSha256=$hash"
    "/DUiPackageBytes=$($fileInfo.Length)"
    "/DUiPackageUnpackedBytes=$unpacked"
}

$compilerPath = (Resolve-Path -LiteralPath $Compiler).Path
$output = [IO.Path]::GetFullPath($OutputDirectory)
[void][IO.Directory]::CreateDirectory($output)
$defines = @(Get-PackageDefines '' $CudaPackage $CudaUrl 'cuda') +
           @(Get-PackageDefines 'Intel' $IntelPackage $IntelUrl 'sycl') +
           @(Get-UiPackageDefines)
if ($Beta) {
    $defines += '/DCudaIntelOnly=1'
} else {
    $defines += @(Get-PackageDefines 'Hip' $HipPackage $HipUrl 'hip')
}
$defines += "/DSetupVersion=$SetupVersion"
$defines += "/DSetupFileVersion=$SetupVersion"
$source = Join-Path $repository 'installer\TinyStrataSetup.iss'
& $compilerPath "/O$output" @defines $source
if ($LASTEXITCODE -ne 0) { throw "The TinyStrata Setup build failed ($LASTEXITCODE)." }
