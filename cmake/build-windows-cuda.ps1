#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BuildDirectory,
    [Parameter(Mandatory = $true)][string]$NativeDirectory,
    [string]$CudaDirectory,
    [string]$Cuobjdump,
    [ValidateRange(1, 32)][int]$Parallel = 2,
    [switch]$SkipBuild,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
. (Join-Path $repository 'install.ps1') -BuildHelpersOnly

# The Windows API packager checks this same manifest against the copied binaries.
# GGML Vision replaces sm_120 with sm_120a. Qwen and Inkling use both.
$plan = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'windows-api-cuda.json') -Raw | ConvertFrom-Json
$architectures = @($plan.architectures)
$archList = $architectures -join ';'
if (-not (Test-TinyStrataCudaBuildArchitectures -Architectures $archList)) {
    throw "The installer no longer accepts the distribution target list: $archList"
}

$required = [ordered]@{}
foreach ($binary in $plan.binaries.PSObject.Properties) {
    $required[$binary.Name] = $binary.Value
}

$build = [IO.Path]::GetFullPath($BuildDirectory)
$native = [IO.Path]::GetFullPath($NativeDirectory)
if ($build -eq $native) { throw 'The build and staging directories must be different.' }
$work = Split-Path -Parent $build
$toolkit = if ($CudaDirectory) { [IO.Path]::GetFullPath($CudaDirectory) } else { Join-Path $work 'cuda-13.2.2' }
$compilerVersion = [version]$plan.nvcc
if ($DryRun) {
    [ordered]@{
        architectures = $architectures
        nvcc = $compilerVersion.ToString()
        binaries = $required
        qwen4_tools = @($plan.qwen4_tools)
        cuda_directory = $toolkit
        native_directory = $native
    } | ConvertTo-Json -Depth 4
    return
}

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'The Windows CUDA package must be built or verified on Windows.'
}
if (-not $SkipBuild) {
    if ((Test-Path -LiteralPath $native) -and @(Get-ChildItem -LiteralPath $native -Force).Count) {
        throw "Native staging must start empty: $native"
    }
    if (-not $CudaDirectory) {
        $toolkit = Ensure-TinyStrataCudaToolkit -DestinationDirectory $toolkit `
            -CacheDirectory (Join-Path $work 'cuda-downloads') -ForDistribution
    }
    if (-not (Test-TinyStrataCudaToolkit -Directory $toolkit)) {
        throw "The CUDA toolkit is incomplete: $toolkit"
    }
    $nvcc = Join-Path $toolkit 'bin\nvcc.exe'
    $versionText = (& $nvcc --version) -join "`n"
    if ($LASTEXITCODE -ne 0 -or (Get-TinyStrataCudaCompilerVersion -Text $versionText) -ne $compilerVersion) {
        throw "The distribution requires nvcc $compilerVersion."
    }
}

$inspector = if ($Cuobjdump) { [IO.Path]::GetFullPath($Cuobjdump) } else { Join-Path $toolkit 'bin\cuobjdump.exe' }
if (-not (Test-Path -LiteralPath $inspector -PathType Leaf)) {
    throw "CUDA binary inspector missing: $inspector"
}

function Copy-DistributionVcRuntime {
    param($BuildResult, $BuildTools, [string]$Destination)
    # Only retail app-local DLLs from the selected VS redistributable tree.
    # Microsoft publishes the applicable distributable list by VS version.
    $redist = $BuildResult.VcRedistDirectory
    if (-not $redist -or -not (Test-Path -LiteralPath $redist -PathType Container)) {
        if (-not $BuildResult.VcToolsVersion) { throw 'The selected MSVC toolset version is unknown.' }
        $redist = Join-Path $BuildTools.VisualStudio ('VC\Redist\MSVC\' + $BuildResult.VcToolsVersion)
    }
    $x64 = Join-Path $redist 'x64'
    $crt = @(Get-ChildItem -LiteralPath $x64 -Directory -Filter 'Microsoft.VC*.CRT')
    $openmp = @(Get-ChildItem -LiteralPath $x64 -Directory -Filter 'Microsoft.VC*.OpenMP')
    if ($crt.Count -ne 1 -or $openmp.Count -ne 1) {
        throw "Could not determine the retail x64 CRT and OpenMP redistributables: $x64"
    }
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    foreach ($name in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
        Copy-Item -LiteralPath (Join-Path $crt[0].FullName $name) -Destination $Destination
    }
    Copy-Item -LiteralPath (Join-Path $openmp[0].FullName 'vcomp140.dll') -Destination $Destination
}

if (-not $SkipBuild) {
    $nativeBuild = Invoke-TinyStrataPortableBuild -SourceDirectory $repository -BuildDirectory $build `
        -CudaDirectory $toolkit -Architectures $archList -Parallel $Parallel
    $tools = Find-TinyStrataBuildTools
    & $tools.CMake --install $build --config Release --prefix $native
    if ($LASTEXITCODE -ne 0) { throw 'TinyStrata native staging failed.' }
    Copy-DistributionVcRuntime -BuildResult $nativeBuild -BuildTools $tools -Destination (Join-Path $native 'redist')
}

$bin = Join-Path $native 'bin'
foreach ($file in @(Get-ChildItem -LiteralPath $bin -File -Recurse)) {
    if ($file.Extension -in '.exe', '.dll', '.pyd' -and ($file.DirectoryName -ne $bin -or $file.Name -notin $required.Keys)) {
        throw "A native file is missing from the distribution target manifest: $($file.FullName)"
    }
}

$binaries = [ordered]@{}
foreach ($name in $required.Keys) {
    $path = Join-Path $bin $name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required Windows CUDA binary missing: $name" }
    # --list-elf reports embedded cubins (native SASS), never PTX.
    $listing = (& $inspector --list-elf $path) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "Cannot read CUDA cubins: $name" }
    $actual = @([regex]::Matches($listing, '(?<!\w)sm_(\d+[af]?)(?!\w)') |
        ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
    $missing = @($required[$name] | Where-Object { $_ -notin $actual })
    if ($missing.Count) {
        throw "$name is missing native CUDA code for $($missing -join ', '). Found: $($actual -join ', ')."
    }
    Write-Host "$name native CUDA code: $($actual -join ', ')"
    $binaries[$name] = [ordered]@{
        sass = $actual
        sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}

$qwen4Tools = [ordered]@{}
foreach ($name in $plan.qwen4_tools) {
    $path = Join-Path $bin "qwen4-tools/$name"
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required Qwen4 packer file missing: $name" }
    $qwen4Tools[$name] = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
}
if ($qwen4Tools.'draft_vocab.bin' -ne $plan.qwen4_draft_vocab_sha256) {
    throw 'The Qwen4 draft vocabulary does not match the pinned source.'
}

if ($SkipBuild) { return }
$revision = & git -C $repository rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -notmatch '^[a-f0-9]{40}$') {
    throw 'Could not determine the source revision.'
}
$receipt = [ordered]@{
    revision = $revision
    architectures = $architectures
    nvcc = $compilerVersion.ToString()
    binaries = $binaries
    qwen4_tools = $qwen4Tools
} | ConvertTo-Json -Depth 5
[IO.File]::WriteAllText((Join-Path $native 'cuda-build.json'), $receipt, (New-Object Text.UTF8Encoding($false)))
