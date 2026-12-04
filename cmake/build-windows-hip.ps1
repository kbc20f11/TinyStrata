#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BuildDirectory,
    [Parameter(Mandatory = $true)][string]$NativeDirectory,
    [Parameter(Mandatory = $true)][string]$Python,
    [string]$HipDirectory,
    [ValidateRange(1, 32)][int]$Parallel = 2,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
. (Join-Path $repository 'install.ps1') -BuildHelpersOnly -HipDirectory $HipDirectory

$plan = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'windows-api-hip.json') -Raw | ConvertFrom-Json
$architectures = @($plan.architectures)
$archList = $architectures -join ';'
$build = [IO.Path]::GetFullPath($BuildDirectory)
$native = [IO.Path]::GetFullPath($NativeDirectory)
if ($build -eq $native) { throw 'The build and staging directories must be different.' }

if ($DryRun) {
    $plan | ConvertTo-Json -Depth 6
    return
}

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'The Windows HIP package must be built on Windows.'
}
if ((Test-Path -LiteralPath $native) -and @(Get-ChildItem -LiteralPath $native -Force).Count) {
    throw "Native staging must start empty: $native"
}
if (-not [IO.Path]::IsPathRooted($Python) -or -not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw 'Pass the full path to a Python executable.'
}

$work = Split-Path -Parent $build
$sdk = Ensure-TinyStrataHipToolkit -DestinationDirectory (Join-Path $work 'rocm-venv') `
    -Python $Python -Directory $HipDirectory -Architectures $archList
$sdkManifest = Get-Content -LiteralPath (Join-Path $sdk 'share/therock/therock_manifest.json') -Raw | ConvertFrom-Json
if ($sdkManifest.rocm_package_version -ne $plan.rocm) {
    throw "The Windows HIP distribution requires the ROCm $($plan.rocm) SDK wheels."
}
$inspector = Join-Path (Split-Path -Parent (Get-TinyStrataHipCompiler -Directory $sdk)) 'llvm-readobj.exe'
if (-not (Test-Path -LiteralPath $inspector -PathType Leaf)) { throw "HIP binary inspector missing: $inspector" }

$runtimeFiles = [ordered]@{}
$runtimeWheels = [ordered]@{}
$sitePackages = Split-Path -Parent $sdk
foreach ($wheel in $plan.wheels) {
    # The wheel's RECORD gives the actual installed assets for each target. Do not
    # stage device files for extra targets installed in a reused local SDK.
    $distName = ($wheel.name -split '-')[0]
    $recordPath = Join-Path $sitePackages ("$distName-$($plan.rocm).dist-info/RECORD")
    $records = @{}
    foreach ($record in (Import-Csv -LiteralPath $recordPath -Header path,digest,bytes)) { $records[$record.path] = $record.digest }
    $prefix = $wheel.archive_root + '/'
    $relativePaths = @($wheel.files)
    foreach ($directory in $wheel.directories) {
        $entries = @($records.Keys | Where-Object { $_.StartsWith($prefix + $directory + '/', [StringComparison]::Ordinal) } | Sort-Object)
        if (-not $entries.Count) { throw "No $($wheel.architecture) libraries in $($wheel.name): $directory" }
        $relativePaths += @($entries | ForEach-Object { $_.Substring($prefix.Length) })
    }
    foreach ($path in $relativePaths) {
        if ($path -match '(^|/)\.\.?(/|$)|[\\:]' -or $path.StartsWith('/')) {
            throw "Unexpected path in ROCm wheel RECORD: $path"
        }
        $checksum = $records[$prefix + $path]
        if ($checksum -notmatch '^sha256=([A-Za-z0-9_-]{43})$') { throw "Missing ROCm wheel checksum: $path" }
        $checksum = $Matches[1].Replace('-', '+').Replace('_', '/') + '='
        $expected = [BitConverter]::ToString([Convert]::FromBase64String($checksum)).Replace('-', '').ToLowerInvariant()
        $source = Join-Path $sdk $path
        if ((Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $expected) {
            throw "The merged SDK file does not match the pinned ROCm wheel: $path"
        }
        if ($runtimeFiles.Contains($path) -and $runtimeFiles[$path] -ne $expected) {
            throw "ROCm wheels disagree on a shared file: $path"
        }
        $runtimeFiles[$path] = $expected
    }
    $runtimeWheels[$wheel.name] = $relativePaths
}
foreach ($target in $architectures) {
    foreach ($name in @("bin/rocblas/library/TensileLibrary_lazy_$target.dat", "bin/hipblaslt/library/$target/TensileLibrary_lazy_$target.dat.zlib")) {
        if (-not $runtimeFiles.Contains($name)) { throw "Missing ROCm library catalog: $name" }
    }
}

$nativeBuild = Invoke-TinyStrataPortableBuild -SourceDirectory $repository -BuildDirectory $build `
    -Backend hip -HipDirectory $sdk -HipArchitectures $archList -Parallel $Parallel -Python $Python
$tools = Find-TinyStrataBuildTools
& $tools.CMake --install $build --config Release --prefix $native
if ($LASTEXITCODE -ne 0) { throw 'TinyStrata native staging failed.' }

$redist = $nativeBuild.VcRedistDirectory
if (-not $redist -or -not (Test-Path -LiteralPath $redist -PathType Container)) {
    if (-not $nativeBuild.VcToolsVersion) { throw 'The selected MSVC toolset version is unknown.' }
    $redist = Join-Path $tools.VisualStudio ('VC/Redist/MSVC/' + $nativeBuild.VcToolsVersion)
}
$x64 = Join-Path $redist 'x64'
$crt = @(Get-ChildItem -LiteralPath $x64 -Directory -Filter 'Microsoft.VC*.CRT')
$openmp = @(Get-ChildItem -LiteralPath $x64 -Directory -Filter 'Microsoft.VC*.OpenMP')
if ($crt.Count -ne 1 -or $openmp.Count -ne 1) { throw "Could not find the retail x64 CRT and OpenMP: $x64" }
$nativeRedist = Join-Path $native 'redist'
New-Item -ItemType Directory -Path $nativeRedist | Out-Null
foreach ($file in (Get-ChildItem -LiteralPath $crt[0].FullName -File)) {
    if ($file.Name -match '^(msvcp140\w*|vcruntime140\w*|concrt140|vccorlib140)\.dll$') {
        Copy-Item -LiteralPath $file.FullName -Destination $nativeRedist
    }
}
Copy-Item -LiteralPath (Join-Path $openmp[0].FullName 'vcomp140.dll') -Destination $nativeRedist

$bin = Join-Path $native 'bin'
$binaries = [ordered]@{}
$actualBinaries = @(Get-ChildItem -LiteralPath $bin -File -Recurse | Where-Object Extension -in '.exe', '.dll', '.pyd')
foreach ($file in $actualBinaries) {
    if ($file.DirectoryName -ne $bin -or $file.Name -notin $plan.binaries) {
        throw "A native file is missing from the HIP distribution plan: $($file.FullName)"
    }
}
foreach ($name in $plan.binaries) {
    $path = Join-Path $bin $name
    $imports = @(Get-TinyStrataHipImports -ExecutablePath $path)
    if ($imports.Count -ne 1 -or $imports[0] -ne $plan.hip_runtime) {
        throw "$name does not import the pinned HIP runtime $($plan.hip_runtime)."
    }
    $listing = (& $inspector --offloading $path) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect HIP code objects: $name" }
    $actual = @([regex]::Matches($listing, '(?m)^hip-amdgcn-amd-amdhsa--(gfx[0-9a-f]+)(?::\S+)?\s+[^\r\n]+&size=[1-9][0-9]*\s*$') |
        ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
    if (Compare-Object $architectures $actual) {
        throw "$name does not contain code objects for exactly $archList. Found: $($actual -join ', ')."
    }
    Write-Host "$name native HIP code: $($actual -join ', ')"
    $binaries[$name] = [ordered]@{ architectures = $actual; sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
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

$runtime = Join-Path $native 'runtime'
foreach ($path in $runtimeFiles.Keys) {
    $destination = Join-Path $runtime $path
    New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $sdk $path) -Destination $destination
}
$runtimeBin = Join-Path $runtime 'bin'
foreach ($file in ($actualBinaries + @(Get-ChildItem -LiteralPath $runtimeBin -Filter '*.dll' -File))) {
    $imports = (& $inspector --coff-imports $file.FullName) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect PE imports: $($file.Name)" }
    foreach ($import in [regex]::Matches($imports, '(?im)^\s*Name: ((?:amdhip64|amd_comgr|hipblas|libhipblaslt|libtensilelite|origami|rocblas|rocsolver|rocm_kpack|msvcp140|vcruntime140|vcomp140|concrt140|vccorlib140)[\w-]*\.dll)\s*$')) {
        $name = $import.Groups[1].Value
        if (-not (Test-Path -LiteralPath (Join-Path $runtimeBin $name) -PathType Leaf) -and
            -not (Test-Path -LiteralPath (Join-Path $nativeRedist $name) -PathType Leaf)) {
            throw "A portable runtime dependency of $($file.Name) is missing: $name"
        }
    }
}
foreach ($component in @('amd_comgr', 'hipblas', 'hipblas-common', 'hipblaslt', 'rocblas', 'rocsolver')) {
    $noticeDirectory = Join-Path $native "share/licenses/AMD/$component"
    New-Item -ItemType Directory -Path $noticeDirectory -Force | Out-Null
    $notices = @(Get-ChildItem -LiteralPath (Join-Path $sdk "share/doc/$component") -Filter 'LICENSE*' -File)
    if (-not $notices.Count) { throw "Missing ROCm library notices: $component" }
    foreach ($notice in $notices) { Copy-Item -LiteralPath $notice.FullName -Destination $noticeDirectory }
}

$revision = & git -C $repository rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -notmatch '^[a-f0-9]{40}$') { throw 'Could not determine the source revision.' }
$receipt = [ordered]@{
    revision = $revision
    architectures = $architectures
    rocm = $plan.rocm
    binaries = $binaries
    qwen4_tools = $qwen4Tools
    runtime = $runtimeFiles
    runtime_wheels = $runtimeWheels
} | ConvertTo-Json -Depth 5
[IO.File]::WriteAllText((Join-Path $native 'hip-build.json'), $receipt, (New-Object Text.UTF8Encoding($false)))
