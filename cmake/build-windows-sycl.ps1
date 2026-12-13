#Requires -Version 5.1
# Produce the four native B390 stages shared by the six Windows model profiles.
# This path builds from the checkout. It never fetches a released Intel runtime.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$BuildDirectory,
    [Parameter(Mandatory=$true)][string]$StageDirectory,
    [string]$OneApiRoot = 'C:\Program Files (x86)\Intel\oneAPI',
    [string]$LevelZeroRoot = $env:TINYSTRATA_LEVEL_ZERO_ROOT,
    [ValidateRange(1, 32)][int]$Parallel = 2,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Utility')
$repo = Split-Path -Parent $PSScriptRoot
$build = [IO.Path]::GetFullPath($BuildDirectory).TrimEnd('\')
$stage = [IO.Path]::GetFullPath($StageDirectory).TrimEnd('\')
if ($build -eq $stage) { throw 'Use separate native build and staging directories.' }
$engines = [ordered]@{
    'b390-qwen36' = 'tinystrata-intel'
    'b390-gemma4' = 'tinystrata-intel-gemma4'
    'b390-lfm25'  = 'tinystrata-intel-lfm2'
    'b390-qwen4'  = 'tinystrata-intel-qwen4'
}
$aot = 'intel_gpu_ptl_h'
$options = @(
    '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_C_COMPILER=icx', '-DCMAKE_CXX_COMPILER=icx',
    '-DTINYSTRATA_BACKEND=SYCL', "-DTINYSTRATA_INTEL_AOT_TARGET=$aot",
    '-DTINYSTRATA_INTEL_MKL=ON', '-DTINYSTRATA_INTEL_INT8_XMX=ON', '-DTINYSTRATA_INTEL_NPU=OFF',
    '-DTINYSTRATA_VISION=ON', '-DTINYSTRATA_QWEN4=ON', '-DTINYSTRATA_INKLING2=OFF'
)
if ($DryRun) {
    [ordered]@{
        backend = 'sycl'; aot_target = $aot; engines = $engines; vision = 'tinystrata-vision'
        configure = $options; parallel = $Parallel; stage_directory = $stage
    } | ConvertTo-Json -Depth 4
    return
}

function Get-CleanIntelRevision {
    $head = git -C $repo rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $head -cnotmatch '^[0-9a-f]{40}$') { throw 'Unknown Intel source revision.' }
    $changes = git -C $repo status --porcelain --untracked-files=normal
    if ($LASTEXITCODE -ne 0 -or $changes) { throw 'Use a clean checkout for Intel release builds.' }
    return $head
}

function Write-IntelJson($Path, $Value) {
    [IO.File]::WriteAllText($Path, ($Value | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding($false)))
}

function Write-EncoderReceipt($Encoder, $Path, $Revision) {
    # Read the same static metadata as --capabilities, without loading the
    # executable or requiring an Intel graphics driver on the hosted runner.
    $image = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($Encoder))
    $start = $image.IndexOf('"llama_base_commit":', [StringComparison]::Ordinal)
    if ($start -lt 0) { throw 'The Intel vision executable has no source metadata.' }
    $end = $image.IndexOf([char]0, $start)
    if ($end -lt 0 -or $end - $start -gt 65536) { throw 'Invalid Intel vision source metadata.' }
    $receipt = ('{' + $image.Substring($start, $end - $start) + '}') | ConvertFrom-Json
    if ($receipt.encoder_compile_commit -cne $Revision -or $receipt.encoder_source_dirty -ne $false) {
        throw 'The Intel vision executable does not match the clean source revision.'
    }
    $receipt | Add-Member -NotePropertyName backend -NotePropertyValue 'sycl'
    $receipt | Add-Member -NotePropertyName executable_sha256 -NotePropertyValue (Get-FileHash -LiteralPath $Encoder).Hash.ToLowerInvariant()
    Write-IntelJson $Path $receipt
}

$revision = Get-CleanIntelRevision
. (Join-Path $PSScriptRoot 'install-intel-runtime.ps1')
foreach ($path in @($build, $stage)) {
    Assert-TinyStrataIntelUnlinkedPath $path
    if ((Test-Path -LiteralPath $path) -and
        (-not (Test-Path -LiteralPath $path -PathType Container) -or @(Get-ChildItem -LiteralPath $path -Force).Count)) {
        throw "Use an empty Intel build or staging directory: $path"
    }
}
if (-not $LevelZeroRoot) { throw 'Set TINYSTRATA_LEVEL_ZERO_ROOT to the Windows Level Zero SDK.' }
$zeLib = Join-Path $LevelZeroRoot 'lib\ze_loader.lib'
$zeInclude = Join-Path $LevelZeroRoot 'include'
$setvars = Join-Path $OneApiRoot 'setvars.bat'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -ne 0 -or -not $vs) { throw 'Visual Studio C++ tools are required.' }
$vsDev = Join-Path $vs 'Common7\Tools\VsDevCmd.bat'
foreach ($file in @($vsDev, $setvars, $zeLib, (Join-Path $zeInclude 'level_zero\ze_api.h'))) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing Intel build dependency: $file" }
}
$command = 'call "{0}" -arch=x64 -host_arch=x64 >nul && call "{1}" --force >nul && set' -f $vsDev, $setvars
$variables = & $env:ComSpec /d /s /c $command
if ($LASTEXITCODE -ne 0) { throw 'Failed to initialize oneAPI and MSVC.' }
foreach ($line in $variables) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
$env:Path = (Join-Path $OneApiRoot 'ocloc\latest\bin') + ';' + $env:Path
$options += @("-DTINYSTRATA_LEVEL_ZERO_INCLUDE_DIR:PATH=$zeInclude", "-DTINYSTRATA_LEVEL_ZERO_LIBRARY:FILEPATH=$zeLib",
    "-DTINYSTRATA_INTEL_OCLOC_EXECUTABLE:FILEPATH=$((Get-Command ocloc.exe).Source)",
    "-DCMAKE_MT:FILEPATH=$((Get-Command mt.exe).Source)", "-DGIT_EXECUTABLE:FILEPATH=$((Get-Command git.exe).Source)")
& cmake -S $repo -B $build @options
if ($LASTEXITCODE -ne 0) { throw 'Intel B390 configuration failed.' }

# Select CPU-only policy tests. Build the large SYCL targets separately so
# vision and the nested q4_lite AOT linker never run at the same time.
$tests = @('intel_memory_policy','intel_context_policy','intel_moe_route_policy','intel_graph_visibility',
    'intel_speculative_distribution','intel_draft_vocabulary','intel_turn_checkpoint','intel_clover_causal',
    'intel_gemma_prefix','intel_lfm_turn_checkpoint','intel_lfm_model','intel_qwen_vision',
    'intel_clover_vision_workspace_policy','intel_gemma_vision_policy','intel_vision_protocol')
$targets = @($tests | ForEach-Object { $_ + '_test' })
& cmake --build $build --parallel $Parallel --target @targets
if ($LASTEXITCODE -ne 0) { throw 'Intel policy test build failed.' }
& ctest --test-dir $build --output-on-failure --no-tests=error -R ('^(' + ($tests -join '|') + ')$')
if ($LASTEXITCODE -ne 0) { throw 'Intel policy tests failed.' }
foreach ($target in @($engines.Values) + 'tinystrata-vision') {
    & cmake --build $build --parallel $Parallel --target $target
    if ($LASTEXITCODE -ne 0) { throw "Intel build failed for $target." }
}
$install = Join-Path $build 'qwen4-install'
& cmake --install $build --prefix $install --component IntelQwen4
if ($LASTEXITCODE -ne 0) { throw 'Intel Qwen4 tools and license staging failed.' }
$vision = Join-Path $build 'tinystrata-vision.exe'
$visionReceipt = Join-Path $build 'vision-source.json'
Write-EncoderReceipt $vision $visionReceipt $revision

# Only release x64 CRT and OpenMP DLLs from the selected VS redist tree.
$vc = Join-Path $build 'vc-redist'
[void][IO.Directory]::CreateDirectory($vc)
foreach ($part in @('CRT','OpenMP')) {
    $dirs = @(Get-ChildItem -LiteralPath (Join-Path $env:VCToolsRedistDir 'x64') -Directory -Filter "Microsoft.VC*.$part")
    if ($dirs.Count -ne 1) { throw "Missing or ambiguous x64 $part redistributable." }
    Get-ChildItem -LiteralPath $dirs[0].FullName -File -Filter '*.dll' | Copy-Item -Destination $vc
}
$vcNotice = Join-Path $vc 'redistribution.txt'
$vcVersion = (Get-Item -LiteralPath (Join-Path $vc 'msvcp140.dll')).VersionInfo.FileVersion
[IO.File]::WriteAllText($vcNotice, "Microsoft Visual C++ $vcVersion release x64 CRT and OpenMP redistributables. Copyright Microsoft Corporation. All rights reserved. These binaries are not covered by the TinyStrata MIT license.")

$manifestHashes = [ordered]@{}
foreach ($name in $engines.Keys) {
    $inputDir = Join-Path $build $name
    [void][IO.Directory]::CreateDirectory($inputDir)
    $exe = Join-Path $inputDir 'tinystrata-intel.exe'
    Copy-Item -LiteralPath (Join-Path $build ($engines[$name] + '.exe')) -Destination $exe
    $argsForStage = @{
        ExecutablePath = $exe; Destination = Join-Path $stage $name
        CompilerRoot = Join-Path $OneApiRoot 'compiler\latest'
        MklRoot = Join-Path $OneApiRoot 'mkl\latest'; TbbRoot = Join-Path $OneApiRoot 'tbb\latest'
        TcmRoot = Join-Path $OneApiRoot 'tcm\latest'; UmfRoot = Join-Path $OneApiRoot 'umf\latest'
        VcRuntimeDirectory = $vc; VcRedistributionNotice = $vcNotice; LevelZeroImportLibrary = $zeLib
    }
    if ($name -ne 'b390-lfm25') {
        $argsForStage.VisionEncoder = $vision
        $argsForStage.VisionBuildReceipt = $visionReceipt
    }
    if ($name -eq 'b390-qwen4') {
        $argsForStage.Qwen4ToolsDirectory = Join-Path $install 'bin\qwen4-tools'
        $argsForStage.Qwen4LicenseDirectory = Join-Path $install 'share\licenses\TinyStrata\strata-qwen4'
    }
    $manifestPath = & (Join-Path $PSScriptRoot 'stage-intel-runtime.ps1') @argsForStage
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $manifest | Add-Member -NotePropertyName native_compile_commit -NotePropertyValue $revision
    $manifest | Add-Member -NotePropertyName staging_source_commit -NotePropertyValue $revision
    if ($manifest.VisionEnabled) { $manifest | Add-Member -NotePropertyName encoder_compile_commit -NotePropertyValue $revision }
    Write-IntelJson $manifestPath $manifest
    $manifestHashes[$name] = (Get-FileHash -LiteralPath $manifestPath).Hash.ToLowerInvariant()
}
if ((Get-CleanIntelRevision) -cne $revision) { throw 'Intel source changed during the build.' }
Write-IntelJson (Join-Path $stage 'build.json') ([ordered]@{
    schema = 1; revision = $revision; aot_target = $aot; manifests = $manifestHashes
})
