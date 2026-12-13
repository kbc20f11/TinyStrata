#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$NativeDirectory,
    [Parameter(Mandatory=$true)][string]$StageDirectory,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSHOME 'Modules\Microsoft.PowerShell.Utility')
$source = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'install-intel-runtime.ps1')

$revision = (& git -C $source rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $revision -cnotmatch '^[a-f0-9]{40}$') { throw 'Cannot resolve the Intel package API source revision.' }
$root = [IO.Path]::GetFullPath($NativeDirectory).TrimEnd('\')
$stages = [IO.Path]::GetFullPath($StageDirectory).TrimEnd('\')
if ($stages -ne (Join-Path $root 'intel-stages')) { throw 'Build the four Intel stages directly under NativeDirectory\intel-stages.' }
$models = [ordered]@{
    'b390-qwen36' = 'qwen3.6-35b-a3b'
    'b390-tiel-coder' = 'tiel-coder-35b-a3b'
    'b390-gemma4' = 'gemma-4-26b-a4b-it'
    'b390-lfm25' = 'lfm2.5-24b-a2b'
    'b390-clover' = 'clover-35b-a3b-preview'
    'b390-qwen4' = 'qwen4-35b-a3b'
}
$receipt = [ordered]@{
    schema = 1
    backend = 'sycl'
    revision = $revision
    api_revision = $revision
    native_source = 'source-build'
    profiles = [ordered]@{}
}
# Tiel and Clover use the same native engine, vision encoder and DLLs as Qwen3.6.
foreach ($profile in $models.Keys) {
    $stage = if ($profile -in @('b390-tiel-coder','b390-clover')) { 'b390-qwen36' } else { $profile }
    $receipt.profiles[$profile] = [ordered]@{
        model = $models[$profile]
        stage = 'intel-stages/' + $stage
        aot_target = 'intel_gpu_ptl_h'
        native_compile_commit = $revision
        vision = $stage -ne 'b390-lfm25'
    }
}
if ($DryRun) { $receipt | ConvertTo-Json -Depth 5; return }

$buildPath = Join-Path $stages 'build.json'
$finalReceipt = Join-Path $root 'intel-build.json'
Assert-TinyStrataIntelUnlinkedPath $buildPath
if (Test-Path -LiteralPath $finalReceipt) { throw 'Choose an Intel output directory without an existing intel-build.json.' }
$build = Get-Content -LiteralPath $buildPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($build.schema -ne 1 -or $build.revision -cne $revision -or $build.aot_target -cne 'intel_gpu_ptl_h' -or
    @($build.manifests.PSObject.Properties).Count -ne 4) {
    throw 'Expected a B390 source build of all four Intel engines at the API revision.'
}

$verified = @{}
foreach ($entry in $receipt.profiles.Values) {
    $stage = Split-Path -Leaf $entry.stage
    if (-not $verified.ContainsKey($stage)) {
        $plan = Get-TinyStrataIntelStagePlan -StageDirectory (Join-Path $stages $stage)
        $manifest = $plan.Manifest
        if ($build.manifests.$stage -cne $plan.ManifestSha256 -or
            $manifest.native_compile_commit -cne $revision -or $manifest.staging_source_commit -cne $revision -or
            $plan.VisionEnabled -ne $entry.vision -or [bool]$manifest.Qwen4Tools -ne ($stage -eq 'b390-qwen4')) {
            throw "Intel stage $stage does not match the current source build."
        }
        if ($entry.vision -and ($manifest.VisionEncoder.EncoderCompileCommit -cne $revision -or
                $manifest.encoder_compile_commit -cne $revision)) {
            throw "The vision encoder in $stage was not built from the API revision."
        }
        $verified[$stage] = $plan
    }
    $plan = $verified[$stage]
    $entry.manifest_sha256 = $plan.ManifestSha256
    $entry.executable_sha256 = ($plan.Files | Where-Object RelativePath -CEQ 'tinystrata-intel.exe').Sha256
    if ($entry.vision) {
        $entry.encoder_compile_commit = $revision
        $entry.encoder_executable_sha256 = ($plan.Files | Where-Object RelativePath -CEQ 'tinystrata-vision.exe').Sha256
    }
}

$receiptJson = $receipt | ConvertTo-Json -Depth 5
[IO.File]::WriteAllText($finalReceipt, $receiptJson + "`n", (New-Object Text.UTF8Encoding($false)))
Write-Host "Verified $($receipt.profiles.Count) Intel model profiles from $($verified.Count) source builds at $revision."
