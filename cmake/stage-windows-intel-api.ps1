#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$NativeDirectory,
    [Parameter(Mandatory=$true)][string]$CacheDirectory,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$source = Split-Path -Parent $PSScriptRoot
. (Join-Path $source 'install.ps1') -BuildHelpersOnly
. (Join-Path $PSScriptRoot 'install-intel-runtime.ps1')
. (Join-Path $PSScriptRoot 'intel-runtime-package.ps1')

# GitHub run identity describes the portable Python/API checkout; the binaries
# come from the independently validated catalog releases listed for each profile.
$revision = (& git -C $source rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $revision -notmatch '^[a-f0-9]{40}$') { throw 'Cannot resolve the Intel package API source revision.' }
$catalogPath = Join-Path $PSScriptRoot 'intel-runtime-catalog.json'
$catalogHash = (Get-FileHash -LiteralPath $catalogPath -Algorithm SHA256).Hash.ToLowerInvariant()
$receipt = [ordered]@{
    schema = 1
    backend = 'sycl'
    api_revision = $revision
    native_source = 'pinned-intel-runtime-catalog'
    catalog_sha256 = $catalogHash
    profiles = [ordered]@{}
}
$payloads = [ordered]@{}
$profiles = @('b390-qwen36','b390-tiel-coder','b390-gemma4','b390-lfm25','b390-clover')
$catalog = Get-TinyStrataIntelRuntimeCatalog $catalogPath
if (@($catalog.artifacts | Where-Object profile -CEQ 'b390-qwen4').Count) { $profiles += 'b390-qwen4' }
foreach ($profile in $profiles) {
    $artifact = Get-TinyStrataIntelRuntimeArtifact -CatalogPath $catalogPath -Profile $profile
    $archive = [string]$artifact.sha256
    $payload = $archive + ':' + [string]$artifact.bundle_stage
    if ($null -ne $artifact.vision -and $artifact.vision -isnot [bool]) { throw "Invalid Intel vision declaration for $profile." }
    $hasVision = $artifact.vision -eq $true
    $nativeCommit = [string]$artifact.native_compile_commit
    if ($artifact.source_commit -notmatch '^[a-f0-9]{40}$' -or $nativeCommit -notmatch '^[a-f0-9]{40}$' -or
        ($hasVision -and ($artifact.encoder_source_commit -notmatch '^[a-f0-9]{40}$' -or
        $artifact.encoder_compile_commit -notmatch '^[a-f0-9]{40}$' -or $artifact.encoder_executable_sha256 -notmatch '^[a-f0-9]{64}$'))) {
        throw "The Intel runtime provenance is incomplete for $profile."
    }
    if ($hasVision -ne ($profile -ne 'b390-lfm25')) { throw "Unexpected Intel image support for $profile." }

    if (-not $payloads.Contains($payload)) { $payloads[$payload] = $artifact }
    $canonical = $payloads[$payload]
    foreach ($field in @('bytes','manifest_sha256','executable_sha256','vision','aot_target','native_compile_commit',
            'encoder_source_commit','encoder_compile_commit','encoder_executable_sha256')) {
        if ($canonical.$field -ne $artifact.$field) { throw "Intel catalog profile $profile disagrees with its shared payload." }
    }
    $entry = [ordered]@{
        artifact_id = $artifact.id
        model = $artifact.model
        stage = 'intel-stages/' + $canonical.profile
        aot_target = $artifact.aot_target
        source_commit = $artifact.source_commit
        native_compile_commit = $nativeCommit
        url = $artifact.url
        bytes = $artifact.bytes
        sha256 = $archive
        manifest_sha256 = $artifact.manifest_sha256
        executable_sha256 = $artifact.executable_sha256
        vision = $hasVision
    }
    if ($artifact.bundle_stage) { $entry.bundle_stage = $artifact.bundle_stage }
    if ($hasVision) {
        $entry.encoder_source_commit = $artifact.encoder_source_commit
        $entry.encoder_compile_commit = $artifact.encoder_compile_commit
        $entry.encoder_executable_sha256 = $artifact.encoder_executable_sha256
    }
    $receipt.profiles[$profile] = $entry
}
$receiptJson = $receipt | ConvertTo-Json -Depth 8
if ($DryRun) { Write-Output $receiptJson; return }

$root = [IO.Path]::GetFullPath($NativeDirectory).TrimEnd('\')
Assert-TinyStrataIntelUnlinkedPath $root
if ($root -eq [IO.Path]::GetPathRoot($root + '\').TrimEnd('\')) { throw 'Use a dedicated Intel native output directory.' }
$stages = Join-Path $root 'intel-stages'
$finalReceipt = Join-Path $root 'intel-build.json'
if ((Test-Path -LiteralPath $stages) -or (Test-Path -LiteralPath $finalReceipt)) {
    throw 'Choose an Intel native output directory without an existing intel-stages or intel-build.json.'
}
$privateRoot = Join-Path $root ('.intel-' + [Guid]::NewGuid().ToString('N'))
$privateStages = Join-Path $privateRoot 'intel-stages'
[void][IO.Directory]::CreateDirectory($privateRoot)
$moved = $false
try {
    foreach ($artifact in $payloads.Values) {
        Write-Host "Verifying Intel native runtime $($artifact.id)..."
        $runtime = Receive-TinyStrataIntelRuntime -CatalogPath $catalogPath -CacheRoot $CacheDirectory `
            -Profile $artifact.profile -StageDirectory (Join-Path $privateStages $artifact.profile)
        $plan = $runtime.Plan
        if ($plan.ManifestSha256 -ne $artifact.manifest_sha256 -or $plan.VisionEnabled -ne ($artifact.vision -eq $true)) {
            throw "Unexpected manifest or vision mode for Intel runtime $($artifact.id)."
        }
        if ($plan.VisionEnabled) {
            $encoder = @($plan.Files | Where-Object RelativePath -CEQ 'tinystrata-vision.exe')
            if ($encoder.Count -ne 1 -or $encoder[0].Sha256 -ne $artifact.encoder_executable_sha256 -or
                $plan.Manifest.VisionEncoder.EncoderCompileCommit -ne $artifact.encoder_compile_commit) {
                throw "Intel vision encoder provenance does not match $($artifact.id)."
            }
        }
    }
    $pending = Join-Path $privateRoot 'intel-build.json'
    [IO.File]::WriteAllText($pending, $receiptJson + "`n", (New-Object Text.UTF8Encoding($false)))
    [IO.Directory]::Move($privateStages, $stages)
    $moved = $true
    [IO.File]::Move($pending, $finalReceipt)
    Write-Host "Staged $($receipt.profiles.Count) Intel model profiles from $($payloads.Count) verified runtime stages in $root"
} catch {
    if ($moved) { [IO.Directory]::Move($stages, $privateStages) }
    throw
} finally {
    # This is exclusively the invocation's new private directory, not a cache
    # or existing package directory. Verify its parent before recursive removal.
    Assert-TinyStrataIntelUnlinkedPath $privateRoot
    if ((Split-Path -Parent $privateRoot) -ne $root) { throw 'Invalid private Intel staging directory.' }
    Remove-Item -LiteralPath $privateRoot -Recurse -Force
}
