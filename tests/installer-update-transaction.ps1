#Requires -Version 5.1
<# Pure fixture update transactions; no native executable, GPU, download or real installation is started. #>
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'installer-hip-runtime.ps1')
foreach ($name in @('Invoke-TinyStrataInstaller', 'Get-TinyStrataConfig', 'Get-TinyStrataModelFamily', 'Restore-TinyStrataSource', 'Assert-TinyStrataInstallationIdle', 'New-TinyStrataNativeGeneration', 'Remove-TinyStrataNativeGeneration', 'Get-TinyStrataPrivateHipDirectory', 'Enter-TinyStrataInstallationGuard', 'Exit-TinyStrataInstallationGuard', 'Backup-TinyStrataPython', 'Complete-TinyStrataPythonTransaction', 'Get-TinyStrataApiSourceFingerprint', 'Test-TinyStrataRunningApiCurrent', 'Get-TinyStrataRunningApiProfiles', 'Test-TinyStrataInferenceReady', 'Test-TinyStrataQwen4Architectures')) {
    $definition = $runtimeAst.Find({param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name}, $true)
    if (-not $definition) { throw "Missing function $name" }
    Invoke-Expression $definition.Extent.Text
}
$transactionRoot = Join-Path ([IO.Path]::GetTempPath()) ('tinystrata-update-test-' + [Guid]::NewGuid().ToString('N'))
$script:fixtureProcesses = @()
$script:fixtureFailure = ''
$script:fixtureEvents = @()
$script:fixtureNativeChanged = $false
$originalTransactionToken = [Environment]::GetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', 'Process')
function Test-TinyStrataSource { param($Directory) return (Test-Path -LiteralPath $Directory -PathType Container) }
function Get-TinyStrataBackend {param($Requested,$Configuration) return 'hip'}
function Get-TinyStrataSavedProcess {param($StatePath,$ConfigPath,$SourcePath,$ApiPort) return $null}
function Get-CimInstance {param($ClassName,$ErrorAction) return $script:fixtureProcesses}
function Initialize-TinyStrataSource {
    param($SourceRoot,$CacheRoot,[switch]$Refresh,$Revision)
    $backup = $SourceRoot + '.previous'
    [IO.Directory]::Move($SourceRoot, $backup)
    Write-RuntimeFixture $SourceRoot 'revision.txt' 'new-source'
    $script:fixtureNativeChanged = $true
    return [pscustomobject]@{ SourceRoot=$SourceRoot; Backup=$backup }
}
function Get-TinyStrataSourceFingerprint { param($Directory,[switch]$NativeOnly) return 'fixture-native-fingerprint' }
function Test-TinyStrataNativeBuildStamp {
    param($Directory,$Fingerprint,$Backend)
    return -not $script:fixtureNativeChanged
}
function Write-TinyStrataNativeBuildStamp { param($Directory,$SourceRoot,$Backend) }
function Stop-TinyStrataOwnedServicesForUpdate { param($SourceRoot,$WorkRoot) return $null }
function Restore-TinyStrataOwnedServicesAfterUpdate { param($Snapshot,$SourceRoot,$WorkRoot,[switch]$NoBrowser) }
function Initialize-TinyStrataPython {
    param($WorkRoot,$SourceRoot,$CacheRoot,$Transaction)
    if ($script:fixtureScenario -like 'venv-*') {
        $venv=Join-Path $WorkRoot 'runtime\.venv'
        Backup-TinyStrataPython -VenvRoot $venv -Transaction $Transaction
        Write-RuntimeFixture $venv 'requirements-sentinel.txt' 'new-pip-dependencies'
    }
    return 'Invoke-FixturePython'
}
function Ensure-TinyStrataHipToolkit {param($DestinationDirectory,$Python,$Directory,$Architectures) return $script:fixtureSdk}
function Get-TinyStrataHipArchitectures {param($Directory,$Requested) return 'gfx1200'}
function Get-TinyStrataHipRuntimeDirectories {param($Directory) return @($Directory)}
function Test-TinyStrataEngineBackend {param($ExecutablePath,$SearchDirectories,$Backend) return $true}
function Test-TinyStrataVisionBackend {param($ExecutablePath,$SearchDirectories,$Backend) return $true}
function Ensure-TinyStrataBuildTools {param($CacheDirectory)}
function Invoke-TinyStrataPortableBuild {
    param($SourceDirectory,$BuildDirectory,$Backend,$HipDirectory,$HipArchitectures,[switch]$Clean)
    $script:fixtureEvents += ('build:' + $BuildDirectory)
    if ($Clean) { throw 'A staged update must not clean a previous build' }
    if ($script:fixtureFailure -eq 'build') { throw 'fixture build failure' }
    foreach ($name in @('tinystrata.exe','tinystrata-lfm2.exe','tinystrata-gemma4.exe','tinystrata-vision.exe')) { Write-RuntimeFixture $BuildDirectory $name 'new-native' }
    return [pscustomobject]@{Exe=(Join-Path $BuildDirectory 'tinystrata.exe')}
}
function Invoke-FixturePython {
    $configIndex = [Array]::IndexOf($args, '--config')
    $exeIndex = [Array]::IndexOf($args, '--exe')
    $path = [string]$args[$configIndex + 1]
    $guard = Get-Content -LiteralPath (Join-Path $script:fixtureWork '.tinystrata-installing.json') -Raw | ConvertFrom-Json
    Assert-Runtime ($guard.token -eq [Environment]::GetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', 'Process')) 'configure-only child receives only its owner transaction token'
    $script:fixtureEvents += 'configure'
    if ($script:fixtureFailure -eq 'configure') { $global:LASTEXITCODE=1; return }
    $cfg = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    $cfg.exe = [string]$args[$exeIndex + 1]
    $cfg.lib_dirs = @($script:fixtureSdk)
    [IO.File]::WriteAllText($path, ($cfg | ConvertTo-Json -Depth 5), (New-Object Text.UTF8Encoding($false)))
    $global:LASTEXITCODE=0
}
function Start-Process { throw 'A fixture must never start a real process' }
try {
    foreach ($scenario in @('configure', 'build', 'updated-configure', 'publish', 'success', 'venv-build', 'venv-success')) {
        $root = Join-Path $transactionRoot $scenario
        $source = Join-Path $root 'source'
        $work = Join-Path $root 'work'
        $script:fixtureWork=$work
        $script:fixtureScenario=$scenario
        $oldEngine = Join-Path $work 'build-hip'
        $oldSdk = Join-Path $root 'sdk-A'
        $script:fixtureSdk = Join-Path $root 'sdk-B'
        $script:fixtureEvents=@()
        $script:fixtureNativeChanged=$false
        $script:fixtureFailure = if ($scenario -eq 'updated-configure') { 'configure' } elseif ($scenario -eq 'venv-build') { 'build' } elseif ($scenario -in @('success','publish','venv-success')) { '' } else { $scenario }
        Write-RuntimeFixture $source 'revision.txt' 'old-source'
        New-RuntimeSdk $oldSdk
        New-RuntimeSdk $script:fixtureSdk
        Write-RuntimeFixture $script:fixtureSdk 'amdhip64_7.dll' 'MZ sdk-B rocm_kpack.dll amd_comgr.dll'
        foreach ($name in @('tinystrata.exe','tinystrata-lfm2.exe','tinystrata-gemma4.exe','tinystrata-vision.exe')) { Write-RuntimeFixture $oldEngine $name 'old-native' }
        Install-TinyStrataHipRuntime @($oldSdk) $oldEngine
        $oldRuntimeHash = (Get-FileHash -LiteralPath (Join-Path $oldEngine 'amdhip64_7.dll')).Hash
        $oldManifest = [IO.File]::ReadAllText((Join-Path $oldEngine '.tinystrata-hip-runtime.json'))
        $configDir = Join-Path $work 'runtime\.tinystrata'
        $configPath = Join-Path $configDir 'config.json'
        [IO.Directory]::CreateDirectory($configDir) | Out-Null
        $oldCfg = [ordered]@{backend='hip';port=18080;exe=(Join-Path $oldEngine 'tinystrata.exe');lib_dirs=@($oldSdk)}
        [IO.File]::WriteAllText($configPath, ($oldCfg | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
        $oldConfigText = [IO.File]::ReadAllText($configPath)
        Write-RuntimeFixture (Join-Path $work 'runtime\.venv') 'requirements-sentinel.txt' 'old-pip-dependencies'
        [Environment]::SetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', 'preexisting-parent-token', 'Process')
        $configLock = if ($scenario -eq 'publish') { [IO.File]::Open($configPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read) } else { $null }
        $failed = $false
        try {
            Invoke-TinyStrataInstaller -SourceDirectory $source -WorkingDirectory $work -ApiPort 18080 -DoNotStart $true -DoNotDownload $true -InspectOnly $false -BuildAgain $false -RefreshSource ($scenario -in @('build','updated-configure','venv-build')) -Backend hip -HipDirectory $script:fixtureSdk
        } catch {
            $failed=$true
            if ($scenario -ne 'publish' -and $_.Exception.Message -notlike '*fixture build failure*' -and $_.Exception.Message -notlike '*configuration failed*') { throw }
        } finally { if ($configLock) { $configLock.Dispose() } }
        Assert-Runtime ($failed -eq ($scenario -notin @('success','venv-success'))) "$scenario transaction result"
        Assert-Runtime ([Environment]::GetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', 'Process') -eq 'preexisting-parent-token') "$scenario restores the parent token"
        Assert-Runtime (-not (Test-Path -LiteralPath (Join-Path $work '.tinystrata-installing.json'))) "$scenario releases and removes the installation guard"
        $expectedDependencies=if($scenario -eq 'venv-success'){'new-pip-dependencies'}else{'old-pip-dependencies'}
        Assert-Runtime ([IO.File]::ReadAllText((Join-Path $work 'runtime\.venv\requirements-sentinel.txt')) -eq $expectedDependencies) "$scenario keeps Python dependencies coherent with the published config"
        Assert-Runtime (@(Get-ChildItem -LiteralPath (Join-Path $work 'runtime') -Directory -Filter '.venv.rollback-*').Count -eq 0) "$scenario removes finished Python snapshots"
        Assert-Runtime ((Get-FileHash -LiteralPath (Join-Path $oldEngine 'amdhip64_7.dll')).Hash -eq $oldRuntimeHash -and [IO.File]::ReadAllText((Join-Path $oldEngine '.tinystrata-hip-runtime.json')) -eq $oldManifest) "$scenario preserves the previous core/manifest"
        Assert-Runtime ([IO.File]::ReadAllText((Join-Path $oldEngine 'tinystrata.exe')) -eq 'old-native') "$scenario never cleans or overwrites previous native binaries"
        Assert-Runtime (@(Get-ChildItem -LiteralPath $configDir -Filter '*.prepare-*' -File).Count -eq 0) "$scenario cleans unpublished config files"
        if ($failed) {
            Assert-Runtime ([IO.File]::ReadAllText($configPath) -eq $oldConfigText) "$scenario retains the old config"
            Assert-Runtime ([IO.File]::ReadAllText((Join-Path $source 'revision.txt')) -eq 'old-source') "$scenario restores previous sources"
            Assert-Runtime (@(Get-ChildItem -LiteralPath (Join-Path $work 'native') -Directory -ErrorAction SilentlyContinue).Count -eq 0) "$scenario removes the unpublished generation"
        } else {
            $published = Get-TinyStrataConfig $configPath
            Assert-Runtime ($published.exe -ne $oldCfg.exe -and $published.lib_dirs[0] -eq $script:fixtureSdk) 'successful SDK switch publishes the new generation and SDK together'
            $publishedManifest = Get-Content -LiteralPath (Join-Path (Split-Path -Parent $published.exe) '.tinystrata-hip-runtime.json') -Raw | ConvertFrom-Json
            Assert-Runtime ($publishedManifest.lib_dirs[0] -eq [IO.Path]::GetFullPath($script:fixtureSdk)) 'successful generation pins SDK B math and core'
            Assert-Runtime (-not (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $published.exe) 'unrelated.dll'))) 'generation never copies unrelated SDK binaries'
        }
    }
    # The check covers other model families, resident vision and the UI before mutation.
    foreach ($process in @(
        [pscustomobject]@{Name='python.exe';ProcessId=41;ExecutablePath='';CommandLine="python -m serve.server --config $transactionRoot\work\runtime\.tinystrata\config-clover.json"},
        [pscustomobject]@{Name='tinystrata-vision.exe';ProcessId=42;ExecutablePath="$transactionRoot\work\native\hip-old\tinystrata-vision.exe";CommandLine=''},
        [pscustomobject]@{Name='python.exe';ProcessId=43;ExecutablePath='';CommandLine="python $transactionRoot\source\ui\launch.py --work-dir $transactionRoot\work"}
    )) {
        $script:fixtureProcesses=@($process)
        Assert-RuntimeThrows { Assert-TinyStrataInstallationIdle -SourceRoot "$transactionRoot\source" -WorkRoot "$transactionRoot\work" } 'Stop TinyStrata'
    }
    $script:fixtureProcesses=@([pscustomobject]@{Name='python.exe';ProcessId=44;ExecutablePath='';CommandLine='python C:\another-install\ui\launch.py'})
    Assert-TinyStrataInstallationIdle -SourceRoot "$transactionRoot\source" -WorkRoot "$transactionRoot\work"
    Assert-Runtime $true 'another installation is left alone'

    # A normal local rerun after a source update must enter the same transaction
    # as an explicit update. Keep the process and hardware boundaries mocked.
    function Get-TinyStrataSavedProcess {
        param($StatePath,$ConfigPath,$SourcePath,$ApiPort)
        if ($ConfigPath -eq $script:fixtureSecondaryConfig -and $ApiPort -eq 18080) { return $script:fixtureSecondaryServer }
        if ($ConfigPath -eq $script:fixtureConfig -and $ApiPort -eq $script:fixturePort) { return $script:fixtureServer }
    }
    function Get-NetTCPConnection { if ($script:fixtureServer) { [pscustomobject]@{OwningProcess=$script:fixtureServer.Id} } }
    function Test-TinyStrataPortOwner { param($ApiPort,$RootProcessId) return $true }
    function Stop-TinyStrataOwnedServicesForUpdate {
        Assert-Runtime (Test-Path -LiteralPath (Join-Path $script:fixtureWork '.tinystrata-installing.json')) 'automatic restart takes the installation guard before stopping'
        if ($script:fixtureScenario -eq 'busy') { throw 'fixture API is busy' }
        $script:fixtureEvents += 'stop'
        $script:fixtureServer = $null
        $profile = [pscustomobject]@{ Family=$script:fixtureFamily; Config=$script:fixtureConfig; Port=$script:fixturePort }
        $primary = if ($script:fixtureSecondaryServer) {
            $script:fixtureSecondaryServer = $null
            [pscustomobject]@{ Family='qwen36'; Config=$script:fixtureSecondaryConfig; Port=18080 }
        } else { $profile }
        return [pscustomobject]@{ Stopped=$true; Api=$primary; Apis=@($primary, $profile) }
    }
    function Restore-TinyStrataOwnedServicesAfterUpdate { $script:fixtureEvents += 'restore' }
    function Start-Process {
        param($FilePath,$ArgumentList,$WorkingDirectory,$WindowStyle,$RedirectStandardOutput,$RedirectStandardError,[switch]$PassThru)
        Assert-Runtime ($ArgumentList -eq ('-B -m serve.server --engine tinystrata --config "{0}" --port {1}' -f $script:fixtureConfig, $script:fixturePort)) 'restart preserves the matched profile and custom port'
        $script:fixtureEvents += 'start'
        $script:fixtureServer = [pscustomobject]@{ Id=52; HasExited=$false; StartTime=[DateTime]::Now }
        $script:fixtureServer | Add-Member -MemberType ScriptMethod -Name Refresh -Value {}
        return $script:fixtureServer
    }
    function Invoke-TinyStrataApi {
        param($BaseUrl,$Path,$Method,$Headers)
        if ($Path -ne '/health') { throw "Unexpected model download or API call: $Path" }
        return [pscustomobject]@{ status='ok'; loaded=$true; images=$true }
    }
    foreach ($case in @('unchanged','api-only','native','busy','gemma-current','gemma-update','gemma-beside-qwen')) {
        $root = Join-Path $transactionRoot ('local-' + $case)
        $source = Join-Path $root 'source'
        $work = Join-Path $root 'work'
        $script:fixtureWork = $work
        $script:fixtureScenario = $case
        $script:fixtureEvents = @()
        $script:fixtureFailure = ''
        $script:fixtureNativeChanged = $case -in @('native','busy','gemma-update','gemma-beside-qwen')
        $script:fixtureFamily = if ($case -like 'gemma-*') { 'gemma4' } else { 'qwen36' }
        $script:fixturePort = if ($case -like 'gemma-*') { 19082 } else { 18080 }
        $family = Get-TinyStrataModelFamily -Name $script:fixtureFamily
        $configRoot = Join-Path $work 'runtime\.tinystrata'
        $script:fixtureConfig = Join-Path $configRoot $family.ConfigFile
        $script:fixtureSecondaryConfig = $null
        $script:fixtureSecondaryServer = $null
        Write-RuntimeFixture $source '.git' 'gitdir: private test checkout'
        Write-RuntimeFixture $source 'run.py' 'fixture run.py'
        Write-RuntimeFixture $source 'requirements.txt' 'fixture requirements'
        Write-RuntimeFixture (Join-Path $source 'serve') 'server.py' 'installed API version'
        $fingerprint = Get-TinyStrataApiSourceFingerprint -SourceRoot $source
        if ($case -eq 'api-only') { Write-RuntimeFixture (Join-Path $source 'serve') 'server.py' 'new API version after git pull' }
        $script:fixtureServer = [pscustomobject]@{ Id=51; HasExited=$false; TinyStrataApiSourceFingerprint=$fingerprint }
        $oldEngine = Join-Path $work 'build-hip'
        foreach ($name in @('tinystrata.exe','tinystrata-lfm2.exe','tinystrata-gemma4.exe','tinystrata-vision.exe')) { Write-RuntimeFixture $oldEngine $name 'old-native' }
        Install-TinyStrataHipRuntime @($script:fixtureSdk) $oldEngine
        $oldExe = Join-Path $oldEngine $family.NativeFile
        $stamp = @{ schema=2; backend='hip'; source_fingerprint=$(if ($script:fixtureNativeChanged) { 'old-native-fingerprint' } else { 'fixture-native-fingerprint' });
                   files=@{}; build_inputs=@{complete=$false} }
        $stamp.files[$family.NativeFile] = (Get-FileHash -LiteralPath $oldExe -Algorithm SHA256).Hash
        Write-RuntimeFixture $oldEngine '.tinystrata-native-build.json' ($stamp | ConvertTo-Json -Depth 4)
        $oldCfg = [ordered]@{backend='hip';port=$script:fixturePort;exe=$oldExe;lib_dirs=@($script:fixtureSdk)} | ConvertTo-Json
        Write-RuntimeFixture $configRoot $family.ConfigFile $oldCfg
        Write-RuntimeFixture (Join-Path $work 'runtime') $family.StateFile (@{ config=$script:fixtureConfig; port=$script:fixturePort } | ConvertTo-Json)
        if ($case -eq 'gemma-beside-qwen') {
            $script:fixtureSecondaryConfig = Join-Path $configRoot 'config.json'
            $script:fixtureSecondaryServer = [pscustomobject]@{ Id=50; HasExited=$false; TinyStrataApiSourceFingerprint=$fingerprint }
            $currentEngine = Join-Path $work 'current-qwen'
            Write-RuntimeFixture $currentEngine 'tinystrata.exe' 'current Qwen engine'
            $currentExe = Join-Path $currentEngine 'tinystrata.exe'
            $stamp.source_fingerprint = 'fixture-native-fingerprint'
            $stamp.files['tinystrata.exe'] = (Get-FileHash -LiteralPath $currentExe -Algorithm SHA256).Hash
            Write-RuntimeFixture $currentEngine '.tinystrata-native-build.json' ($stamp | ConvertTo-Json -Depth 4)
            Write-RuntimeFixture $configRoot 'config.json' (@{backend='hip';port=18080;exe=$currentExe} | ConvertTo-Json)
            Write-RuntimeFixture (Join-Path $work 'runtime') 'server-state.json' (@{config=$script:fixtureSecondaryConfig;port=18080} | ConvertTo-Json)
        }
        Write-RuntimeFixture (Join-Path $work 'runtime\.tinystrata\model-files') 'model.gguf' 'keep cached model bytes'
        $argsForInstall = @{ SourceDirectory=$source; WorkingDirectory=$work; Backend='hip' }
        if ($case -eq 'busy') {
            Assert-RuntimeThrows { Invoke-TinyStrataInstaller @argsForInstall } 'fixture API is busy'
            Assert-Runtime ($script:fixtureServer.Id -eq 51 -and $script:fixtureEvents.Count -eq 0) 'busy API keeps its process and configuration'
        } else {
            Invoke-TinyStrataInstaller @argsForInstall
            $published = Get-TinyStrataConfig $script:fixtureConfig
            if ($case -in @('unchanged','gemma-current')) { Assert-Runtime ($script:fixtureServer.Id -eq 51 -and $script:fixtureEvents.Count -eq 0) 'same command reuses a current running API without reconfiguring' }
            else {
                Assert-Runtime ($script:fixtureServer.Id -eq 52 -and $script:fixtureEvents[0] -eq 'stop' -and $script:fixtureEvents -contains 'configure') "$case restarts API on a plain rerun"
                $state = Get-TinyStrataConfig (Join-Path (Join-Path $work 'runtime') $family.StateFile)
                Assert-Runtime ($state.api_source_fingerprint -eq (Get-TinyStrataApiSourceFingerprint -SourceRoot $source)) "$case records the replacement API source identity"
            }
            Assert-Runtime ([bool]($script:fixtureEvents -like 'build:*') -eq $script:fixtureNativeChanged) "$case rebuilds only for changed native sources"
            Assert-Runtime ([IO.File]::ReadAllText($published.exe) -eq $(if ($script:fixtureNativeChanged) { 'new-native' } else { 'old-native' })) "$case activates the expected engine bytes"
            if ($case -eq 'gemma-update') { Assert-Runtime (-not (Test-Path -LiteralPath (Join-Path $configRoot 'config.json'))) 'Gemma-only rerun does not create Qwen configuration' }
        }
        Assert-Runtime ([IO.File]::ReadAllText((Join-Path $work 'runtime\.tinystrata\model-files\model.gguf')) -eq 'keep cached model bytes') "$case preserves downloaded models"
        Assert-Runtime (-not (Test-Path -LiteralPath (Join-Path $work '.tinystrata-installing.json'))) "$case releases the installation guard"
    }

    $script:packageMatch=$true
    function Test-TinyStrataRocmPackages {param($Python,$Names) return $script:packageMatch}
    $sdkEnvironment=Join-Path $transactionRoot 'private-rocm-venv'
    Write-RuntimeFixture (Join-Path $sdkEnvironment 'Scripts') 'rocm-sdk.exe' 'old-sdk-tool-never-executed'
    Assert-Runtime ((Get-TinyStrataPrivateHipDirectory $sdkEnvironment) -eq $sdkEnvironment) 'an existing matching pin reuses the legacy private SDK'
    $script:packageMatch=$false
    Assert-Runtime ((Get-TinyStrataPrivateHipDirectory $sdkEnvironment) -eq ($sdkEnvironment+'-10.2.0a20260930')) 'a pin change selects a separate versioned SDK directory'
    Assert-Runtime ([IO.File]::ReadAllText((Join-Path $sdkEnvironment 'Scripts\rocm-sdk.exe')) -eq 'old-sdk-tool-never-executed') 'pin selection never mutates the previous SDK'
    function Get-TinyStrataSavedProcess {param($StatePath,$ConfigPath,$SourcePath,$ApiPort) return [pscustomobject]@{Id=51}}
    function Stop-TinyStrataOwnedServicesForUpdate {
        param($SourceRoot,$WorkRoot)
        $failure = New-Object InvalidOperationException 'fixture verified service quiesce requested'
        $failure.Data['TinyStrataServices'] = [pscustomobject]@{ Stopped = $true }
        throw $failure
    }
    function Restore-TinyStrataOwnedServicesAfterUpdate { param($Snapshot,$SourceRoot,$WorkRoot,[switch]$NoBrowser) throw 'fixture restore also failed' }
    Assert-RuntimeThrows {
        Invoke-TinyStrataInstaller -SourceDirectory $source -WorkingDirectory $work -ApiPort 18080 -DoNotStart $true -DoNotDownload $true -InspectOnly $false -BuildAgain $false -RefreshSource $false -Backend hip -HipDirectory $script:fixtureSdk
    } 'fixture verified service quiesce requested'
    Assert-Runtime (-not (Test-Path -LiteralPath (Join-Path $work '.tinystrata-installing.json'))) 'a secondary restore failure preserves the original error and releases the guard'
    $guardWork=Join-Path $transactionRoot 'guard-ownership'
    $guard=Enter-TinyStrataInstallationGuard $guardWork
    try {
        $record=Get-Content -LiteralPath $guard.Path -Raw | ConvertFrom-Json
        Assert-Runtime ($record.schema -eq 1 -and $record.pid -eq $PID -and $record.started_unix -gt 0 -and $record.token -eq $guard.Token) 'guard durably records the installer process identity'
        Assert-RuntimeThrows { Enter-TinyStrataInstallationGuard $guardWork } 'Another installer may be preparing'
    } finally { Exit-TinyStrataInstallationGuard $guard }
    Write-RuntimeFixture $guardWork '.tinystrata-installing.json' '{malformed stale guard'
    $repaired=Enter-TinyStrataInstallationGuard $guardWork
    Assert-Runtime ((Get-Content -LiteralPath $repaired.Path -Raw | ConvertFrom-Json).token -eq $repaired.Token) 'an unlocked stale or malformed guard is repaired by a new installer'
    Exit-TinyStrataInstallationGuard $repaired
    Assert-Runtime (-not (Test-Path -LiteralPath $repaired.Path)) 'repaired guard is removed at completion'
    Write-Host "Installer update transaction fixtures: $runtimeChecks total checks passed."
} finally {
    [Environment]::SetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', $originalTransactionToken, 'Process')
    $target=[IO.Path]::GetFullPath($transactionRoot)
    $temporaryRoot=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')+'\'
    if (-not $target.StartsWith($temporaryRoot,[StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid fixture cleanup path' }
    if(Test-Path -LiteralPath $target){Remove-Item -LiteralPath $target -Recurse -Force}
}
