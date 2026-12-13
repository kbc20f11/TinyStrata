#Requires -Version 5.1
<# Actual entrypoint/default/ready-flow functions with private files and mocked services only. #>
$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
$installer = Join-Path $repository 'install.ps1'
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($installer, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'Installer parse failed.' }
$text = [IO.File]::ReadAllText($installer)
$header = $text.Substring(0, $ast.ParamBlock.Extent.EndOffset)
$tail = $text.Substring($text.IndexOf('$tinyStrataOldErrorAction ='))
$familyDefinition = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-TinyStrataModelFamily' }, $true).Extent.Text
$checks = 0
function Assert-Flow([bool]$Passed, [string]$Message) {
    if (-not $Passed) { throw "UI install flow fixture failed: $Message" }
    $script:checks++
}
$fixtureRoot = Join-Path ([IO.Path]::GetTempPath()) ('tinystrata-ui-flow-' + [Guid]::NewGuid().ToString('N'))
$capture = @'
function Invoke-TinyStrataInstaller {
    param($SourceDirectory,$WorkingDirectory,$ApiPort,$DoNotStart,$DoNotDownload,$InspectOnly,$BuildAgain,$RefreshSource,
          $Family,$Backend,$HipDirectory,$HipArchitectures,$IncludeUI,$UiPort,$Revision,$FamilyExplicit,$UiPortExplicit)
    return [pscustomobject]@{ Family=$Family; IncludeUI=$IncludeUI; DoNotDownload=$DoNotDownload; UiPort=$UiPort;
                             FamilyExplicit=$FamilyExplicit; UiPortExplicit=$UiPortExplicit; Revision=$Revision }
}
'@
try {
    $source = Join-Path $fixtureRoot 'source'
    $work = Join-Path $fixtureRoot 'work'
    [IO.Directory]::CreateDirectory($source) | Out-Null
    [IO.Directory]::CreateDirectory((Join-Path $source '.git')) | Out-Null
    [IO.Directory]::CreateDirectory((Join-Path $work 'runtime\ui')) | Out-Null
    $entry = [scriptblock]::Create($header + "`n" + $familyDefinition + "`n" + $capture + "`n" + $tail)
    $fresh = & $entry -SourceDir $source -WorkDir $work -WithUI
    Assert-Flow ($fresh.IncludeUI -and $fresh.DoNotDownload -and $fresh.Family -eq 'qwen36') 'fresh UI installs no model by default'
    $explicit = & $entry -SourceDir $source -WorkDir $work -WithUI -ModelFamily lfm2
    Assert-Flow ($explicit.DoNotDownload -and $explicit.Family -eq 'lfm2' -and $explicit.FamilyExplicit) 'explicit UI family also does not trigger a model transfer'
    $api = & $entry -SourceDir $source -WorkDir $work
    Assert-Flow (-not $api.IncludeUI -and $api.DoNotDownload) 'API-only setup starts without automatic downloads'
    $apiModel = & $entry -SourceDir $source -WorkDir $work -ModelFamily gemma4 -DownloadModel
    Assert-Flow (-not $apiModel.DoNotDownload -and $apiModel.Family -eq 'gemma4') 'API-only setup can explicitly download the selected family'
    $skip = & $entry -SourceDir $source -WorkDir $work -DownloadModel -SkipModelDownload
    Assert-Flow ($skip.DoNotDownload) 'legacy skip switch overrides an explicit download request'
    $uiOptIn = & $entry -SourceDir $source -WorkDir $work -WithUI -DownloadModel
    Assert-Flow ($uiOptIn.DoNotDownload) 'UI still leaves downloads to Models'
    [IO.File]::WriteAllText((Join-Path $work 'runtime\ui\settings.json'), '{"model_family":"gemma4","port":3001}', (New-Object Text.UTF8Encoding($false)))
    $existing = & $entry -SourceDir $source -WorkDir $work -WithUI
    Assert-Flow ($existing.Family -eq 'gemma4' -and -not $existing.FamilyExplicit -and $existing.UiPort -eq 3001) 'ordinary repeated UI command preserves saved model and UI port'
    $override = & $entry -SourceDir $source -WorkDir $work -WithUI -ModelFamily clover -UiPort 3002
    Assert-Flow ($override.Family -eq 'clover' -and $override.UiPort -eq 3002 -and $override.FamilyExplicit -and $override.UiPortExplicit) 'explicit family and port remain deliberate overrides'

    # Evaluate the actual installer function, but reuse a harmless mock API so
    # no preparation branch, process creation, native probe or network can run.
    foreach ($name in @('Invoke-TinyStrataInstaller', 'Get-TinyStrataConfig', 'Get-TinyStrataModelFamily', 'Get-TinyStrataRunningApiProfiles', 'Test-TinyStrataInferenceReady')) {
        $definition = $ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
        Invoke-Expression $definition.Extent.Text
    }
    function Test-TinyStrataSource { param($Directory) return $true }
    function Get-TinyStrataBackend { param($Requested,$Configuration) return 'hip' }
    function Get-TinyStrataSavedProcess { param($StatePath,$ConfigPath,$SourcePath,$ApiPort) return [pscustomobject]@{ Id=71; HasExited=$false } }
    function Test-TinyStrataRunningApiCurrent { return $true }
    function Get-NetTCPConnection { param($LocalPort,$State,$ErrorAction) return [pscustomobject]@{ OwningProcess=71 } }
    function Test-TinyStrataPortOwner { param($ApiPort,$RootProcessId) return $true }
    function Start-Process { throw 'Fixture must not start a process.' }
    function Initialize-TinyStrataOptionalUI { param($SourceRoot,$WorkRoot,$ApiPort,$UiPort,$Family,[switch]$ConfigureOnly) $script:uiPrepared++ }
    function Invoke-TinyStrataApi {
        param($BaseUrl,$Path,$Method,$Headers)
        if ($script:checkingAuth) {
            $expected = if ($Path -eq '/v1/model/download') { $script:downloadHeader }
            Assert-Flow ($Headers.Authorization -ceq $expected) "unexpected credentials on $Path"
        }
        if ($Path -eq '/health') { return [pscustomobject]@{ status='ok'; loaded=($script:installed -or ($script:transfers -gt 0 -and $script:downloadState -eq 'ready')); images=$false } }
        if ($Path -eq '/v1/model/download' -and $Method -eq 'POST') { $script:transfers++; return [pscustomobject]@{ state='ready' } }
        if ($Path -eq '/v1/model/download') { return [pscustomobject]@{ state=$script:downloadState; error='mocked load failure' } }
        throw "Unexpected fixture endpoint $Path"
    }
    [IO.Directory]::CreateDirectory((Join-Path $work 'runtime\.tinystrata')) | Out-Null
    [IO.File]::WriteAllText((Join-Path $work 'runtime\.tinystrata\config.json'), '{"arch":"qwen35moe","vision_mode":"no","port":18080}', (New-Object Text.UTF8Encoding($false)))
    $script:transfers=0; $script:uiPrepared=0; $script:installed=$false; $script:downloadState='ready'
    Invoke-TinyStrataInstaller -SourceDirectory $source -WorkingDirectory $work -ApiPort 18080 -IncludeUI $true -DoNotDownload $false -DoNotStart $false
    Assert-Flow ($script:transfers -eq 0 -and $script:uiPrepared -eq 1) 'an unloaded API opens the UI without calling model download, even if a caller passes DoNotDownload=false'
    $argsForApi = @{ SourceDirectory=$source; WorkingDirectory=$work; ApiPort=18080 }
    Invoke-TinyStrataInstaller @argsForApi
    Assert-Flow ($script:transfers -eq 0 -and $script:uiPrepared -eq 1) 'API setup completes with a live unloaded device and zero model transfers'
    $script:installed = $true
    Invoke-TinyStrataInstaller @argsForApi -DoNotDownload $false
    Assert-Flow ($script:transfers -eq 0) 'already prepared models are reused even with opt-in'
    $script:installed = $false
    Invoke-TinyStrataInstaller @argsForApi -DoNotDownload $false
    Assert-Flow ($script:transfers -eq 1) 'only opting in starts a download and waits for inference readiness'
    $script:downloadState = 'error'
    $failure = $null
    try { Invoke-TinyStrataInstaller @argsForApi -DoNotDownload $false } catch { $failure = $_ }
    Assert-Flow ($script:transfers -eq 2 -and $failure.Exception.Message -like '*-DownloadModel*') 'failed opt-in points to an explicit retry'
    Invoke-TinyStrataInstaller @argsForApi
    Assert-Flow ($script:transfers -eq 2) 'the same API stays usable after a load failure without triggering a download retry'

    # Exercise both the download POST and its status poll with a foreign CLI installed.
    $originalUpstream = $env:STRATA_API_KEY
    $originalTiny = $env:TINYSTRATA_API_KEY
    try {
        $env:STRATA_API_KEY = 'foreign'
        $script:checkingAuth = $true
        $script:downloadState = 'ready'
        foreach ($item in @(
            @{ Profile=$null; EnvKey=$null; Header=$null },
            @{ Profile=' saved , second '; EnvKey=$null; Header='Bearer saved' },
            @{ Profile=@(' saved,one ', 'second'); EnvKey=$null; Header='Bearer saved,one' },
            @{ Profile='saved'; EnvKey=' own , second '; Header='Bearer own' }
        )) {
            $env:TINYSTRATA_API_KEY = $item.EnvKey
            $script:downloadHeader = $item.Header
            $script:transfers = 0
            $mockConfig = @{ arch='qwen35moe'; vision_mode='no'; port=18080; api_key=$item.Profile }
            [IO.File]::WriteAllText((Join-Path $work 'runtime\.tinystrata\config.json'), ($mockConfig | ConvertTo-Json -Compress))
            Invoke-TinyStrataInstaller @argsForApi -DoNotDownload $false
            Assert-Flow ($script:transfers -eq 1) 'valid credentials allow a single explicit download'
        }
    } finally {
        $script:checkingAuth = $false
        $env:STRATA_API_KEY = $originalUpstream
        $env:TINYSTRATA_API_KEY = $originalTiny
    }

    # Live state on disk used to send a normal CUDA/HIP WithUI rerun through
    # the shared-root update path before it had a chance to reuse the API.
    function Get-TinyStrataBackend {
        param($Requested,$Configuration)
        if ($Requested -ne 'auto') { return $Requested }
        return $Configuration.backend
    }
    function Get-Process {
        param($Id,$ErrorAction)
        if ($Id -eq 71) { return $script:liveApi }
    }
    function Get-TinyStrataSavedProcess {
        param($StatePath,$ConfigPath,$SourcePath,$ApiPort)
        $state = Get-TinyStrataConfig -Path $StatePath
        if ($state.pid -eq 71 -and $state.config -eq $ConfigPath -and $state.source -eq $SourcePath -and $state.port -eq $ApiPort) {
            return $script:liveApi
        }
    }
    function Enter-TinyStrataInstallationGuard { throw 'A current WithUI rerun must reuse the API before requesting an update guard.' }
    function Initialize-TinyStrataOptionalUI {
        param($SourceRoot,$WorkRoot,$ApiPort,$UiPort,$Family,[switch]$ConfigureOnly)
        $script:uiSelection = @($ApiPort, $UiPort, $Family, $ConfigureOnly.IsPresent)
    }
    $script:liveApi = [pscustomobject]@{ Id=71; HasExited=$false }
    foreach ($backend in @('cuda','hip')) {
        $caseWork = Join-Path $fixtureRoot ($backend + '-live')
        $runtime = Join-Path $caseWork 'runtime'
        $configs = Join-Path $runtime '.tinystrata'
        [IO.Directory]::CreateDirectory($configs) | Out-Null
        $configPath = Join-Path $configs 'config-gemma4.json'
        $statePath = Join-Path $runtime 'server-state-gemma4.json'
        $config = @{ backend=$backend; arch='gemma4'; vision_mode='no'; port=19082 } | ConvertTo-Json
        $state = @{ pid=71; config=$configPath; source=$source; port=19082 } | ConvertTo-Json
        [IO.File]::WriteAllText($configPath, $config)
        [IO.File]::WriteAllText($statePath, $state)
        $script:installed = $backend -eq 'cuda'
        $argsForUi = @{ SourceDirectory=$source; WorkingDirectory=$caseWork; Family='gemma4'; IncludeUI=$true; UiPort=3902;
                        Backend=$(if ($backend -eq 'hip') { 'auto' } else { $backend }) }
        foreach ($noStart in @($false,$true)) {
            $script:uiSelection = $null
            Invoke-TinyStrataInstaller @argsForUi -DoNotStart $noStart
            Assert-Flow (($script:uiSelection -join ',') -eq (@(19082, 3902, 'gemma4', $noStart) -join ',')) "$backend reuses the live API and preserves the family and ports with WithUI (NoStart=$noStart)"
            Assert-Flow (([IO.File]::ReadAllText($configPath) -ceq $config) -and ([IO.File]::ReadAllText($statePath) -ceq $state)) "$backend reuse preserves configuration and process state"
        }
        $failure = $null
        try { Invoke-TinyStrataInstaller @argsForUi -ApiPort 19092 } catch { $failure = $_ }
        Assert-Flow ($failure.Exception.Message -like '*already runs on port 19082*') "$backend refuses a conflicting port without draining the existing API"
    }
    [pscustomobject]@{ Result='passed'; Checks=$checks; RealNetworkRequests=0; NativeProcesses=0; RealModelTransfers=0 } | ConvertTo-Json -Compress
} finally {
    $target=[IO.Path]::GetFullPath($fixtureRoot)
    $temporary=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')+'\'
    if (-not $target.StartsWith($temporary,[StringComparison]::OrdinalIgnoreCase) -or -not ([IO.Path]::GetFileName($target)).StartsWith('tinystrata-ui-flow-')) { throw 'Invalid private flow cleanup target.' }
    if(Test-Path -LiteralPath $target){Remove-Item -LiteralPath $target -Recurse -Force}
}
