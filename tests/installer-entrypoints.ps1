#Requires -Version 5.1
<#
Run with powershell.exe or pwsh.exe -NoProfile -File tests/installer-entrypoints.ps1.
Exercises installer parameter binding and the UI bootstrap without installing,
starting processes, querying a GPU, or making network requests. The real
headers are parsed from source; the UI's HTTP calls return a harmless stub.
#>
$ErrorActionPreference = 'Stop'
$entrypointRoot = Split-Path -Parent $PSScriptRoot
$entrypointChecks = 0

function Assert-Entrypoint {
    param([bool]$Passed, [string]$Name)
    if (-not $Passed) { throw "Installer entrypoint regression: $Name" }
    $script:entrypointChecks++
}

function Assert-EntrypointThrows {
    param([scriptblock]$Action, [string]$Name)
    $caught = $false
    try { $null = & $Action } catch { $caught = $true }
    Assert-Entrypoint -Passed $caught -Name $Name
}

function Get-EntrypointHeader {
    param([string]$Path)
    $tokens = $null
    $parseErrors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($Path, [ref]$tokens, [ref]$parseErrors)
    if ($parseErrors.Count -or -not $ast.ParamBlock) { throw "Invalid installer syntax: $Path" }
    $text = [IO.File]::ReadAllText($Path)
    return $text.Substring(0, $ast.ParamBlock.Extent.EndOffset)
}

$entrypointCapture = @'

[pscustomobject]@{
    Reached = $true
    HipArchitectures = $HipArchitectures
    Backend = $Backend
    ModelFamily = $ModelFamily
    Vision = $Vision
    Port = $Port
    UiPort = $UiPort
    CheckOnly = [bool]$CheckOnly
    WithUI = [bool](Get-Variable -Name WithUI -ValueOnly -ErrorAction SilentlyContinue)
    Update = [bool]$Update
    NoStart = [bool]$NoStart
    SkipModelDownload = [bool]$SkipModelDownload
    SourceRevision = $SourceRevision
    Origin = $probeOrigin
    SourceDir = $SourceDir
}
'@

function Invoke-EntrypointHeader {
    param([string]$Header, [ValidateSet('Iex', 'Call')][string]$Invocation = 'Iex',
          [hashtable]$Arguments = @{}, [hashtable]$Ambient = @{})
    & {
        param($probeHeader, $probeInvocation, $probeArguments, $probeAmbient, $probeCapture)
        foreach ($name in $probeAmbient.Keys) { Set-Variable -Name $name -Value $probeAmbient[$name] -Scope Local }
        $probeText = $probeHeader + $probeCapture
        if ($probeInvocation -eq 'Iex') { Invoke-Expression -Command $probeText }
        else { & ([scriptblock]::Create($probeText)) @probeArguments }
    } $Header $Invocation $Arguments $Ambient $entrypointCapture
}

$entrypointCorePath = Join-Path $entrypointRoot 'install.ps1'
$entrypointUiPath = Join-Path $entrypointRoot 'install-ui.ps1'
$entrypointCoreHeader = Get-EntrypointHeader -Path $entrypointCorePath
$entrypointUiHeader = Get-EntrypointHeader -Path $entrypointUiPath

foreach ($header in @($entrypointCoreHeader, $entrypointUiHeader)) {
    $result = Invoke-EntrypointHeader -Header $header
    Assert-Entrypoint ($result.Reached -and [string]::IsNullOrEmpty($result.HipArchitectures)) 'fresh IEX permits omitted architecture'
    Assert-Entrypoint ($result.Backend -eq 'auto' -and $result.ModelFamily -eq 'qwen36' -and $result.Port -eq 0 -and $result.UiPort -eq 3000) 'IEX preserves valid defaults'
    Assert-Entrypoint ([string]::IsNullOrEmpty($result.Vision)) 'image selection is omitted by default'
    foreach ($mode in @('gpu', 'cpu', 'no')) {
        $result = Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments @{ Vision = $mode; CheckOnly = $true }
        Assert-Entrypoint ($result.Reached -and $result.Vision -eq $mode) 'explicit image selection binds in both installers'
    }
    Assert-EntrypointThrows { Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments @{ Vision = 'auto' } } 'unknown image mode is rejected'

    $result = Invoke-EntrypointHeader -Header $header -Ambient @{ HipArchitectures = '' }
    Assert-Entrypoint ($result.Reached -and [string]::IsNullOrEmpty($result.HipArchitectures)) 'IEX with an existing empty architecture'

    $result = Invoke-EntrypointHeader -Header $header -Ambient @{ Backend = 'vulkan'; ModelFamily = 'other'; Port = -1; UiPort = 0 }
    Assert-Entrypoint ($result.Backend -eq 'auto' -and $result.ModelFamily -eq 'qwen36' -and $result.Port -eq 0 -and $result.UiPort -eq 3000) 'defaults replace unrelated ambient values'

    foreach ($architecture in @('', 'gfx1200', 'gfx1200;gfx1201')) {
        $result = Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments @{ HipArchitectures = $architecture; CheckOnly = $true }
        Assert-Entrypoint ($result.Reached -and $result.HipArchitectures -eq $architecture -and $result.CheckOnly) 'valid explicit architecture and CheckOnly bind'
    }
    foreach ($architecture in @('gfx', 'gfx1200;', 'gfx1200;;gfx1201', 'not-gpu')) {
        Assert-EntrypointThrows { Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments @{ HipArchitectures = $architecture } } 'malformed architecture rejected'
    }
    foreach ($family in @('tiel', 'tiel-coder')) {
        $result = Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments @{ ModelFamily = $family; CheckOnly = $true }
        Assert-Entrypoint ($result.Reached -and $result.ModelFamily -eq $family) 'Tiel family and alias bind in both installers'
    }
    foreach ($family in @('gpt-oss', 'gptoss', 'gpt-oss-20b')) {
        Assert-EntrypointThrows { Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments @{ ModelFamily = $family } } 'retired model cannot bind either installer entrypoint'
    }
    foreach ($invalid in @(@{ Backend = 'vulkan' }, @{ ModelFamily = 'other' }, @{ Port = 65536 }, @{ UiPort = 0 })) {
        Assert-EntrypointThrows { Invoke-EntrypointHeader -Header $header -Invocation Call -Arguments $invalid } 'other ValidateSet/Range rejects invalid explicit input'
    }

    # The reported failure can leave a typed variable in this same scope.
    # Retrying the fixed header must work without opening another PS window.
    $retry = & {
        param($fixedHeader, $capture)
        $legacyHeader = $fixedHeader.Replace('^(gfx[0-9a-f]+(;gfx[0-9a-f]+)*)?$', '^gfx[0-9a-f]+(;gfx[0-9a-f]+)*$')
        if ($legacyHeader -eq $fixedHeader) { throw 'Cannot reconstruct the original strict installer header' }
        $legacyFailed = $false
        try { $null = Invoke-Expression ($legacyHeader + "`n'legacy body'") } catch { $legacyFailed = $true }
        if (-not $legacyFailed) { throw 'Legacy IEX reproducer unexpectedly passed' }
        $first = Invoke-Expression ($fixedHeader + $capture)
        $second = Invoke-Expression ($fixedHeader + $capture)
        return [pscustomobject]@{ LegacyFailed = $legacyFailed; First = $first; Second = $second }
    } $header $entrypointCapture
    Assert-Entrypoint ($retry.LegacyFailed -and $retry.First.Reached -and $retry.Second.Reached) 'failed legacy IEX followed by two fixed retries in same scope'
}

function Invoke-MockedUiBootstrap {
    param([string]$UiText, [string]$CoreHeader, [hashtable]$Arguments = @{}, [switch]$Iex,
          [switch]$LocalInstaller, [switch]$DownloadFails, [string]$Revision = ('1' * 40), [switch]$IncompleteLocalSource,
          [switch]$GitCheckout)
    & {
        param($probeUi, $probeCore, $probeArguments, $probeIex, $probeCapture, $probeLocal, $probeDownloadFails, $probeRevision, $probeIncomplete, $probeGit)
        $probeRequests = New-Object 'System.Collections.Generic.List[string]'
        $probeCoreStub = $probeCore + "`n`$probeOrigin = 'pinned'`n" + $probeCapture
        $probeLocalStub = $probeCore + "`n`$probeOrigin = 'local'`n" + $probeCapture
        # Intercept the local invocation too: neither branch may run an actual
        # installer body, even when a neighboring old installer is present.
        $probeUi = $probeUi.Replace('& $tinyStrataUiInstaller @tinyStrataUiForward', '& ([scriptblock]::Create($probeLocalStub)) @tinyStrataUiForward')
        $probeUi = $probeUi.Replace('$PSScriptRoot', "'C:\mock-ui-bootstrap'")
        function Test-Path {
            param($LiteralPath, $Path, $PathType)
            if ($LiteralPath -like '*\.git') { return $probeGit }
            if ($probeIncomplete -and $LiteralPath -like '*CMakeLists.txt') { return $false }
            return $probeLocal
        }
        function Get-Command { param($Name) return [pscustomobject]@{ Parameters = @{ WithUI = $true } } }
        function Invoke-RestMethod {
            param($Uri, $Headers, $TimeoutSec)
            $probeRequests.Add([string]$Uri)
            return [pscustomobject]@{ sha = $probeRevision }
        }
        function Invoke-WebRequest {
            param($Uri, [switch]$UseBasicParsing, $TimeoutSec)
            $probeRequests.Add([string]$Uri)
            if ($probeDownloadFails) { throw 'mocked installer download failure' }
            return [pscustomobject]@{ Content = $probeCoreStub }
        }
        $forwarded = if ($probeIex) { Invoke-Expression $probeUi }
                     else { & ([scriptblock]::Create($probeUi)) @probeArguments }
        return [pscustomobject]@{ Forwarded = $forwarded; Requests = $probeRequests.ToArray() }
    } $UiText $CoreHeader $Arguments ([bool]$Iex) $entrypointCapture ([bool]$LocalInstaller) ([bool]$DownloadFails) $Revision ([bool]$IncompleteLocalSource) ([bool]$GitCheckout)
}

$entrypointUiText = [IO.File]::ReadAllText($entrypointUiPath)
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -Iex
Assert-Entrypoint ($result.Forwarded.Reached -and $result.Forwarded.WithUI -and $result.Forwarded.Backend -eq 'auto') 'full UI IEX defaults forward WithUI'
Assert-Entrypoint ($result.Forwarded.SkipModelDownload -and $result.Forwarded.SourceRevision -eq ('1' * 40)) 'UI skips model transfer and pins source to its installer revision'
Assert-Entrypoint ($result.Requests.Count -eq 2 -and $result.Requests[1] -like ('*/' + ('1' * 40) + '/install.ps1')) 'UI bootstrap uses the resolved commit'
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -Arguments @{
    CheckOnly = $true; Backend = 'hip'; HipArchitectures = 'gfx1200;gfx1201'; ModelFamily = 'gemma4'; Port = 8080; UiPort = 3001
}
Assert-Entrypoint ($result.Forwarded.WithUI -and $result.Forwarded.CheckOnly -and $result.Forwarded.Port -eq 8080 -and $result.Forwarded.UiPort -eq 3001) 'UI forwards CheckOnly and requested ports'
Assert-Entrypoint ($result.Forwarded.Backend -eq 'hip' -and $result.Forwarded.ModelFamily -eq 'gemma4' -and $result.Forwarded.HipArchitectures -eq 'gfx1200;gfx1201') 'UI forwards backend family and multiple architectures'
foreach ($mode in @('gpu', 'no')) {
    $result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -Arguments @{
        CheckOnly = $true; Backend = 'sycl'; ModelFamily = 'gemma4'; Vision = $mode
    }
    Assert-Entrypoint ($result.Forwarded.WithUI -and $result.Forwarded.Backend -eq 'sycl' -and $result.Forwarded.Vision -eq $mode) 'normal UI entrypoint forwards explicit Intel image choice'
}

$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller
Assert-Entrypoint ($result.Forwarded.Origin -eq 'pinned' -and $result.Requests.Count -eq 2 -and $result.Forwarded.SkipModelDownload) 'ordinary archive bootstrap updates with the same command and does not download a model'
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -GitCheckout
Assert-Entrypoint ($result.Forwarded.Origin -eq 'local' -and $result.Requests.Count -eq 0) 'ordinary Git checkout stays offline and does not overwrite user edits'
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -Arguments @{ Update = $true; NoStart = $true }
Assert-Entrypoint ($result.Forwarded.Origin -eq 'pinned' -and $result.Forwarded.Update -and $result.Forwarded.NoStart) 'Update runs the newly fetched installer and forwards update/no-start'
Assert-Entrypoint ($result.Requests.Count -eq 2 -and $result.Requests[1] -like ('*/' + ('1' * 40) + '/install.ps1')) 'local Update pins the installer script to one resolved revision'
Assert-Entrypoint ($result.Forwarded.SourceDir -eq 'C:\mock-ui-bootstrap') 'local Update preserves its complete installation directory across ScriptBlock handoff'
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -Arguments @{ Update = $true; SourceDir = 'C:\explicit installation' }
Assert-Entrypoint ($result.Forwarded.SourceDir -eq 'C:\explicit installation') 'explicit source directory takes priority over bootstrap location'
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -IncompleteLocalSource -Arguments @{ Update = $true }
Assert-Entrypoint ([string]::IsNullOrEmpty($result.Forwarded.SourceDir)) 'bootstrap-only download directory is not adopted as an installation'
$result = Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -Arguments @{ Update = $true; CheckOnly = $true }
Assert-Entrypoint ($result.Forwarded.Origin -eq 'local' -and $result.Forwarded.CheckOnly -and $result.Requests.Count -eq 0) 'local CheckOnly remains offline even with Update'
Assert-EntrypointThrows { Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -DownloadFails -Arguments @{ Update = $true } } 'failed Update download does not silently execute stale local installer'
Assert-EntrypointThrows { Invoke-MockedUiBootstrap -UiText $entrypointUiText -CoreHeader $entrypointCoreHeader -LocalInstaller -Revision 'not-a-commit' -Arguments @{ Update = $true } } 'invalid Update revision never executes adjacent installer'

# Execute the shipping API entrypoint, replacing only the actual installation
# function. Both the initial IEX script and its pinned second pass retain the
# real bootstrap, parameter binding and finally block. All HTTP stays mocked.
function Invoke-MockedApiBootstrap {
    param([hashtable]$Arguments = @{}, [switch]$Iex, [switch]$GitCheckout,
          [switch]$DownloadFails, [string]$Revision = ('2' * 40))
    & {
        param($probePath, $probeArguments, $probeIex, $probeGit, $probeFails, $probeRevision)
        $probeRequests = New-Object 'System.Collections.Generic.List[string]'
        $probeCalls = New-Object 'System.Collections.Generic.List[object]'
        $probeText = [IO.File]::ReadAllText($probePath)
        $probeTokens = $null; $probeErrors = $null
        $probeAst = [Management.Automation.Language.Parser]::ParseInput($probeText, [ref]$probeTokens, [ref]$probeErrors)
        $probeInstaller = $probeAst.Find({param($node)
            $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
            $node.Name -eq 'Invoke-TinyStrataInstaller'
        }, $true)
        if ($probeErrors.Count -or -not $probeInstaller) { throw 'Cannot isolate the API installer entrypoint' }
        $probeStub = @'
function Invoke-TinyStrataInstaller {
__PARAMETERS__
    $bound = @{}
    foreach ($name in $PSBoundParameters.Keys) { $bound[$name] = $PSBoundParameters[$name] }
    $probeCalls.Add([pscustomobject]@{ Origin = '__ORIGIN__'; Arguments = $bound })
}
'@
        $probeStub = $probeStub.Replace('__PARAMETERS__', $probeInstaller.Body.ParamBlock.Extent.Text)
        $probeLocal = $probeText.Replace($probeInstaller.Extent.Text, $probeStub.Replace('__ORIGIN__', 'local'))
        $probePinned = $probeText.Replace($probeInstaller.Extent.Text, $probeStub.Replace('__ORIGIN__', 'pinned'))
        function Test-Path {
            param([string]$LiteralPath, [string]$PathType)
            if ((Split-Path -Leaf $LiteralPath) -eq '.git') { return [bool]$probeGit }
            return $false
        }
        function Invoke-RestMethod {
            param([string]$Uri, $Headers, $TimeoutSec)
            $probeRequests.Add($Uri)
            if ($Uri -ne 'https://api.github.com/repos/kbc20f11/TinyStrata/commits/main') { throw "Unexpected API bootstrap request: $Uri" }
            return [pscustomobject]@{ sha = $probeRevision }
        }
        function Invoke-WebRequest {
            param([string]$Uri, [switch]$UseBasicParsing, $TimeoutSec)
            $probeRequests.Add($Uri)
            if ($probeFails) { throw 'mock API installer download failure' }
            if ($Uri -ne "https://raw.githubusercontent.com/kbc20f11/TinyStrata/$probeRevision/install.ps1") { throw "API installer is not pinned: $Uri" }
            return [pscustomobject]@{ Content = $probePinned }
        }
        if ($probeIex) { $null = Invoke-Expression $probeLocal }
        else { $null = & ([scriptblock]::Create($probeLocal)) @probeArguments }
        return [pscustomobject]@{ Calls = $probeCalls.ToArray(); Requests = $probeRequests.ToArray() }
    } $entrypointCorePath $Arguments $Iex.IsPresent $GitCheckout.IsPresent $DownloadFails.IsPresent $Revision
}

$apiBootstrap = Invoke-MockedApiBootstrap -Iex
Assert-Entrypoint ($apiBootstrap.Requests.Count -eq 2 -and $apiBootstrap.Calls.Count -eq 1) 'documented API IEX resolves main once and the pinned pass does not recurse'
$apiForwarded = $apiBootstrap.Calls[0]
Assert-Entrypoint ($apiForwarded.Origin -eq 'pinned' -and $apiForwarded.Arguments.Revision -eq ('2' * 40)) 'API IEX runs the installer from its one resolved commit'
Assert-Entrypoint ($apiForwarded.Arguments.Backend -eq 'auto' -and $apiForwarded.Arguments.Family -eq 'qwen36' -and
    -not $apiForwarded.Arguments.IncludeUI -and $apiForwarded.Arguments.DoNotDownload) 'documented API IEX starts without downloading a model'
Assert-Entrypoint ($apiForwarded.Arguments.SourceDirectory -eq (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'TinyStrata')) 'API IEX preserves its resolved installation path across pinned handoff'

$apiBootstrap = Invoke-MockedApiBootstrap -Arguments @{ DownloadModel = $true; ModelFamily = 'gemma4' }
Assert-Entrypoint ($apiBootstrap.Calls.Count -eq 1 -and -not $apiBootstrap.Calls[0].Arguments.DoNotDownload -and
    $apiBootstrap.Calls[0].Arguments.Family -eq 'gemma4') 'pinned API bootstrap retains model download opt-in and family'

$apiBootstrap = Invoke-MockedApiBootstrap -Arguments @{
    SourceDir = 'C:\API checkout'; WorkDir = 'C:\API work'; Backend = 'hip'; HipDirectory = 'C:\custom SDK'
    HipArchitectures = 'gfx1200;gfx1201'; ModelFamily = 'gemma4'; Vision = 'gpu'; Port = 18086
    NoStart = $true; SkipModelDownload = $true; Rebuild = $true; Update = $true
}
$apiForwarded = $apiBootstrap.Calls[0].Arguments
Assert-Entrypoint ($apiBootstrap.Requests.Count -eq 2 -and $apiBootstrap.Calls.Count -eq 1 -and
    $apiForwarded.SourceDirectory -eq 'C:\API checkout' -and $apiForwarded.WorkingDirectory -eq 'C:\API work') 'API scriptblock handoff retains explicit source and work paths'
Assert-Entrypoint ($apiForwarded.Backend -eq 'hip' -and $apiForwarded.HipDirectory -eq 'C:\custom SDK' -and
    $apiForwarded.HipArchitectures -eq 'gfx1200;gfx1201' -and $apiForwarded.Family -eq 'gemma4' -and
    $apiForwarded.Vision -eq 'gpu' -and $apiForwarded.ApiPort -eq 18086) 'API pinned installer retains backend, model, vision and port arguments'
Assert-Entrypoint ($apiForwarded.DoNotStart -and $apiForwarded.DoNotDownload -and
    $apiForwarded.BuildAgain -and $apiForwarded.RefreshSource) 'API pinned installer retains all explicit install switches'

$apiBootstrap = Invoke-MockedApiBootstrap -GitCheckout -Arguments @{ SourceDir = 'C:\local Git checkout' }
Assert-Entrypoint ($apiBootstrap.Requests.Count -eq 0 -and $apiBootstrap.Calls.Count -eq 1 -and
    $apiBootstrap.Calls[0].Origin -eq 'local') 'normal local Git API installation stays offline'
$apiBootstrap = Invoke-MockedApiBootstrap -Arguments @{ CheckOnly = $true; Update = $true }
Assert-Entrypoint ($apiBootstrap.Requests.Count -eq 0 -and $apiBootstrap.Calls.Count -eq 1 -and
    $apiBootstrap.Calls[0].Arguments.InspectOnly) 'API CheckOnly stays offline even with Update'
$apiBootstrap = Invoke-MockedApiBootstrap -Arguments @{ SourceRevision = ('3' * 40) }
Assert-Entrypoint ($apiBootstrap.Requests.Count -eq 0 -and $apiBootstrap.Calls.Count -eq 1 -and
    $apiBootstrap.Calls[0].Arguments.Revision -eq ('3' * 40)) 'explicit pinned API pass never resolves main or downloads itself again'
Assert-EntrypointThrows { Invoke-MockedApiBootstrap -DownloadFails } 'failed API bootstrap download never installs stale local code'
Assert-EntrypointThrows { Invoke-MockedApiBootstrap -Revision 'not-a-commit' } 'invalid API bootstrap revision is rejected before installation'

# Read the production functions without executing the installer.
$readinessTokens = $null
$readinessErrors = $null
$readinessAst = [System.Management.Automation.Language.Parser]::ParseFile($entrypointCorePath, [ref]$readinessTokens, [ref]$readinessErrors)
# Pass detected targets through the builder's real parameter binding. The
# previous Turing regression returned 75 from detection but rejected it here.
foreach ($name in @('Test-TinyStrataCudaBuildArchitectures', 'Get-TinyStrataBuildArchitectures')) {
    $definition = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
    if ($definition) { Invoke-Expression $definition.Extent.Text }
}
$cudaBuilder = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Invoke-TinyStrataPortableBuild' }, $true)
$cudaBuildBinding = [scriptblock]::Create($cudaBuilder.Body.ParamBlock.Extent.Text + [Environment]::NewLine + 'return $Architectures')
& {
    function Get-Command {
        param([string]$Name)
        if ($Name -ne 'nvidia-smi.exe') { throw "Unexpected fixture command: $Name" }
        return [pscustomobject]@{Source='Get-FixtureComputeCapability'}
    }
    function Get-FixtureComputeCapability { return $case.Detected }
    $LASTEXITCODE = 0
    foreach ($case in @(
        @{Detected=@('7.5'); Expected='75'},
        @{Detected=@('7.5', '8.6', '8.9', '12.0', '7.5'); Expected='75;86;89;120'},
        @{Detected=@('12.0'); Expected='120'},
        @{Detected=@('7.0'); Expected='86;89;120'},
        @{Detected=@(); Expected='86;89;120'}
    )) {
        $selectedTargets = Get-TinyStrataBuildArchitectures
        Assert-Entrypoint ($selectedTargets -eq $case.Expected) "CUDA detection selects $($case.Expected)"
        $boundTargets = & $cudaBuildBinding -SourceDirectory 'source' -BuildDirectory 'build' -Architectures $selectedTargets
        Assert-Entrypoint ($boundTargets -eq $case.Expected) "CUDA builder accepts detected $($case.Expected)"
    }
}
foreach ($badTargets in @('70', '75;70', '75;', '75;;86')) {
    Assert-EntrypointThrows { & $cudaBuildBinding -SourceDirectory 'source' -BuildDirectory 'build' -Architectures $badTargets } "CUDA builder rejects $badTargets"
}
$familyFunction = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-TinyStrataModelFamily' }, $true)
if (-not $familyFunction) { throw 'Installer family helper is missing.' }
Invoke-Expression $familyFunction.Extent.Text
$qwen4Targets = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Test-TinyStrataQwen4Architectures' }, $true)
Invoke-Expression $qwen4Targets.Extent.Text
foreach ($target in @('gfx1200', 'gfx1201')) {
    Assert-Entrypoint (Test-TinyStrataQwen4Architectures -Backend hip -Architectures $target) "Qwen4 accepts RDNA 4 target $target"
}
Assert-Entrypoint (Test-TinyStrataQwen4Architectures -Backend hip -Architectures 'gfx1100;gfx1201') 'Qwen4 accepts RDNA 4 in a mixed HIP build'
Assert-Entrypoint (-not (Test-TinyStrataQwen4Architectures -Backend hip -Architectures 'gfx1030;gfx1100')) 'Qwen4 HIP requires RDNA 4'
Assert-Entrypoint ((Get-TinyStrataModelFamily -Name 'qwen4' -Backend hip).NativeFile -eq 'tinystrata-qwen4.exe') 'Qwen4 HIP resolves its dedicated engine'
foreach ($family in @('tiel', 'tiel-coder')) {
    $selected = Get-TinyStrataModelFamily -Name $family
    Assert-Entrypoint ($selected.Name -eq 'tiel' -and $selected.ConfigFile -eq 'config-tiel-coder.json' -and $selected.StateFile -eq 'server-state-tiel-coder.json') 'Tiel installer has independent config and state'
    Assert-Entrypoint ($selected.NativeFile -eq 'tinystrata.exe' -and $selected.Port -eq 18084) 'Tiel reuses the Qwen engine with a separate standalone port'
}
foreach ($family in @('gpt-oss', 'gptoss')) {
    Assert-EntrypointThrows { Get-TinyStrataModelFamily -Name $family } 'retired model cannot resolve an installer profile'
}
$readinessFunction = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Test-TinyStrataInferenceReady' }, $true)
if (-not $readinessFunction) { throw 'Installer readiness helper is missing.' }
Invoke-Expression $readinessFunction.Extent.Text
foreach ($mode in @('gpu', 'cpu')) {
    $configuration = [pscustomobject]@{ arch = 'clover_moe'; vision_mode = $mode }
    Assert-Entrypoint (-not (Test-TinyStrataInferenceReady ([pscustomobject]@{ loaded = $true; images = $false }) $configuration)) 'Clover image mode requires image readiness'
    Assert-Entrypoint (Test-TinyStrataInferenceReady ([pscustomobject]@{ loaded = $true; images = $true }) $configuration) 'Clover image mode becomes ready with encoder'
}
foreach ($arch in @('clover_moe', 'lfm2moe')) {
    Assert-Entrypoint (Test-TinyStrataInferenceReady ([pscustomobject]@{ loaded = $true; images = $false }) ([pscustomobject]@{ arch = $arch; vision_mode = 'no' })) 'explicit text-only mode remains ready without encoder'
}
Assert-Entrypoint (-not (Test-TinyStrataInferenceReady ([pscustomobject]@{ loaded = $false; images = $true }) ([pscustomobject]@{ arch = 'clover_moe'; vision_mode = 'gpu' }))) 'Clover readiness still requires loaded language engine'

# Parse only the compiler-version predicates; never execute nvcc or install.
# The retired model must not add its dedicated HIP compilation option.
# No native configure, compiler, SDK or GPU is invoked.
$mxfp4Configure = @($readinessAst.FindAll({ param($node)
    $node -is [System.Management.Automation.Language.AssignmentStatementAst] -and
    $node.Left.Extent.Text -eq '$configure' -and $node.Right.Extent.Text -match 'STRATA_HIP_MXFP4_MMQ'
}, $true))
Assert-Entrypoint ($mxfp4Configure.Count -eq 0) 'installer does not configure the retired HIP MXFP4 implementation'

foreach ($name in @('Get-TinyStrataCudaCompilerVersion', 'Test-TinyStrataCudaCompilerVersion')) {
    $versionFunction = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
    if (-not $versionFunction) { throw "Installer CUDA version helper is missing: $name" }
    Invoke-Expression $versionFunction.Extent.Text
}
foreach ($fixture in @(
    @{ Text = 'Cuda compilation tools, release 13.2, V13.2.51'; Safe = $false },
    @{ Text = 'Cuda compilation tools, release 13.2, V13.2.78'; Safe = $false },
    @{ Text = 'Cuda compilation tools, release 13.2, V13.2.85'; Safe = $false },
    @{ Text = 'Cuda compilation tools, release 13.2, V13.2.86'; Safe = $true },
    @{ Text = 'Cuda compilation tools, release 13.3, V13.3.0'; Safe = $true },
    @{ Text = 'Cuda compilation tools, release 14.0, V14.0.0'; Safe = $true },
    @{ Text = 'Cuda compilation tools, release 13.1, V13.1.115'; Safe = $false },
    @{ Text = 'Cuda compilation tools, release 13.2'; Safe = $false },
    @{ Text = ''; Safe = $false }
)) {
    $compilerVersion = Get-TinyStrataCudaCompilerVersion -Text $fixture.Text
    Assert-Entrypoint ((Test-TinyStrataCudaCompilerVersion -Version $compilerVersion) -eq $fixture.Safe) ('CUDA compiler patch-level validation: ' + $fixture.Text)
}

# Evaluate UI dependency helpers with a function in place of Python. No native
# interpreter/pip is invoked: every invocation and exit code is a fixture.
$uiDependenciesFunction = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Initialize-TinyStrataUiDependencies' }, $true)
$optionalUiFunction = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Initialize-TinyStrataOptionalUI' }, $true)
if (-not $uiDependenciesFunction -or -not $optionalUiFunction) { throw 'Optional UI dependency helpers are missing.' }
function Invoke-MockedUiDependencies {
    param([string]$FunctionText, [bool]$PinsHealthy = $true, [bool]$Private = $true, [bool]$InstallFails = $false,
          [bool]$ImportHealthy = $true, [bool]$ImportFailsAfterInstall = $false, [bool]$ImportThrowsBeforeInstall = $false)
    & {
        param($probeFunction, $probePins, $probePrivate, $probeInstallFails, $probeImport, $probePostImportFails, $probeImportThrows)
        $probeCalls = New-Object 'System.Collections.Generic.List[object]'
        $probeState = [pscustomobject]@{ Installed = $false }
        function Test-Path { param($LiteralPath, $PathType) return $true }
        function Invoke-MockedUiPython {
            $probeArguments = @($args)
            $probeCalls.Add($probeArguments)
            if ($probeArguments -contains '-c' -and $probeArguments[-1] -like 'from ddgs.ddgs import DDGS*') {
                if ($probeImportThrows -and -not $probeState.Installed) { throw 'fixture: importing DDGS wrote native stderr' }
                $importReady = if ($probeState.Installed) { -not $probePostImportFails } else { $probeImport }
                $global:LASTEXITCODE = $(if ($importReady) { 0 } else { 1 })
            }
            elseif ($probeArguments -contains '-c') { $global:LASTEXITCODE = $(if ($probePrivate) { 0 } else { 1 }) }
            elseif ($probeArguments -contains 'install') {
                $global:LASTEXITCODE = $(if ($probeInstallFails) { 1 } else { 0 })
                if (-not $probeInstallFails) { $probeState.Installed = $true }
            }
            elseif ($probeArguments -contains 'check') { $global:LASTEXITCODE = 0 }
            else { $global:LASTEXITCODE = $(if ($probePins -or $probeState.Installed) { 0 } else { 1 }) }
        }
        Invoke-Expression $probeFunction
        $caught = $null
        try { Initialize-TinyStrataUiDependencies -SourceRoot 'C:\UI source' -WorkRoot 'C:\UI work' -Python 'Invoke-MockedUiPython' }
        catch { $caught = $_.Exception.Message }
        return [pscustomobject]@{ Calls = $probeCalls.ToArray(); Error = $caught }
    } $FunctionText $PinsHealthy $Private $InstallFails $ImportHealthy $ImportFailsAfterInstall $ImportThrowsBeforeInstall
}
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text
Assert-Entrypoint (-not $result.Error -and $result.Calls.Count -eq 4) 'healthy UI dependencies and real DDGS import are checked and reused'
Assert-Entrypoint (@($result.Calls | Where-Object { $_ -contains 'install' }).Count -eq 0) 'healthy UI does not run pip install'
Assert-Entrypoint ($result.Calls[0][-1] -eq 'C:\UI work\runtime\.venv') 'private environment identity checks the installation venv'
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text -PinsHealthy $false
$installCalls = @($result.Calls | Where-Object { $_ -contains 'install' })
Assert-Entrypoint (-not $result.Error -and $installCalls.Count -eq 1) 'missing pinned UI dependency takes install path once'
Assert-Entrypoint ($installCalls[0][-1] -eq 'C:\UI source\ui\requirements.txt' -and $installCalls[0] -contains '--require-virtualenv') 'UI install uses only UI requirements and requires a venv'
Assert-Entrypoint ($installCalls[0] -contains '--isolated' -and $installCalls[0] -contains '--only-binary=:all:' -and $installCalls[0] -contains 'https://pypi.org/simple') 'UI install preserves isolated binary-only official-index policy'
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text -Private $false
Assert-Entrypoint ($result.Error -like '*private Python virtual environment*' -and $result.Calls.Count -eq 1) 'global interpreter is refused before dependency or pip commands'
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text -PinsHealthy $false -InstallFails $true
Assert-Entrypoint ($result.Error -like '*dependency installation failed*' -and $result.Calls.Count -eq 3) 'UI install failure prevents launch and later verification'
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text -ImportHealthy $false
$installCalls = @($result.Calls | Where-Object { $_ -contains 'install' })
Assert-Entrypoint (-not $result.Error -and $installCalls.Count -eq 1 -and $installCalls[0] -contains '--force-reinstall') 'metadata-healthy but unimportable DDGS is repaired once'
Assert-Entrypoint ($result.Calls[-1][-1] -like 'from ddgs.ddgs import DDGS*') 'repaired UI verifies the real DDGS implementation after installation'
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text -ImportThrowsBeforeInstall $true
$installCalls = @($result.Calls | Where-Object { $_ -contains 'install' })
Assert-Entrypoint (-not $result.Error -and $installCalls.Count -eq 1 -and $installCalls[0] -contains '--force-reinstall') 'native import stderr also retains the package repair intent'
$result = Invoke-MockedUiDependencies -FunctionText $uiDependenciesFunction.Extent.Text -PinsHealthy $false -ImportFailsAfterInstall $true
Assert-Entrypoint ($result.Error -like '*DDGS could not be loaded*') 'a failed real DDGS import after pip prevents UI launch'

# Intercept only the launcher call in the actual optional-UI function. Source
# and dependencies remain separate mocked steps, for both start and NoStart.
$optionalProbeText = $optionalUiFunction.Extent.Text.Replace('& $python @arguments', 'Invoke-MockedUiLauncher @arguments')
if ($optionalProbeText -eq $optionalUiFunction.Extent.Text) { throw 'Could not safely intercept the optional UI launcher.' }
foreach ($configureOnly in @($false, $true)) {
    $result = & {
        param($probeText, $probeConfigure)
        $probeSteps = New-Object 'System.Collections.Generic.List[string]'
        $probeCapture = @{ Arguments = @() }
        function Test-Path { param($LiteralPath, $PathType) return $true }
        function Initialize-TinyStrataUiSource { param($SourceRoot, $WorkRoot) $probeSteps.Add('source') }
        function Initialize-TinyStrataUiDependencies { param($SourceRoot, $WorkRoot, $Python) $probeSteps.Add('dependencies') }
        function Initialize-TinyStrataDesktopShortcut { param($SourceRoot, $WorkRoot) $probeSteps.Add('shortcut') }
        function Invoke-MockedUiLauncher { $probeSteps.Add('launch'); $probeCapture.Arguments = @($args); $global:LASTEXITCODE = 0 }
        Invoke-Expression $probeText
        Initialize-TinyStrataOptionalUI -SourceRoot 'C:\UI source' -WorkRoot 'C:\UI work' -ApiPort 8080 -ConfigureOnly:$probeConfigure
        return [pscustomobject]@{ Steps = $probeSteps.ToArray(); Arguments = $probeCapture.Arguments }
    } $optionalProbeText $configureOnly
    Assert-Entrypoint (($result.Steps -join ',') -eq 'source,dependencies,shortcut,launch') 'UI dependencies precede the shortcut and both start modes create it before launch'
    Assert-Entrypoint (($configureOnly -and $result.Arguments -contains '--configure-only') -or (-not $configureOnly -and $result.Arguments -contains '--no-api-start')) 'UI start and configure-only keep their original launch contracts'
}
$result = & {
    param($probeText)
    $probeCapture = @{ Shortcut = $false }
    function Test-Path { param($LiteralPath, $PathType) return $true }
    function Initialize-TinyStrataUiSource { param($SourceRoot, $WorkRoot) }
    function Initialize-TinyStrataUiDependencies { param($SourceRoot, $WorkRoot, $Python) }
    function Initialize-TinyStrataDesktopShortcut { param($SourceRoot, $WorkRoot) $probeCapture.Shortcut = $true }
    function Invoke-MockedUiLauncher { $global:LASTEXITCODE = 1 }
    Invoke-Expression $probeText
    $caught = $false
    try { Initialize-TinyStrataOptionalUI -SourceRoot 'C:\UI source' -WorkRoot 'C:\UI work' -ApiPort 8080 }
    catch { $caught = $_.Exception.Message -like '*could not be prepared or started*' }
    return [pscustomobject]@{ Caught = $caught; Shortcut = $probeCapture.Shortcut }
} $optionalProbeText
Assert-Entrypoint ($result.Caught -and $result.Shortcut) 'a launch failure retains the shortcut for a retry'

# Exercise actual Shell Link serialization, but only in a private temporary
# desktop. No launcher, interpreter, application or production desktop is used.
foreach ($name in @('Initialize-TinyStrataShellLink', 'Initialize-TinyStrataDesktopShortcut')) {
    $shortcutFunction = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true)
    if (-not $shortcutFunction) { throw "Desktop shortcut helper is missing: $name" }
    Invoke-Expression $shortcutFunction.Extent.Text
}
$shortcutTempRoot = [IO.Path]::GetFullPath((Join-Path ([IO.Path]::GetTempPath()) ('tinystrata-shortcut-test-' + [Guid]::NewGuid().ToString('N'))))
try {
    $shortcutUnicode = [string][char]0x65E5 + [string][char]0x672C + [string][char]0x05D0
    $shortcutSource = Join-Path $shortcutTempRoot ("source ' quoted & " + $shortcutUnicode)
    $shortcutWork = Join-Path $shortcutTempRoot ("work ' quoted & " + $shortcutUnicode)
    $shortcutDesktop = Join-Path $shortcutTempRoot ("private desktop " + $shortcutUnicode)
    $shortcutWeb = Join-Path $shortcutSource 'ui\web'
    New-Item -ItemType Directory -Path $shortcutWeb -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $entrypointRoot 'ui\web\terminal-logo.ico') -Destination (Join-Path $shortcutWeb 'terminal-logo.ico')
    Initialize-TinyStrataDesktopShortcut -SourceRoot $shortcutSource -WorkRoot $shortcutWork -DesktopDirectory $shortcutDesktop
    $shortcutPath = Join-Path $shortcutDesktop 'TinyStrata.lnk'
    $shortcutHelper = Join-Path $shortcutWork 'runtime\ui\desktop-launch.ps1'
    $shortcutBytes = [IO.File]::ReadAllBytes($shortcutHelper)
    Assert-Entrypoint ($shortcutBytes[0] -eq 239 -and $shortcutBytes[1] -eq 187 -and $shortcutBytes[2] -eq 191) 'desktop launcher keeps Unicode paths readable by Windows PowerShell 5.1'
    $shortcut = [TinyStrata.WindowsShellLink]::Read($shortcutPath)
    Assert-Entrypoint ($shortcut.TargetPath -eq (Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe')) 'shortcut uses the stable system PowerShell executable'
    $expectedShortcutArguments = '-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}"' -f $shortcutHelper
    Assert-Entrypoint ($shortcut.Arguments -ceq $expectedShortcutArguments -and $shortcut.ShowCommand -eq 7) "shortcut preserves Unicode arguments and starts hidden. Expected [$expectedShortcutArguments], read [$($shortcut.Arguments)]."
    Assert-Entrypoint ($shortcut.WorkingDirectory -ceq $shortcutSource -and $shortcut.IconPath -ceq (Join-Path $shortcutWeb 'terminal-logo.ico') -and $shortcut.IconIndex -eq 0) 'shortcut preserves the Unicode working directory and app icon'
    $shortcutHelperTokens = $null; $shortcutHelperErrors = $null
    $shortcutHelperAst = [System.Management.Automation.Language.Parser]::ParseFile($shortcutHelper, [ref]$shortcutHelperTokens, [ref]$shortcutHelperErrors)
    Assert-Entrypoint ($shortcutHelperErrors.Count -eq 0) 'generated launcher parses with apostrophes spaces ampersands and Unicode paths'
    foreach ($fixture in @(@{ Variable = 'tinyStrataSource'; Expected = $shortcutSource }, @{ Variable = 'tinyStrataWork'; Expected = $shortcutWork })) {
        $assignment = $shortcutHelperAst.Find({ param($node) $node -is [System.Management.Automation.Language.AssignmentStatementAst] -and $node.Left.VariablePath.UserPath -eq $fixture.Variable }, $true)
        Assert-Entrypoint ($assignment.Right.Expression.Value -eq $fixture.Expected) 'generated launcher preserves an exact directory without shell interpolation'
    }
    $shortcutHelperText = [IO.File]::ReadAllText($shortcutHelper)
    Assert-Entrypoint ($shortcutHelperText -notmatch '--model-family|--api-port|--port|--no-api-start' -and $shortcutHelperText -match '--source-dir' -and $shortcutHelperText -match '--work-dir') 'shortcut reads saved model and ports and can restart stopped services'
    Assert-Entrypoint ($shortcutHelperText -match '-WindowStyle Hidden' -and $shortcutHelperText -match '-RedirectStandardOutput' -and $shortcutHelperText -match '-RedirectStandardError') 'desktop launch stays hidden and keeps diagnostics'
    $quoteFunction = $shortcutHelperAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'ConvertTo-TinyStrataWindowsArgument' }, $true)
    Invoke-Expression $quoteFunction.Extent.Text
    Assert-Entrypoint ((ConvertTo-TinyStrataWindowsArgument 'C:\space path\') -eq '"C:\space path\\"') 'Windows argument quoting doubles trailing slashes before a closing quote'
    Assert-Entrypoint ((ConvertTo-TinyStrataWindowsArgument 'embedded"quote') -eq '"embedded\"quote"') 'Windows argument quoting escapes embedded quotes'
    Initialize-TinyStrataDesktopShortcut -SourceRoot $shortcutSource -WorkRoot $shortcutWork -DesktopDirectory $shortcutDesktop
    Assert-Entrypoint (@(Get-ChildItem -LiteralPath $shortcutDesktop -File).Count -eq 1 -and [IO.File]::ReadAllText($shortcutHelper) -eq $shortcutHelperText) 'reinstall refreshes one shortcut idempotently without duplicate launchers'
    Remove-Item -LiteralPath (Join-Path $shortcutWeb 'terminal-logo.ico')
    Initialize-TinyStrataDesktopShortcut -SourceRoot $shortcutSource -WorkRoot $shortcutWork -DesktopDirectory $shortcutDesktop
    $fallbackShortcut = [TinyStrata.WindowsShellLink]::Read($shortcutPath)
    Assert-Entrypoint ($fallbackShortcut.IconPath -eq (Join-Path $env:WINDIR 'System32\shell32.dll') -and $fallbackShortcut.IconIndex -eq 1) 'older UI assets retain a working shortcut with a fallback icon'
    Remove-Item -LiteralPath $shortcutPath
    New-Item -ItemType Directory -Path $shortcutPath | Out-Null
    Assert-EntrypointThrows { Initialize-TinyStrataDesktopShortcut -SourceRoot $shortcutSource -WorkRoot $shortcutWork -DesktopDirectory $shortcutDesktop } 'an existing directory at the shortcut path is never overwritten'
    Assert-Entrypoint ((Test-Path -LiteralPath $shortcutPath -PathType Container) -and [IO.File]::ReadAllText($shortcutHelper) -eq $shortcutHelperText) 'blocked shortcut creation preserves unrelated directory and helper contents'
} finally {
    $shortcutTempParent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\'
    if (-not $shortcutTempRoot.StartsWith($shortcutTempParent, [StringComparison]::OrdinalIgnoreCase) -or
        -not ([IO.Path]::GetFileName($shortcutTempRoot)).StartsWith('tinystrata-shortcut-test-')) { throw 'Refusing to remove an unexpected shortcut test directory.' }
    if (Test-Path -LiteralPath $shortcutTempRoot) { Remove-Item -LiteralPath $shortcutTempRoot -Recurse -Force }
}
$installerBody = $readinessAst.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Invoke-TinyStrataInstaller' }, $true)
$inspectBranch = $installerBody.Find({ param($node) $node -is [System.Management.Automation.Language.IfStatementAst] -and $node.Clauses[0].Item1.Extent.Text -eq '$InspectOnly' }, $true)
Assert-Entrypoint ($inspectBranch -and $inspectBranch.Extent.Text -notmatch 'Initialize-TinyStrata' -and $inspectBranch.Extent.Text -match '\breturn\b') 'CheckOnly remains an inspection path without dependency installation'
$rootRequirements = [IO.File]::ReadAllText((Join-Path $entrypointRoot 'requirements.txt'))
$uiRequirements = [IO.File]::ReadAllText((Join-Path $entrypointRoot 'ui\requirements.txt'))
Assert-Entrypoint ($rootRequirements -notmatch '(?im)^ddgs' -and $uiRequirements -match '(?m)^ddgs==9\.16\.1\s*$') 'DDGS is pinned in UI-only requirements'

[pscustomobject]@{
    Result = 'passed'
    PowerShell = $PSVersionTable.PSVersion.ToString()
    Checks = $entrypointChecks
    Installed = $false
    NetworkRequests = 0
    NativeProcesses = 0
} | ConvertTo-Json -Compress

# GitHub Actions forwards LASTEXITCODE from PowerShell. The launcher fixtures
# intentionally set it to nonzero; reaching this point means all checks passed.
exit 0
