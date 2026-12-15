#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$InstallRoot,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ExpectedSha256,
    [ValidatePattern('^[a-fA-F0-9]{40}$')][string]$ExpectedRevision,
    [ValidateSet('cuda', 'hip', 'sycl')][string]$Backend = 'cuda',
    [string]$UiArchive,
    [ValidatePattern('^[a-fA-F0-9]{64}$')][string]$UiSha256,
    [string]$StatusFile,
    [string]$UpdateCancelFile,
    [string]$UpdateSetup,
    [switch]$ValidateOnly
)
$ErrorActionPreference = 'Stop'
$encoding = New-Object Text.UTF8Encoding($false)
$runtimeLibraries = @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll')
$engineFiles = @('tinystrata.exe', 'tinystrata-gemma4.exe', 'tinystrata-lfm2.exe',
                 'tinystrata-inkling2.exe', 'tinystrata-vision.exe', 'strata_kq.dll')
# The host configuration and model store under runtime\.tinystrata are outside
# this list. Do not replace runtime as a whole.
$backendDirectory = @{ cuda = 'build'; hip = 'build-hip'; sycl = 'intel-stages' }[$Backend]
$payload = @('python', 'TinyStrata', "TinyStrata-work\$backendDirectory")
if ($UiArchive) { $payload += 'TinyStrataNative.exe' }
if ($Backend -eq 'cuda') {
    $payload += @($runtimeLibraries | ForEach-Object { "TinyStrata-work\runtime\$_" })
}
$markerKind = 'tinystrata-windows-api-beta'

function Assert-PlainPath {
    param([string]$Path)
    $candidate = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    if ($candidate -and ($candidate.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "The setup cannot replace a linked path: $Path"
    }
}

function Assert-PlainTree {
    param([string]$Path)
    foreach ($item in Get-ChildItem -LiteralPath $Path -Force) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "The setup cannot replace a linked path: $($item.FullName)"
        }
        if ($item.PSIsContainer) { Assert-PlainTree $item.FullName }
    }
}

function Get-StreamSha256 {
    param([IO.Stream]$Stream)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash($Stream)).Replace('-', '') }
    finally { $sha.Dispose() }
}

function Expand-VerifiedArchive {
    param([string]$Source, [string]$Destination, [string]$Sha256, [switch]$UiOverlay)
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stream = [IO.File]::Open($Source, 'Open', 'Read', 'Read')
    try {
        $actualHash = Get-StreamSha256 $stream
        if ($actualHash -ne $Sha256) {
            throw 'This ZIP does not match the published TinyStrata SHA-256. Select or download the release ZIP again.'
        }
        $stream.Position = 0
        $archiveFile = New-Object IO.Compression.ZipArchive($stream, [IO.Compression.ZipArchiveMode]::Read, $true)
        try {
            $seen = @{}
            foreach ($entry in $archiveFile.Entries) {
                $relative = $entry.FullName.Replace('\', '/').TrimEnd('/')
                $components = $relative.Split('/')
                if ($UiOverlay) {
                    $allowed = $relative -match '^TinyStrata/(ui|ui-packages)(/|$)' -or
                        $relative -in @('TinyStrata/portable_ui.py', 'TinyStrataNative.exe')
                } else {
                    $allowed = $relative -match "^(python|TinyStrata|TinyStrata-work/$backendDirectory)(/|$)" -or
                        ($Backend -eq 'cuda' -and $relative -match '^TinyStrata-work/runtime/[^/]+$' -and
                         $runtimeLibraries -contains $components[-1])
                }
                if (-not $allowed -or $relative -match '[:\x00]' -or
                    @($components | Where-Object { $_ -in @('', '.', '..') -or $_ -match '[. ]$' }).Count -gt 0 -or
                    $relative -match '\.(gguf|safetensors)$' -or
                    (($entry.ExternalAttributes -shr 16) -band 0xF000) -eq 0xA000 -or $seen.ContainsKey($relative)) {
                    throw "An unexpected path was found in the TinyStrata ZIP: $relative"
                }
                $seen[$relative] = $true
                $destinationFile = [IO.Path]::GetFullPath((Join-Path $Destination $relative.Replace('/', '\')))
                if (-not $destinationFile.StartsWith("$Destination\", [StringComparison]::OrdinalIgnoreCase)) {
                    throw "An unexpected path was found in the TinyStrata ZIP: $relative"
                }
                if ($entry.Name.Length -eq 0) {
                    [IO.Directory]::CreateDirectory($destinationFile) | Out-Null
                } else {
                    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destinationFile)) | Out-Null
                    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $destinationFile)
                }
            }
        } finally { $archiveFile.Dispose() }
    } finally { $stream.Dispose() }
}

function Confirm-Payload {
    param([string]$Root)
    $files = @('python\python.exe', 'TinyStrata\run.py', 'TinyStrata\serve\server.py',
               'TinyStrata\VERSION.json')
    if ($Backend -eq 'cuda') {
        $files += @('TinyStrata\cuda-build.json') +
            @($engineFiles | ForEach-Object { "TinyStrata-work\build\$_" }) +
            @($runtimeLibraries | ForEach-Object { "TinyStrata-work\runtime\$_" })
    } else {
        $files += @('TinyStrata\portable_api.py', 'TinyStrata\package-runtime.json')
    }
    foreach ($file in $files) {
        if (-not [IO.File]::Exists((Join-Path $Root $file))) {
            throw "The TinyStrata ZIP is missing $file."
        }
    }
    $version = [IO.File]::ReadAllText((Join-Path $Root 'TinyStrata\VERSION.json')) | ConvertFrom-Json
    if ($version.revision -notmatch '^[a-fA-F0-9]{40}$' -or
        ($ExpectedRevision -and $version.revision -ne $ExpectedRevision)) {
        throw 'The TinyStrata ZIP does not contain the expected source revision.'
    }
    if ($Backend -ne 'cuda') { return }
    if (Test-Path -LiteralPath (Join-Path $Root 'TinyStrata\package-runtime.json')) {
        throw 'Choose the CUDA TinyStrata package.'
    }
    $receipt = [IO.File]::ReadAllText((Join-Path $Root 'TinyStrata\cuda-build.json')) | ConvertFrom-Json
    if ($receipt.revision -ne $version.revision -or ($receipt.architectures -join ',') -ne '86,89,120') {
        throw 'The TinyStrata ZIP does not contain the expected CUDA release.'
    }
    $releaseEngines = $engineFiles
    if ($receipt.binaries.'tinystrata-qwen4.exe') {
        $qwen4 = $receipt.binaries.'tinystrata-qwen4.exe'
        if ('89' -notin $qwen4.sass -or '120' -notin $qwen4.sass -or
            -not $receipt.qwen4_tools.'prepare_qwen4.py' -or -not $receipt.qwen4_tools.'iq_pack.py') {
            throw 'The CUDA release lacks the required Qwen4 engine architectures or packer.'
        }
        $vocab = $receipt.qwen4_tools.PSObject.Properties['draft_vocab.bin']
        if ($vocab -and $vocab.Value -ne 'b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91') {
            throw 'The Qwen4 draft vocabulary does not match the pinned source.'
        }
        foreach ($tool in $receipt.qwen4_tools.PSObject.Properties) {
            if ($tool.Name -notmatch '^(?:[a-z_0-9]+\.py|draft_vocab\.bin)$' -or $tool.Value -notmatch '^[a-fA-F0-9]{64}$') {
                throw 'The CUDA release contains an invalid Qwen4 packer receipt.'
            }
            $path = Join-Path $Root "TinyStrata-work\build\qwen4-tools\$($tool.Name)"
            if (-not [IO.File]::Exists($path)) {
                throw "The extracted Qwen4 packer failed verification: $($tool.Name)"
            }
            $stream = [IO.File]::OpenRead($path)
            try { $actualHash = Get-StreamSha256 $stream }
            finally { $stream.Dispose() }
            if ($actualHash -ne $tool.Value) {
                throw "The extracted Qwen4 packer failed verification: $($tool.Name)"
            }
        }
        $releaseEngines += 'tinystrata-qwen4.exe'
    } elseif (Test-Path -LiteralPath (Join-Path $Root 'TinyStrata-work\build\tinystrata-qwen4.exe')) {
        throw 'The CUDA release contains an unverified Qwen4 engine.'
    }
    foreach ($engine in $releaseEngines) {
        $expected = $receipt.binaries.$engine.sha256
        $stream = [IO.File]::Open((Join-Path $Root "TinyStrata-work\build\$engine"), 'Open', 'Read', 'Read')
        try { $actual = Get-StreamSha256 $stream }
        finally { $stream.Dispose() }
        if ($expected -notmatch '^[a-fA-F0-9]{64}$' -or $actual -ne $expected) {
            throw "The extracted TinyStrata engine failed verification: $engine"
        }
    }
}

function Start-ProbePython {
    param([string]$Executable, [string]$WorkingDirectory, [string[]]$Arguments, [string]$LogPath)
    # All argument paths are local Windows paths without a trailing slash or a quote.
    $parameters = @{
        FilePath = $Executable; WorkingDirectory = $WorkingDirectory; WindowStyle = 'Hidden'
        ArgumentList = @($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
        RedirectStandardOutput = "$LogPath.out"; RedirectStandardError = "$LogPath.err"; PassThru = $true
    }
    # Windows PowerShell 5.1 has no Start-Process -Environment. The staged
    # API must only use the disposable key generated by the installer.
    $inheritedKeys = @{}
    try {
        foreach ($name in @('STRATA_API_KEY', 'TINYSTRATA_API_KEY')) {
            $inheritedKeys[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $null, 'Process')
        }
        Start-Process @parameters
    } finally {
        foreach ($name in $inheritedKeys.Keys) {
            [Environment]::SetEnvironmentVariable($name, $inheritedKeys[$name], 'Process')
        }
    }
}

function Confirm-UiPayload {
    param([string]$Root, [string]$Log)
    foreach ($relative in @('TinyStrataNative.exe', 'TinyStrata\ui\native\desktop.py',
            'TinyStrata\portable_ui.py', 'TinyStrata\ui\server.py', 'TinyStrata\ui\desktop_update.py',
            'TinyStrata\ui\web\index.html', 'TinyStrata\ui-packages\ddgs\__init__.py')) {
        if (-not [IO.File]::Exists((Join-Path $Root $relative))) {
            throw "The TinyStrata UI ZIP is missing $relative."
        }
    }
    $pythonPath = Join-Path $Root 'python\python312._pth'
    if (-not [IO.File]::Exists($pythonPath)) { throw 'The TinyStrata UI requires the packaged Python 3.12 runtime.' }
    $newLine = [Environment]::NewLine
    [IO.File]::AppendAllText($pythonPath, $newLine + '..\TinyStrata\ui-packages' + $newLine, $encoding)
    $python = Join-Path $Root 'python\python.exe'
    $probe = "from ddgs.ddgs import DDGS; from ddgs.engines.yahoo import Yahoo; import sqlite3, ui.server, ui.desktop_update; print('TinyStrata UI dependencies verified.')"
    $check = Start-ProbePython $python $Root @('-I', '-B', '-c', $probe) $Log
    try {
        if (-not $check.WaitForExit(30000)) { throw 'The TinyStrata UI dependency check timed out.' }
        $response = Get-Content -LiteralPath "$Log.out" -Encoding UTF8
        if ($response -notcontains 'TinyStrata UI dependencies verified.') {
            $details = (Get-Content -LiteralPath "$Log.err" -Encoding UTF8 -Tail 8) -join $newLine
            throw "The TinyStrata UI dependencies could not be loaded. $details"
        }
    } finally {
        if (-not $check.HasExited) { $check.Kill(); $check.WaitForExit() }
        $check.Dispose()
    }
}

function Invoke-PortableCheck {
    param([string]$Root, [string]$Log, [string[]]$Arguments, [string]$Success, [int]$TimeoutSeconds = 90)
    $app = Join-Path $Root 'TinyStrata'
    $python = Join-Path $Root 'python\python.exe'
    $command = @('-B', (Join-Path $app 'portable_api.py')) + $Arguments
    $check = Start-ProbePython $python $app $command $Log
    try {
        if (-not $check.WaitForExit($TimeoutSeconds * 1000)) { throw 'The TinyStrata runtime preparation timed out.' }
        $response = Get-Content -LiteralPath "$Log.out" -Encoding UTF8
        if ($response -notcontains $Success) {
            $details = (Get-Content -LiteralPath "$Log.err" -Encoding UTF8 -Tail 8) -join [Environment]::NewLine
            throw ("The TinyStrata runtime check failed. $details".Trim())
        }
    } finally {
        if (-not $check.HasExited) { $check.Kill(); $check.WaitForExit() }
        $check.Dispose()
    }
}

function Get-ProbeResponse {
    param([string]$Url, [string]$Key)
    $request = [Net.HttpWebRequest][Net.WebRequest]::Create($Url)
    $request.Proxy = $null
    $request.AllowAutoRedirect = $false
    $request.KeepAlive = $false
    $request.Timeout = 2000
    $request.ReadWriteTimeout = 2000
    $request.Headers['Authorization'] = "Bearer $Key"
    $response = $request.GetResponse()
    try {
        $reader = New-Object IO.StreamReader($response.GetResponseStream(), [Text.Encoding]::UTF8)
        try { $reader.ReadToEnd() | ConvertFrom-Json }
        finally { $reader.Dispose() }
    } finally { $response.Dispose() }
}

function Confirm-ModelFreeStartup {
    param([string]$Root, [string]$Scratch)
    $listener = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try { $port = $listener.LocalEndpoint.Port }
    finally { $listener.Stop() }
    $key = [Guid]::NewGuid().ToString('N')
    $python = Join-Path $Root 'python\python.exe'
    $app = Join-Path $Root 'TinyStrata'
    $config = Join-Path $Scratch 'probe-config.json'
    $arguments = @('-B', (Join-Path $app 'run.py'), '--backend', 'cuda', '--model-family', 'gemma4',
                   '--config', $config, '--exe', (Join-Path $Root 'TinyStrata-work\build\tinystrata-gemma4.exe'),
                   '--vision-exe', (Join-Path $Root 'TinyStrata-work\build\tinystrata-vision.exe'),
                   '--lib-dir', (Join-Path $Root 'TinyStrata-work\runtime'), '--vision', 'no',
                   '--host', '127.0.0.1', '--port', "$port", '--api-key', $key, '--configure-only')
    if ($Backend -ne 'cuda') {
        $arguments = @('-B', (Join-Path $app 'portable_api.py'), '--model-family', 'gemma4',
                       '--config', $config, '--vision', 'no', '--host', '127.0.0.1',
                       '--port', "$port", '--api-key', $key, '--configure-only')
    }
    $log = Join-Path $Scratch 'probe'
    $probeProcess = Start-ProbePython $python $app $arguments "$log-configure"
    try {
        # The detached process object in Windows PowerShell can lack ExitCode.
        # In that case, require its own fresh model-free configuration below.
        if (-not $probeProcess.WaitForExit(90000) -or ($null -ne $probeProcess.ExitCode -and $probeProcess.ExitCode -ne 0) -or
            -not [IO.File]::Exists($config)) {
            $details = (Get-Content -LiteralPath "$log-configure.err" -Encoding UTF8 -Tail 5) -join [Environment]::NewLine
            throw ("The prebuilt TinyStrata runtime could not prepare its startup check (exit $($probeProcess.ExitCode)). $details".Trim())
        }
        $configuration = [IO.File]::ReadAllText($config) | ConvertFrom-Json
        if ($configuration.model_bootstrap -ne $true) { throw 'The startup check did not select model-free mode.' }
    } finally {
        if (-not $probeProcess.HasExited) { $probeProcess.Kill(); $probeProcess.WaitForExit() }
        $probeProcess.Dispose()
    }
    $probeProcess = Start-ProbePython $python $app @('-B', '-m', 'serve.server', '--engine', 'tinystrata',
                                                    '--config', $config, '--port', "$port", '--api-key', $key) $log
    try {
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $lastFailure = 'The API did not respond.'
        while ($clock.Elapsed.TotalSeconds -lt 30 -and -not $probeProcess.HasExited) {
            $route = '/health'
            try {
                $health = Get-ProbeResponse "http://127.0.0.1:$port$route" $key
                if ($health.service -eq 'strata' -and $health.status -eq 'ok' -and
                    $health.loaded -eq $false -and $health.model -eq 'gemma-4-26b-a4b-it') {
                    $route = '/v1/models'
                    $catalog = Get-ProbeResponse "http://127.0.0.1:$port$route" $key
                    if ($catalog.object -eq 'list') { return }
                    $lastFailure = 'The API did not return a model list.'
                } else {
                    $lastFailure = 'The API did not report an unloaded Gemma model.'
                }
            } catch {
                $lastFailure = "$route $($_.Exception.Message)"
            }
            Start-Sleep -Milliseconds 200
        }
        $details = (Get-Content -LiteralPath "$log.err" -Encoding UTF8 -Tail 5) -join [Environment]::NewLine
        if ($probeProcess.HasExited -and $null -ne $probeProcess.ExitCode) {
            $lastFailure = "API process exit code $($probeProcess.ExitCode). $lastFailure"
        }
        throw ("The prebuilt TinyStrata API did not pass its model-free startup check. $lastFailure $details".Trim())
    } finally {
        if (-not $probeProcess.HasExited) { $probeProcess.Kill(); $probeProcess.WaitForExit() }
        $probeProcess.Dispose()
    }
}

function Test-InstallBusy {
    param([string]$Root)
    $hostFolder = $null
    if ($Root -match '^(?<host>.+)\\runtime\\(?:bundled\\)?tinystrata$') {
        $hostFolder = $Matches['host']
    }
    foreach ($process in Get-CimInstance Win32_Process -Property ProcessId, ExecutablePath) {
        # Only the installer in this release's cache is expected to remain open.
        if ($UpdateSetup -and $process.ExecutablePath -eq $UpdateSetup) { continue }
        if ($process.ExecutablePath -and
            ($process.ExecutablePath.StartsWith("$Root\", [StringComparison]::OrdinalIgnoreCase) -or
             ($hostFolder -and [IO.Path]::GetDirectoryName($process.ExecutablePath) -eq $hostFolder))) {
            return $true
        }
    }
    return $false
}

function Assert-InstallIdle {
    param([string]$Root)
    if (Test-InstallBusy $Root) { throw 'An application is using this folder. Close it and try again.' }
}

function Wait-ForUpdateWindow {
    param([string]$Root)
    # Everything is staged beside the installation, so wait only at the switch.
    # Never terminate an active chat, an API client, or an unrelated installation.
    if (Test-InstallBusy $Root) {
        Write-Output 'update:wait'
        $timer = [Diagnostics.Stopwatch]::StartNew()
        do {
            Start-Sleep -Milliseconds 750
            if ([IO.File]::Exists($UpdateCancelFile)) { throw 'Update cancelled.' }
            if ($timer.Elapsed.TotalMinutes -ge 10) { throw 'An application is using this folder. Close it and try again.' }
        } while (Test-InstallBusy $Root)
    }
    if ([IO.File]::Exists($UpdateCancelFile)) { throw 'Update cancelled.' }
    Write-Output 'update:switch'
}

function Assert-InstallEdition {
    param([string]$Root)
    if (-not [IO.File]::Exists((Join-Path $Root 'TinyStrata\run.py'))) { return }
    $isInstalledUi = [IO.File]::Exists((Join-Path $Root 'TinyStrata\portable_ui.py'))
    if ($isInstalledUi -and -not $UiArchive) {
        throw 'Update this desktop installation with TinyStrataUISetup.exe.'
    }
    if (-not $isInstalledUi -and $UiArchive) {
        throw 'Choose a separate folder for the TinyStrata desktop installation.'
    }
}

function Enter-SetupGuard {
    param([string]$Path)
    Assert-PlainPath $Path
    try { $stream = [IO.File]::Open($Path, 'OpenOrCreate', 'ReadWrite', 'Read') }
    catch { throw 'Another setup may be updating this TinyStrata installation, or this folder is not writable.' }
    try {
        $interrupted = $stream.Length -gt 0
        if ($interrupted) {
            if ($stream.Length -gt 65536) { throw 'Unrecognized existing TinyStrata update marker.' }
            $raw = New-Object byte[] ([int]$stream.Length)
            if ($stream.Read($raw, 0, $raw.Length) -ne $raw.Length) { throw 'Cannot read the existing TinyStrata update marker.' }
            try { $old = $encoding.GetString($raw) | ConvertFrom-Json }
            catch { throw 'Unrecognized existing TinyStrata update marker. Run the original installer to repair it.' }
            if ($old.schema -ne 1 -or $old.kind -ne $markerKind) {
                throw 'An earlier TinyStrata update must be repaired with the original installer.'
            }
        }
        $owner = [Diagnostics.Process]::GetCurrentProcess()
        $epoch = [DateTime]::SpecifyKind([DateTime]'1970-01-01', [DateTimeKind]::Utc)
        $token = [Guid]::NewGuid().ToString('N')
        $marker = @{
            schema = 1; kind = $markerKind; pid = $owner.Id; token = $token
            started_unix = ($owner.StartTime.ToUniversalTime() - $epoch).TotalSeconds
        } | ConvertTo-Json -Compress
        $raw = $encoding.GetBytes($marker)
        $stream.Position = 0
        $stream.SetLength(0)
        $stream.Write($raw, 0, $raw.Length)
        $stream.Flush($true)
        return [pscustomobject]@{ Path = $Path; Stream = $stream; Token = $token; Interrupted = $interrupted }
    } catch {
        $stream.Dispose()
        throw
    }
}

function Exit-SetupGuard {
    param($Guard, [bool]$KeepMarker)
    $Guard.Stream.Dispose()
    if ($KeepMarker) { return }
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        try {
            if ([IO.File]::Exists($Guard.Path)) {
                $marker = [IO.File]::ReadAllText($Guard.Path) | ConvertFrom-Json
                if ($marker.token -eq $Guard.Token) { [IO.File]::Delete($Guard.Path) }
            }
            return
        } catch {
            if ($attempt -eq 4) { throw 'Setup could not clear its update marker. Run the setup again to repair the installation.' }
            Start-Sleep -Milliseconds 30
        }
    }
}

function Move-ExactPath {
    param([string]$From, [string]$To)
    if ([IO.Directory]::Exists($From)) { [IO.Directory]::Move($From, $To) }
    else { [IO.File]::Move($From, $To) }
}

function Install-VerifiedPayload {
    param([string]$Root, [string]$Incoming, [string]$Scratch)
    foreach ($path in @($Root, (Join-Path $Root 'TinyStrata-work'), (Join-Path $Root 'TinyStrata-work\runtime')) +
                        @($payload | ForEach-Object { Join-Path $Root $_ })) {
        Assert-PlainPath $path
    }
    Assert-InstallIdle $Root
    $work = Join-Path $Root 'TinyStrata-work'
    [IO.Directory]::CreateDirectory($work) | Out-Null
    $guard = Enter-SetupGuard (Join-Path $work '.tinystrata-installing.json')
    $keepMarker = $guard.Interrupted
    try {
        Assert-InstallIdle $Root
        Assert-InstallEdition $Root
        $oldSource = Join-Path $Root 'TinyStrata'
        $backendManifest = Join-Path $oldSource 'package-runtime.json'
        if ([IO.File]::Exists($backendManifest)) {
            Assert-PlainPath $backendManifest
            $oldBackend = ([IO.File]::ReadAllText($backendManifest) | ConvertFrom-Json).backend
            if ($oldBackend -ne $Backend) { throw 'Choose a separate installation folder for this GPU backend.' }
        } elseif ($Backend -ne 'cuda' -and (Test-Path -LiteralPath $oldSource) -and -not $guard.Interrupted) {
            throw 'Choose a separate installation folder for this GPU backend.'
        }
        $hadFiles = @($payload | Where-Object { Test-Path -LiteralPath (Join-Path $Root $_) }).Count -gt 0
        if ($hadFiles -and -not $guard.Interrupted -and
            -not ([IO.File]::Exists((Join-Path $Root 'TinyStrata\run.py')) -and
                  [IO.File]::Exists((Join-Path $Root 'python\python.exe')) -and
                  [IO.Directory]::Exists((Join-Path $work $backendDirectory)) -and
                  ($Backend -ne 'cuda' -or [IO.File]::Exists((Join-Path $work 'build\tinystrata-gemma4.exe'))))) {
            throw 'Choose an empty folder or an existing TinyStrata bundle folder. The setup will not replace an unrelated Python or application folder.'
        }
        foreach ($part in $payload) {
            $existing = Join-Path $Root $part
            if ([IO.Directory]::Exists($existing)) { Assert-PlainTree $existing }
        }
        $previous = Join-Path $Scratch 'previous'
        $fromLive = New-Object 'System.Collections.Generic.List[string]'
        $toLive = New-Object 'System.Collections.Generic.List[string]'
        try {
            foreach ($part in $payload) {
                $live = Join-Path $Root $part
                $prior = Join-Path $previous $part
                [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($live)) | Out-Null
                if (Test-Path -LiteralPath $live) {
                    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($prior)) | Out-Null
                    Move-ExactPath $live $prior
                    $fromLive.Add($part)
                }
                Move-ExactPath (Join-Path $Incoming $part) $live
                $toLive.Add($part)
            }
            # Retain at most one previous payload. Preserve any existing backup.
            $previousRoot = Join-Path $work '.tinystrata-previous'
            if ($fromLive.Count -gt 0 -and -not (Test-Path -LiteralPath $previousRoot)) {
                Move-ExactPath $previous $previousRoot
            }
            $keepMarker = $false
        } catch {
            $failure = $_
            try {
                for ($index = $toLive.Count - 1; $index -ge 0; $index--) {
                    $part = $toLive[$index]
                    Move-ExactPath (Join-Path $Root $part) (Join-Path $Incoming $part)
                }
                for ($index = $fromLive.Count - 1; $index -ge 0; $index--) {
                    $part = $fromLive[$index]
                    Move-ExactPath (Join-Path $previous $part) (Join-Path $Root $part)
                }
            } catch {
                $keepMarker = $true
                throw "The update could not restore all old files. Run setup again to repair it. The staged files and backup are at $Scratch. $_"
            }
            throw $failure
        }
    } finally {
        # Incomplete updates retain the marker to guard startup during repair.
        Exit-SetupGuard $guard $keepMarker
    }
}

$scratch = $null
$exitCode = 0
try {
    if ([bool]$UiArchive -xor [bool]$UiSha256) {
        throw 'The TinyStrata UI archive and its SHA-256 must be provided together.'
    }
    $root = [IO.Path]::GetFullPath($InstallRoot).TrimEnd('\')
    if ($UpdateSetup -and (-not $UpdateCancelFile -or -not $UiArchive -or
        $UpdateSetup -notmatch ('^' + [regex]::Escape("$root\TinyStrata-work\runtime\ui\updates\") +
            'v\d+(?:\.\d+){3}\\TinyStrataUISetup\.exe$'))) {
        throw 'Invalid desktop update location.'
    }
    $parent = [IO.Path]::GetDirectoryName($root)
    if ($root -notmatch '^[a-zA-Z]:\\.+$' -or -not $parent) {
        throw 'Choose a folder on a local Windows drive.'
    }
    for ($directory = $root; $directory; $directory = [IO.Path]::GetDirectoryName($directory)) {
        Assert-PlainPath $directory
    }
    if (-not $UpdateCancelFile) { Assert-InstallIdle $root }
    Assert-InstallEdition $root
    $scratch = Join-Path $parent ('.tinystrata-setup-' + [Guid]::NewGuid().ToString('N'))
    $incoming = Join-Path $scratch 'package'
    [IO.Directory]::CreateDirectory($incoming) | Out-Null
    Expand-VerifiedArchive $Archive $incoming $ExpectedSha256
    Confirm-Payload $incoming
    if ($UiArchive) {
        Expand-VerifiedArchive $UiArchive $incoming $UiSha256 -UiOverlay
        Confirm-UiPayload $incoming (Join-Path $scratch 'ui-check')
    }
    if ($Backend -ne 'cuda') {
        Invoke-PortableCheck $incoming (Join-Path $scratch 'package-check') @('--verify-package', '--expected-backend', $Backend) 'TinyStrata package verified.'
    }
    if ($ValidateOnly) {
        Write-Output 'TinyStrata package verified.'
    } else {
        if ($UpdateCancelFile) { Write-Output 'update:runtime' }
        if ($Backend -eq 'hip') {
            $prepare = @('--prepare-runtime', (Join-Path $scratch 'amd-downloads'),
                         '--previous-hip-sdk', (Join-Path $root 'TinyStrata-work\build-hip\hip-sdk'))
            Invoke-PortableCheck $incoming (Join-Path $scratch 'runtime-preparation') $prepare 'TinyStrata runtime prepared.' 1200
        }
        if ($Backend -ne 'cuda') {
            Invoke-PortableCheck $incoming (Join-Path $scratch 'device-check') @('--check-device') 'TinyStrata GPU verified.'
        }
        if ($UpdateCancelFile) { Write-Output 'update:probe' }
        Confirm-ModelFreeStartup $incoming $scratch
        if ($UpdateCancelFile) { Wait-ForUpdateWindow $root }
        Install-VerifiedPayload $root $incoming $scratch
        if ($UpdateCancelFile) { Write-Output 'update:done' }
        Write-Output 'TinyStrata installed.'
    }
} catch {
    $exitCode = 1
    $failureMessage = $_.Exception.Message
    Write-Verbose $_.ScriptStackTrace
    if ($StatusFile) { [IO.File]::WriteAllText($StatusFile, $failureMessage, $encoding) }
    Write-Output $failureMessage
} finally {
    if ($scratch -and [IO.Directory]::Exists($scratch) -and
        ($exitCode -eq 0 -or -not $failureMessage.Contains('The staged files and backup are at'))) {
        # This unique directory contains only this invocation's payload and probe files.
        $resolvedScratch = (Resolve-Path -LiteralPath $scratch).ProviderPath
        if ($resolvedScratch -eq $scratch -and [IO.Path]::GetDirectoryName($resolvedScratch) -eq $parent -and
            [IO.Path]::GetFileName($resolvedScratch) -match '^\.tinystrata-setup-[a-fA-F0-9]{32}$') {
            Remove-Item -LiteralPath $resolvedScratch -Recurse -Force
        }
    }
}
if ($exitCode -eq 0 -and $StatusFile) { [IO.File]::WriteAllText($StatusFile, '', $encoding) }
exit $exitCode
