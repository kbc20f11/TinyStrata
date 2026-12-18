#Requires -Version 5.1
<#
.SYNOPSIS
Install and start TinyStrata on Windows.
.DESCRIPTION
Run with: irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install.ps1' | iex
Uses local sources when available, otherwise downloads them from GitHub.
The API loads the selected model if it is already installed. Use -DownloadModel
to install it as part of API-only setup.
Other downloads use official Python, NVIDIA, AMD, llama.cpp and Microsoft endpoints.
The selected GPU driver must already be installed. AMD builds use the private
pinned ROCm 10.2.0a20260930 SDK (HIP 7.17) by default; -HipDirectory selects a
custom SDK. No persistent PATH or execution policy changes are made. Runtime
data stays in the sibling TinyStrata-work folder.
Intel-only machines can select SYCL; NVIDIA/AMD priority is retained.
-Backend sycl selects it explicitly, and -SelectBackend offers an optional console
menu. Published runtimes use pinned archive/manifest/exe hashes; an offline
-IntelRuntimeDirectory remains available. No Intel SDK/driver is installed.
Intel uses separate config-sycl.json and ui-sycl history/settings.
#>
[CmdletBinding()]
param(
    [string]$SourceDir,
    [string]$WorkDir,
    [ValidateSet('auto', 'cuda', 'hip', 'sycl')][string]$Backend = 'auto',
    # Optional menu only; ordinary/noninteractive installs never call Read-Host.
    [switch]$SelectBackend,
    # Optional offline override; otherwise use the pinned published runtime catalog.
    [string]$IntelRuntimeDirectory,
    [ValidateSet('generic','b390-qwen36','b390-tiel-coder','b390-gemma4','b390-lfm25','b390-clover','b390-qwen4')][string]$IntelProfile = 'b390-qwen36',
    [string]$HipDirectory,
    # An omitted value is empty under irm | iex and selects GPU auto-detection.
    [ValidatePattern('^(gfx[0-9a-f]+(;gfx[0-9a-f]+)*)?$')][string]$HipArchitectures,
    [ValidateSet('qwen36', 'qwen3.6', 'lfm2', 'lfm2.5', 'gemma4', 'gemma-4', 'clover', 'tiel', 'tiel-coder', 'inkling2', 'inkling-2-mini', 'qwen4')][string]$ModelFamily = 'qwen36',
    # Omission preserves each model's selection. Intel images require a new
    # verified image-capable runtime and are enabled only by explicit choice.
    [ValidateSet('', 'gpu', 'cpu', 'no')][string]$Vision,
    [ValidateRange(0, 65535)][int]$Port = 0,
    [switch]$WithUI,
    [ValidateRange(1, 65535)][int]$UiPort = 3000,
    [switch]$NoStart,
    [switch]$DownloadModel,
    [switch]$SkipModelDownload,
    [switch]$CheckOnly,
    [switch]$Rebuild,
    [switch]$Update,
    # Used by the distribution builder when dot-sourcing the installer.
    [Parameter(DontShow = $true)][switch]$BuildHelpersOnly,
    # Passed by the UI bootstrap after it resolves main once.
    [ValidatePattern('^([a-f0-9]{40})?$')][string]$SourceRevision
)

function Get-VerifiedDownload {
    param([string]$Uri, [string]$Destination, [string]$Sha256)
    if ($Sha256 -notmatch '^[a-fA-F0-9]{64}$' -or ([Uri]$Uri).Scheme -ne 'https') { throw 'Invalid verified download parameters.' }
    if ((Test-Path -LiteralPath $Destination -PathType Leaf) -and (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $Sha256) { return $Destination }
    New-Item -ItemType Directory -Path (Split-Path -Parent $Destination) -Force | Out-Null
    $partial = $Destination + '.part'
    Write-Host "Downloading $([IO.Path]::GetFileName($Destination))..."
    Get-TinyStrataOfficialFile -Uri $Uri -Destination $partial
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $Sha256) { throw "Download checksum mismatch: $Destination" }
    Move-Item -LiteralPath $partial -Destination $Destination -Force
    return $Destination
}

# Local source-build fallback, used only when no native engine is available.
# Reference: https://github.com/microsoft/vswhere/wiki/Find-VC
# Reference: https://docs.nvidia.com/cuda/archive/13.2.2/cuda-installation-guide-microsoft-windows/index.html

function Get-TinyStrataOfficialFile {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$Uri, [Parameter(Mandatory = $true)][string]$Destination)
    $parent = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    if (([Uri]$Uri).Scheme -ne 'https') { throw 'Official downloads require HTTPS.' }
    $client = New-Object Net.WebClient
    try {
        $download = $client.DownloadFileTaskAsync([Uri]$Uri, $Destination)
        $deadline = [DateTime]::UtcNow.AddMinutes(45)
        while (-not $download.Wait(15000)) {
            Write-Host "Still downloading $([IO.Path]::GetFileName($Destination))..."
            if ([DateTime]::UtcNow -gt $deadline) { $client.CancelAsync(); throw 'Download timed out; run the installer again to retry.' }
        }
        $null = $download.GetAwaiter().GetResult()
    } finally { $client.Dispose() }
}

function Test-TinyStrataSource {
    param([string]$Directory)
    foreach ($name in @('run.py', 'requirements.txt', 'CMakeLists.txt', 'serve\server.py')) {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory $name) -PathType Leaf)) { return $false }
    }
    return $true
}

function Assert-TinyStrataSourceDestination {
    param([string]$Directory)
    if (Test-Path -LiteralPath $Directory) {
        $item = Get-Item -LiteralPath $Directory -Force
        if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            @(Get-ChildItem -LiteralPath $Directory -Force).Count -gt 0) {
            throw "Source destination is not an empty directory: $Directory. Choose another -SourceDir; existing files were left unchanged."
        }
    }
}

function Get-TinyStrataSourceFingerprint {
    param([string]$Directory, [switch]$NativeOnly, [ValidateSet('cuda','hip')][string]$Backend = 'cuda')
    $root = [IO.Path]::GetFullPath($Directory).TrimEnd('\')
    $files = New-Object 'System.Collections.Generic.List[string]'
    $pending = New-Object 'System.Collections.Generic.Stack[string]'
    if ($NativeOnly) {
        $files.Add((Join-Path $root 'CMakeLists.txt'))
        $qwen4Patch = Join-Path $root 'benchmark\qwen4_lite_upstream.patch'
        if (Test-Path -LiteralPath $qwen4Patch -PathType Leaf) { $files.Add($qwen4Patch) }
        foreach ($name in @('src', 'include', 'cmake', 'third_party')) { $pending.Push((Join-Path $root $name)) }
    } else { $pending.Push($root) }
    while ($pending.Count) {
        $directoryPath = $pending.Pop()
        $directoryItem = Get-Item -LiteralPath $directoryPath -Force -ErrorAction Stop
        if ($directoryItem.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Cannot fingerprint linked source paths.' }
        foreach ($item in Get-ChildItem -LiteralPath $directoryPath -Force -ErrorAction Stop) {
            # These are isolated by the CMake SYCL branch's early return. Do
            # not exclude unknown directories/headers: actual build dependencies
            # below also bind any future cross-backend include of these files.
            $relative = $item.FullName.Substring($root.Length + 1).Replace('\', '/')
            if ($NativeOnly -and ($relative -in @('src/intel','include/strata/intel') -or
                $relative -in @('cmake/sycl_backend.cmake','cmake/build-intel.ps1','cmake/install-intel-runtime.ps1',
                    'cmake/install-intel-ui-runtimes.ps1','cmake/intel-runtime-package.ps1','cmake/intel-runtime-catalog.json','cmake/stage-intel-runtime.ps1','cmake/stage-intel-runtime.md'))) { continue }
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Cannot fingerprint linked source paths.' }
            if ($item.PSIsContainer) { $pending.Push($item.FullName) }
            elseif ($item.FullName -ne (Join-Path $root '.tinystrata-source.json')) { $files.Add($item.FullName) }
        }
    }
    $text = New-Object Text.StringBuilder
    if ($NativeOnly) { $null = $text.Append("tinystrata-native-v2`nbackend=").Append($Backend).Append("`n") }
    # Culture/host collation differs between Windows PowerShell and pwsh.
    $files.Sort([StringComparer]::Ordinal)
    foreach ($path in $files) {
        $relative = $path.Substring($root.Length + 1).Replace('\', '/')
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        $null = $text.Append($relative).Append([char]0).Append($hash).Append("`n")
    }
    if ($NativeOnly) {
        # Build flags are native inputs too; ordinary installer/UI edits are not.
        $tokens = $null; $errors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile((Join-Path $root 'install.ps1'), [ref]$tokens, [ref]$errors)
        if ($errors.Count) { throw 'Cannot fingerprint invalid native build policy.' }
        $definitions = @{}
        foreach ($definition in $ast.FindAll({param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst]}, $true)) { $definitions[$definition.Name] = $definition }
        $policy = New-Object 'System.Collections.Generic.Stack[string]'
        foreach ($name in @('Invoke-TinyStrataPortableBuild','Get-TinyStrataBuildArchitectures','Get-TinyStrataSourceFingerprint')) { $policy.Push($name) }
        $visited = @{}
        while ($policy.Count) {
            $name = $policy.Pop()
            if ($visited.ContainsKey($name)) { continue }
            if (-not $definitions.ContainsKey($name)) { throw "Native build policy is missing: $name" }
            $visited[$name] = $true
            foreach ($command in $definitions[$name].FindAll({param($node) $node -is [System.Management.Automation.Language.CommandAst]}, $true)) {
                $callee = $command.GetCommandName()
                if ($callee -and $definitions.ContainsKey($callee)) { $policy.Push($callee) }
            }
        }
        $policyNames = New-Object 'System.Collections.Generic.List[string]'
        foreach ($name in $visited.Keys) { $policyNames.Add($name) }
        $policyNames.Sort([StringComparer]::Ordinal)
        foreach ($name in $policyNames) {
            $null = $text.Append($name).Append([char]0).Append($definitions[$name].Extent.Text.Replace("`r`n", "`n")).Append("`n")
        }
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text.ToString())))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

function Test-TinyStrataSourceRevision {
    param([string]$Directory, [string]$Revision)
    if ($Revision -notmatch '^[a-f0-9]{40}$') { return $false }
    try {
        $stamp = Get-Content -LiteralPath (Join-Path $Directory '.tinystrata-source.json') -Raw -ErrorAction Stop | ConvertFrom-Json
        return ($stamp.schema -eq 1 -and $stamp.revision -eq $Revision -and
                $stamp.tree_fingerprint -eq (Get-TinyStrataSourceFingerprint -Directory $Directory))
    } catch { return $false }
}

function Get-TinyStrataNativeFlagFingerprint {
    $text = New-Object Text.StringBuilder
    foreach ($name in @('CFLAGS','CXXFLAGS','CUDAFLAGS','HIPFLAGS','LDFLAGS','CL','_CL_','LINK',
        'NVCC_PREPEND_FLAGS','NVCC_APPEND_FLAGS','NVCC_CCBIN','CC','CXX','CUDACXX','HIPCXX','CUDAHOSTCXX','HIPHOSTCXX',
        'CUDAARCHS','HIPARCHS','CMAKE_TOOLCHAIN_FILE','CMAKE_PREFIX_PATH','CMAKE_GENERATOR_TOOLSET','CMAKE_GENERATOR_PLATFORM')) {
        $null = $text.Append($name).Append([char]0).Append([Environment]::GetEnvironmentVariable($name,'Process')).Append("`n")
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text.ToString())))).Replace('-','').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

function Get-TinyStrataNativeBuildInputs {
    param([string]$Directory, [string]$SourceRoot, $Tools, [string]$Backend, [string]$ToolkitRoot, [string]$Architectures, $CudaHost)
    # Capture the actual Ninja dependency graph after a successful build, not
    # an optimistic hand-maintained SDK/header list. Unknown/missing evidence
    # produces a non-reusable generation, never a trusted legacy stamp.
    try {
        $root = [IO.Path]::GetFullPath($Directory)
        $paths = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
        foreach ($path in @((Join-Path $root 'CMakeCache.txt'),(Join-Path $root 'build.ninja'),$Tools.CMake,$Tools.Ninja,$Tools.DevCmd)) {
            if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw 'Missing native toolchain/build record.' }
            $null = $paths.Add((Resolve-Path -LiteralPath $path).Path)
        }
        $cache = Get-Content -LiteralPath (Join-Path $root 'CMakeCache.txt')
        $compilers = @{}
        foreach ($line in $cache) {
            if ($line -match '^CMAKE_(C|CXX|CUDA|CUDA_HOST|HIP)_COMPILER:[^=]*=(.+)$') {
                $compilers[$Matches[1]] = $Matches[2]; $null = $paths.Add([IO.Path]::GetFullPath($Matches[2]))
            } elseif ($line -match '^CMAKE_(LINKER|RC_COMPILER|MT|AR):[^=]*=(.+)$' -and (Test-Path -LiteralPath $Matches[2] -PathType Leaf)) {
                $null = $paths.Add([IO.Path]::GetFullPath($Matches[2]))
            }
        }
        if (-not $compilers.CXX -or -not $compilers[$Backend.ToUpperInvariant()]) { throw 'Unresolved native compiler identity.' }
        if ($CudaHost -and (-not $compilers.CUDA_HOST -or
            -not [string]::Equals([IO.Path]::GetFullPath($compilers.CUDA_HOST), $CudaHost.Compiler, [StringComparison]::OrdinalIgnoreCase) -or
            -not [string]::Equals([IO.Path]::GetFullPath($compilers.CXX), $CudaHost.Compiler, [StringComparison]::OrdinalIgnoreCase))) {
            throw 'The configured CUDA and C++ host compilers do not match the selected MSVC toolset.'
        }
        foreach ($relative in @('version.json','version.txt','bin\ptxas.exe','bin\nvlink.exe','nvvm\bin\cicc.exe')) {
            $path = Join-Path $ToolkitRoot $relative
            if (Test-Path -LiteralPath $path -PathType Leaf) { $null = $paths.Add([IO.Path]::GetFullPath($path)) }
        }
        if ($Tools.VisualStudio) {
            $versionPolicy = Join-Path $Tools.VisualStudio 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt'
            if (-not (Test-Path -LiteralPath $versionPolicy -PathType Leaf)) { throw 'Unresolved MSVC default toolchain version.' }
            $null = $paths.Add([IO.Path]::GetFullPath($versionPolicy))
        }
        $dependencies = @(& $Tools.Ninja -C $root -t deps 2>$null)
        if ($LASTEXITCODE -ne 0) { throw 'Cannot enumerate native header dependencies.' }
        $dependencyCount = 0
        foreach ($line in $dependencies) {
            if ($line -match '^    (.+)$') {
                $path = $Matches[1]
                if (-not [IO.Path]::IsPathRooted($path)) { $path = Join-Path $root $path }
                if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw 'Incomplete native header dependency.' }
                $null = $paths.Add([IO.Path]::GetFullPath($path)); $dependencyCount++
            }
        }
        if (-not $dependencyCount) { throw 'Empty native header dependency proof.' }
        $commands = @(& $Tools.Ninja -C $root -t commands 2>$null)
        if ($LASTEXITCODE -ne 0 -or -not $commands.Count) { throw 'Cannot enumerate native link inputs.' }
        $libraryDirs = @($root,(Join-Path $ToolkitRoot 'lib\x64'),(Join-Path $ToolkitRoot 'lib')) + @($env:LIB -split ';' | Where-Object { $_ })
        # MSVC emits these auto-link dependencies in COFF directives, so they
        # need not appear in Ninja's link command. Bind both release CRT modes
        # (portable /MT and clang/MSVC /MD) from the selected developer shell.
        $crt = @{}
        foreach ($name in @('libcmt.lib','libcpmt.lib','libvcruntime.lib','libucrt.lib','libconcrt.lib',
            'msvcrt.lib','msvcprt.lib','vcruntime.lib','ucrt.lib','concrt.lib','oldnames.lib',
            'legacy_stdio_definitions.lib','legacy_stdio_wide_specifiers.lib')) {
            foreach ($parent in $libraryDirs) {
                $path = Join-Path $parent $name
                if (Test-Path -LiteralPath $path -PathType Leaf) { $null = $paths.Add([IO.Path]::GetFullPath($path)); $crt[$name]=$true; break }
            }
        }
        if (-not $crt['oldnames.lib'] -or (-not $crt['libcmt.lib'] -and -not $crt['msvcrt.lib']) -or
            (-not $crt['libcpmt.lib'] -and -not $crt['msvcprt.lib'])) { throw 'Unresolved implicit Windows CRT libraries.' }
        # Device bitcode and compiler resource libraries are implicit inputs,
        # not Ninja depfile entries. Keep their exact installed bytes bound.
        $bitcodeRoots = if ($Backend -eq 'cuda') { @('nvvm\libdevice') } else { @('lib\llvm\amdgcn\bitcode','amdgcn\bitcode') }
        $bitcodeCount = 0
        foreach ($relative in $bitcodeRoots) {
            $path = Join-Path $ToolkitRoot $relative
            if (Test-Path -LiteralPath $path -PathType Container) {
                foreach ($file in Get-ChildItem -LiteralPath $path -Recurse -File -Filter '*.bc') { $null=$paths.Add($file.FullName); $bitcodeCount++ }
            }
        }
        if (-not $bitcodeCount) { throw 'Unresolved implicit GPU device bitcode.' }
        foreach ($relative in @('lib\llvm\lib\clang','lib\clang','nvvm\bin')) {
            $path = Join-Path $ToolkitRoot $relative
            if (Test-Path -LiteralPath $path -PathType Container) {
                foreach ($file in Get-ChildItem -LiteralPath $path -Recurse -File | Where-Object { $_.Extension -in @('.lib','.bc','.dll') }) { $null=$paths.Add($file.FullName) }
            }
        }
        $pendingCommands = New-Object 'System.Collections.Generic.Stack[string]'
        foreach ($line in $commands) { $pendingCommands.Push($line) }
        $responseFiles = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
        while ($pendingCommands.Count) {
            $line = $pendingCommands.Pop()
            if ($line -match '(?:^|\s)-l[^\s]') { throw 'Unresolved native library switch.' }
            foreach ($match in [regex]::Matches($line, '@(?:"([^"]+)"|([^\s"]+))')) {
                $name = if ($match.Groups[1].Success) { $match.Groups[1].Value } else { $match.Groups[2].Value }
                $path = if ([IO.Path]::IsPathRooted($name)) { $name } else { Join-Path $root $name }
                if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -gt 1048576) { throw 'Missing or oversized native response file.' }
                $path = [IO.Path]::GetFullPath($path); $null = $paths.Add($path)
                if ($responseFiles.Add($path)) { $pendingCommands.Push([IO.File]::ReadAllText($path)) }
            }
            foreach ($match in [regex]::Matches($line, '"([^"\r\n]+\.lib)"|(?<!\S)([^\s"]+\.lib)(?=\s|$)', 'IgnoreCase')) {
                $name = if ($match.Groups[1].Success) { $match.Groups[1].Value } else { $match.Groups[2].Value }
                $beforeLibrary = $line.Substring(0,$match.Index)
                # link/lib outputs are not input dependencies. Handle switches
                # outside quotes too: /implib:"an output.lib".
                if ($name -match '^(?:/|-)(?:out|implib):' -or
                    $beforeLibrary -match '(?:^|\s)(?:(?:/|-)(?:out|implib):|-o)\s*$') { continue }
                $name = $name -replace '^(?:/|-)(?:DEFAULTLIB|WHOLEARCHIVE):',''
                $resolved = $null
                foreach ($parent in $libraryDirs) {
                    $path = if ([IO.Path]::IsPathRooted($name)) { $name } else { Join-Path $parent $name }
                    if (Test-Path -LiteralPath $path -PathType Leaf) { $resolved = [IO.Path]::GetFullPath($path); break }
                }
                if (-not $resolved) { throw 'Unresolved native import/static library.' }
                $null = $paths.Add($resolved)
            }
        }
        $sorted = New-Object 'System.Collections.Generic.List[string]'
        foreach ($path in $paths) { $sorted.Add($path) }; $sorted.Sort([StringComparer]::Ordinal)
        $inputs = @($sorted | ForEach-Object { [ordered]@{path=$_;sha256=(Get-FileHash -LiteralPath $_ -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()} })
        $selectedTools = [ordered]@{version=[string]$Tools.Version;cmake=(Resolve-Path -LiteralPath $Tools.CMake).Path;ninja=(Resolve-Path -LiteralPath $Tools.Ninja).Path;developer_shell=(Resolve-Path -LiteralPath $Tools.DevCmd).Path}
        if ($CudaHost) { $selectedTools.cuda_host_toolset = $CudaHost.Version }
        return [ordered]@{schema=1;complete=$true;backend=$Backend;toolkit_root=[IO.Path]::GetFullPath($ToolkitRoot);architectures=$Architectures;flag_environment=(Get-TinyStrataNativeFlagFingerprint);tools=$selectedTools;inputs=$inputs}
    } catch {
        Write-Host 'Native dependency evidence is incomplete; this generation will rebuild on a future update.'
        return [ordered]@{schema=1;complete=$false;backend=$Backend;reason=$_.Exception.Message}
    }
}

function Write-TinyStrataNativeBuildStamp {
    param([string]$Directory, [string]$SourceRoot, [ValidateSet('cuda', 'hip')][string]$Backend, $BuildInputs)
    if (-not $BuildInputs) {
        try { $BuildInputs = (Get-Content -LiteralPath (Join-Path $Directory '.tinystrata-native-build.json') -Raw | ConvertFrom-Json).build_inputs } catch { $BuildInputs = $null }
    }
    $files = [ordered]@{}
    foreach ($file in @(Get-ChildItem -LiteralPath $Directory -File | Where-Object { $_.Extension -in @('.exe','.dll') })) {
        $files[$file.Name] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
    }
    $stamp = [ordered]@{ schema = 2; backend = $Backend; source_fingerprint = (Get-TinyStrataSourceFingerprint -Directory $SourceRoot -NativeOnly -Backend $Backend); files = $files; build_inputs=$BuildInputs }
    if ($files.Contains('tinystrata-qwen4.exe')) {
        $plan = Get-Content -LiteralPath (Join-Path $SourceRoot "cmake\windows-api-$Backend.json") -Raw | ConvertFrom-Json
        $stamp.qwen4_tools = [ordered]@{}
        foreach ($name in $plan.qwen4_tools) {
            $stamp.qwen4_tools[$name] = (Get-FileHash -LiteralPath (Join-Path $Directory "qwen4-tools\$name") -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        if ($stamp.qwen4_tools.'draft_vocab.bin' -ne $plan.qwen4_draft_vocab_sha256) {
            throw 'The Qwen4 draft vocabulary does not match the pinned source.'
        }
    }
    $path = Join-Path $Directory '.tinystrata-native-build.json'
    [IO.File]::WriteAllText($path, ($stamp | ConvertTo-Json -Depth 8), (New-Object Text.UTF8Encoding($false)))
}

function Test-TinyStrataNativeBuildStamp {
    param([string]$Directory, [string]$Fingerprint, [ValidateSet('cuda', 'hip')][string]$Backend, [string]$Architectures, [string]$ToolkitRoot, $Tools, $CudaHost, [switch]$RequireSelectedTools, [switch]$Qwen4)
    try {
        $stamp = Get-Content -LiteralPath (Join-Path $Directory '.tinystrata-native-build.json') -Raw -ErrorAction Stop | ConvertFrom-Json
        if ($stamp.schema -ne 2 -or $stamp.backend -ne $Backend -or $stamp.source_fingerprint -ne $Fingerprint) { return $false }
        $inputs = $stamp.build_inputs
        if ($inputs.schema -ne 1 -or $inputs.complete -isnot [bool] -or $inputs.complete -ne $true -or $inputs.backend -ne $Backend -or
            $inputs.flag_environment -ne (Get-TinyStrataNativeFlagFingerprint) -or -not $inputs.inputs -or -not @($inputs.inputs).Count -or
            ($Architectures -and $inputs.architectures -ne $Architectures) -or
            ($ToolkitRoot -and -not [string]::Equals([IO.Path]::GetFullPath($ToolkitRoot),$inputs.toolkit_root,[StringComparison]::OrdinalIgnoreCase))) { return $false }
        if ($RequireSelectedTools -and -not $Tools) { return $false }
        if ($Backend -eq 'cuda' -and [string]$inputs.tools.cuda_host_toolset -ne [string]$CudaHost.Version) { return $false }
        if ($Tools -and (-not $inputs.tools -or [string]$inputs.tools.version -ne [string]$Tools.Version -or
            -not [string]::Equals($inputs.tools.cmake,(Resolve-Path -LiteralPath $Tools.CMake).Path,[StringComparison]::OrdinalIgnoreCase) -or
            -not [string]::Equals($inputs.tools.ninja,(Resolve-Path -LiteralPath $Tools.Ninja).Path,[StringComparison]::OrdinalIgnoreCase) -or
            -not [string]::Equals($inputs.tools.developer_shell,(Resolve-Path -LiteralPath $Tools.DevCmd).Path,[StringComparison]::OrdinalIgnoreCase))) { return $false }
        foreach ($input in $inputs.inputs) {
            if (-not [IO.Path]::IsPathRooted($input.path) -or $input.sha256 -notmatch '^[a-f0-9]{64}$' -or
                (Get-FileHash -LiteralPath $input.path -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() -ne $input.sha256) { return $false }
        }
        foreach ($name in @('tinystrata.exe', 'tinystrata-lfm2.exe', 'tinystrata-gemma4.exe', 'tinystrata-inkling2.exe', 'tinystrata-vision.exe') + $(if ($Backend -eq 'cuda') { @('strata_kq.dll') } else { @() })) {
            if ($stamp.files.$name -ne (Get-FileHash -LiteralPath (Join-Path $Directory $name) -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()) { return $false }
        }
        if ($Qwen4 -or $stamp.files.'tinystrata-qwen4.exe') {
            if (-not $stamp.files.'tinystrata-qwen4.exe' -or -not $stamp.qwen4_tools.'prepare_qwen4.py' -or
                -not $stamp.qwen4_tools.'iq_pack.py' -or -not $stamp.qwen4_tools.'draft_vocab.bin') { return $false }
            foreach ($file in $stamp.qwen4_tools.PSObject.Properties) {
                if ($file.Name -notmatch '^(?:[a-z_0-9]+\.py|draft_vocab\.bin)$' -or $file.Value -notmatch '^[a-f0-9]{64}$' -or
                    (Get-FileHash -LiteralPath (Join-Path $Directory "qwen4-tools\$($file.Name)") -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant() -ne $file.Value) { return $false }
            }
        }
        $actualFiles = @(Get-ChildItem -LiteralPath $Directory -File | Where-Object { $_.Extension -in @('.exe','.dll') })
        if ($actualFiles.Count -ne @($stamp.files.PSObject.Properties).Count) { return $false }
        foreach ($file in $actualFiles) {
            if ($stamp.files.($file.Name) -ne (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()) { return $false }
        }
        return $true
    } catch { return $false }
}

function Get-TinyStrataMainRevision {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $commit = Invoke-RestMethod -Uri 'https://api.github.com/repos/kbc20f11/TinyStrata/commits/main' `
        -Headers @{ 'User-Agent' = 'TinyStrata-Installer'; Accept = 'application/vnd.github+json'; 'Cache-Control' = 'no-cache' } -TimeoutSec 30
    $revision = [string]$commit.sha
    if ($revision -notmatch '^[a-f0-9]{40}$') { throw 'GitHub returned an invalid TinyStrata revision.' }
    return $revision
}

function Initialize-TinyStrataSource {
    param([string]$SourceRoot, [string]$CacheRoot, [switch]$Refresh, [string]$Revision)
    $SourceRoot = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
    $existing = Test-TinyStrataSource -Directory $SourceRoot
    $backup = $null
    if ($existing -and -not $Refresh) { return }
    if ($existing) {
        $sourceItem = Get-Item -LiteralPath $SourceRoot -Force
        if (($sourceItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            (Test-Path -LiteralPath (Join-Path $SourceRoot '.git'))) {
            throw 'Update requires an archive installation, not a Git checkout or linked source directory.'
        }
    } else { Assert-TinyStrataSourceDestination -Directory $SourceRoot }
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    if (-not $Revision) { $Revision = Get-TinyStrataMainRevision }
    if ($revision -notmatch '^[a-f0-9]{40}$') { throw 'GitHub returned an invalid TinyStrata revision.' }
    if ($existing -and (Test-TinyStrataSourceRevision -Directory $SourceRoot -Revision $Revision)) {
        return [pscustomobject]@{ SourceRoot = $SourceRoot; Backup = $null; Changed = $false; Revision = $Revision }
    }
    $archive = Join-Path $CacheRoot ("TinyStrata-$revision.zip")
    Write-Host "Downloading TinyStrata sources ($($revision.Substring(0, 7)))..."
    Get-TinyStrataOfficialFile -Uri ("https://codeload.github.com/kbc20f11/TinyStrata/zip/$revision") -Destination $archive
    $sourceParent = Split-Path -Parent $SourceRoot
    New-Item -ItemType Directory -Path $sourceParent -Force | Out-Null
    $staging = Join-Path $sourceParent ('.TinyStrata-source-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $staging | Out-Null
    $unpacked = Join-Path $staging ("TinyStrata-$revision")
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName -match ':') { throw 'GitHub source archive contains an unexpected path.' }
            $target = [IO.Path]::GetFullPath((Join-Path $staging $entry.FullName.Replace('/', '\')))
            if (-not $entry.Name -and $target.TrimEnd('\') -eq $unpacked) { continue }
            if (-not $target.StartsWith($unpacked + '\', [StringComparison]::OrdinalIgnoreCase)) {
                throw 'GitHub source archive contains an unexpected path.'
            }
            if (-not $entry.Name) { continue }
            New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $false)
        }
    } finally { $zip.Dispose() }
    if (-not (Test-TinyStrataSource -Directory $unpacked)) { throw 'Downloaded TinyStrata sources are incomplete.' }
    $stamp = [ordered]@{ schema = 1; revision = $Revision; tree_fingerprint = (Get-TinyStrataSourceFingerprint -Directory $unpacked) }
    [IO.File]::WriteAllText((Join-Path $unpacked '.tinystrata-source.json'), ($stamp | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
    if ($existing) {
        # Replace archive sources reversibly; runtime settings and models stay
        # in the separate work directory. Never update a Git checkout in place.
        $sourceItem = Get-Item -LiteralPath $SourceRoot -Force
        if (($sourceItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
            (Test-Path -LiteralPath (Join-Path $SourceRoot '.git'))) {
            throw 'The source directory changed while downloading; it was left unchanged.'
        }
        # Directory.Move must stay on the source volume even with a custom WorkDir.
        $backupParent = [IO.Path]::GetFullPath((Join-Path $sourceParent '.TinyStrata-source-backups'))
        $backup = [IO.Path]::GetFullPath((Join-Path $backupParent ((Split-Path -Leaf $SourceRoot) + '-' + [Guid]::NewGuid().ToString('N'))))
        if (-not $backup.StartsWith($backupParent.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Invalid source backup destination.'
        }
        New-Item -ItemType Directory -Path $backupParent -Force | Out-Null
        [IO.Directory]::Move($SourceRoot, $backup)
        try { [IO.Directory]::Move($unpacked, $SourceRoot) }
        catch {
            if (-not (Test-Path -LiteralPath $SourceRoot)) { [IO.Directory]::Move($backup, $SourceRoot) }
            throw
        }
        Write-Host "Previous sources: $backup"
    } else {
        Assert-TinyStrataSourceDestination -Directory $SourceRoot
        if (Test-Path -LiteralPath $SourceRoot) { [IO.Directory]::Delete($SourceRoot, $false) }
        [IO.Directory]::Move($unpacked, $SourceRoot)
    }
    [IO.Directory]::Delete($staging, $false)
    Write-Host "Source: $SourceRoot"
    return [pscustomobject]@{ SourceRoot = $SourceRoot; Backup = $backup; Changed = $true; Revision = $Revision }
}

function Restore-TinyStrataSource {
    param($Change)
    if (-not $Change -or -not $Change.Backup) { return }
    if (-not (Test-Path -LiteralPath $Change.Backup -PathType Container)) { throw 'The previous source backup is missing.' }
    $failed = $Change.Backup + '.failed-update'
    if (Test-Path -LiteralPath $Change.SourceRoot) { [IO.Directory]::Move($Change.SourceRoot, $failed) }
    [IO.Directory]::Move($Change.Backup, $Change.SourceRoot)
    Write-Warning "Update preparation failed; previous sources restored. Unpublished sources: $failed"
}

function Ensure-TinyStrataBuildTools {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$CacheDirectory)
    try { return Find-TinyStrataBuildTools } catch { Write-Host 'Installing the Microsoft C++ Build Tools required for the first native build.' }
    $bootstrap = Join-Path $CacheDirectory 'vs_buildtools.exe'
    Get-TinyStrataOfficialFile -Uri 'https://aka.ms/vs/17/release/vs_BuildTools.exe' -Destination $bootstrap
    $signature = Get-AuthenticodeSignature -LiteralPath $bootstrap
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch '(?:^|,\s*)O=Microsoft Corporation(?:,|$)') {
        throw 'The downloaded Visual Studio installer does not have a valid Microsoft signature.'
    }
    Write-Host 'Windows may ask for administrator approval. Visual Studio Build Tools can take several minutes and several GB of disk space.'
    $parameters = @{
        FilePath = $bootstrap
        ArgumentList = '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --add Microsoft.VisualStudio.Component.VC.CMake.Project'
        PassThru = $true
        WindowStyle = 'Hidden'
    }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { $parameters.Verb = 'RunAs' }
    $process = Start-Process @parameters
    while (-not $process.WaitForExit(30000)) { Write-Host 'Microsoft C++ Build Tools installation is still running...' }
    if ($process.ExitCode -eq 3010) { throw 'Microsoft Build Tools installation needs a restart. Restart Windows and run the TinyStrata installer again.' }
    if ($process.ExitCode -ne 0) { throw "Microsoft Build Tools installer failed with exit code $($process.ExitCode)." }
    return Find-TinyStrataBuildTools
}

function Get-TinyStrataCudaCompilerVersion {
    param([string]$Text)
    if ($Text -match '\bV(\d+\.\d+\.\d+)\b') { return [version]$Matches[1] }
    return $null
}

function Test-TinyStrataCudaCompilerVersion {
    param([version]$Version)
    # CUDA 13.2.0/13.2.1 (nvcc .51/.78) miscompile IQ*_S byte extraction
    # on Blackwell. Check nvcc's patch version, not just "release 13.2".
    # https://github.com/ggml-org/llama.cpp/issues/28581
    return $null -ne $Version -and $Version -ge [version]'13.2.86'
}

function Get-TinyStrataCudaHostToolset {
    param($Tools, [version]$CompilerVersion)
    if (-not $Tools.VisualStudio -or -not $CompilerVersion -or $CompilerVersion.Major -ne 13 -or $CompilerVersion.Minor -ne 3) { return $null }

    # Match VsDevCmd's inherited version preferences before its installation
    # default. Maya #992 reproduces cudafe++ failing on 14.52.
    $default = $env:VCVARS_USER_VERSION
    if (-not $default) { $default = $env:VCToolsVersion }
    if (-not $default) {
        $defaultPath = Join-Path $Tools.VisualStudio 'VC\Auxiliary\Build\Microsoft.VCToolsVersion.default.txt'
        if (-not (Test-Path -LiteralPath $defaultPath -PathType Leaf)) { return $null }
        $default = [IO.File]::ReadAllText($defaultPath).Trim()
    }
    if ($default -notmatch '^14\.52(?:\.|$)') { return $null }

    $root = Join-Path $Tools.VisualStudio 'VC\Tools\MSVC'
    $candidate = Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^14\.(50|44)\.\d+$' -and
            (Test-Path -LiteralPath (Join-Path $_.FullName 'bin\Hostx64\x64\cl.exe') -PathType Leaf) } |
        Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
    if (-not $candidate) {
        throw 'CUDA 13.3 with MSVC 14.52 can fail in cudafe++ (0xC0000005). In Visual Studio Installer, add MSVC 14.50 or MSVC v143 (14.44) x64/x86 build tools to the selected installation, then run TinyStrata setup again.'
    }
    return [pscustomobject]@{ Version = $candidate.Name; Compiler = (Join-Path $candidate.FullName 'bin\Hostx64\x64\cl.exe') }
}

function Test-TinyStrataCudaToolkit {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$Directory)
    $compiler = Join-Path $Directory 'bin\nvcc.exe'
    if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) { return $false }
    $text = (& $compiler --version 2>$null) -join [Environment]::NewLine
    if ($LASTEXITCODE -ne 0) { return $false }
    $compilerVersion = Get-TinyStrataCudaCompilerVersion -Text $text
    if (-not (Test-TinyStrataCudaCompilerVersion -Version $compilerVersion)) { return $false }
    foreach ($relative in @('include\cuda.h', 'include\cublas_v2.h', 'lib\x64\cudart.lib', 'lib\x64\cublas.lib')) {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory $relative) -PathType Leaf)) { return $false }
    }
    return $true
}

function Ensure-TinyStrataCudaToolkit {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$DestinationDirectory,
        [Parameter(Mandatory = $true)][string]$CacheDirectory,
        [string[]]$SearchDirectories = @(),
        [switch]$ForDistribution
    )
    if (-not $ForDistribution) {
        $candidates = @($SearchDirectories) + @($DestinationDirectory)
        Get-ChildItem Env: | Where-Object { $_.Name -eq 'CUDA_PATH' -or $_.Name -like 'CUDA_PATH_V*' } | ForEach-Object { $candidates += $_.Value }
        $installedRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
        if (Test-Path -LiteralPath $installedRoot -PathType Container) {
            Get-ChildItem -LiteralPath $installedRoot -Directory | Sort-Object Name -Descending | ForEach-Object { $candidates += $_.FullName }
        }
        $command = Get-Command nvcc.exe -ErrorAction SilentlyContinue
        if ($command) { $candidates += Split-Path -Parent (Split-Path -Parent $command.Source) }
        foreach ($candidate in ($candidates | Where-Object { $_ } | Select-Object -Unique)) {
            if (Test-TinyStrataCudaToolkit -Directory $candidate) { return [IO.Path]::GetFullPath($candidate) }
        }
    }

    Write-Host 'Preparing CUDA 13.2.2 or newer from NVIDIA; earlier CUDA 13.2 compilers can corrupt IQ model output on Blackwell. No driver or system CUDA installation is changed.'
    $baseUri = 'https://developer.download.nvidia.com/compute/cuda/redist/'
    $manifestPath = Join-Path $CacheDirectory 'redistrib_13.2.2.json'
    Get-TinyStrataOfficialFile -Uri ($baseUri + 'redistrib_13.2.2.json') -Destination $manifestPath
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    if ($manifest.release_label -ne '13.2.2') { throw 'NVIDIA CUDA manifest has an unexpected release.' }
    $destinationRoot = [IO.Path]::GetFullPath($DestinationDirectory)
    New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $components = @('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'cuda_crt', 'libnvvm', 'libcublas')
    if ($ForDistribution) { $components += 'cuda_cuobjdump' }
    foreach ($name in $components) {
        $package = $manifest.$name.'windows-x86_64'
        if (-not $package -or $package.relative_path -notmatch '^[A-Za-z0-9_./-]+\.zip$' -or $package.relative_path -match '(?:^|/)\.\.(?:/|$)' -or $package.sha256 -notmatch '^[a-fA-F0-9]{64}$') { throw "NVIDIA CUDA manifest has an invalid package: $name" }
        $archive = Join-Path $CacheDirectory ($name + '-13.2.2.zip')
        $verified = (Test-Path -LiteralPath $archive -PathType Leaf) -and ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -eq $package.sha256)
        if (-not $verified) {
            $partial = $archive + '.part'
            Write-Host "Downloading NVIDIA $name..."
            Get-TinyStrataOfficialFile -Uri ($baseUri + $package.relative_path) -Destination $partial
            if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $package.sha256) { throw "NVIDIA CUDA checksum mismatch: $name" }
            Move-Item -LiteralPath $partial -Destination $archive -Force
        }
        Write-Host "Extracting verified NVIDIA $name..."
        $zip = [IO.Compression.ZipFile]::OpenRead($archive)
        try {
            foreach ($entry in $zip.Entries) {
                if (-not $entry.Name) { continue }
                $parts = $entry.FullName.Replace('\', '/').Split('/')
                if ($parts.Length -lt 2) { continue }
                $relative = ($parts[1..($parts.Length - 1)] -join [IO.Path]::DirectorySeparatorChar)
                if ($ForDistribution -and $relative -eq 'LICENSE') {
                    $relative = Join-Path "licenses\$name" 'LICENSE'
                }
                $target = [IO.Path]::GetFullPath((Join-Path $destinationRoot $relative))
                if (-not $target.StartsWith($destinationRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'NVIDIA archive contains an unsafe path.' }
                New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
            }
        }
        finally { $zip.Dispose() }
    }
    if (-not (Test-TinyStrataCudaToolkit -Directory $destinationRoot)) { throw 'The downloaded NVIDIA CUDA toolkit is incomplete.' }
    return $destinationRoot
}

# HIP toolchain/device discovery follows Strata's tools/hip/build_windows.bat
# (MIT), upstream cbfd5b926b794b356195d3cb600191b0c3567540. No driver or SDK
# is replaced by these helpers. A private pinned SDK can be prepared below.
function Get-TinyStrataBackend {
    param([ValidateSet('auto', 'cuda', 'hip', 'sycl')][string]$Requested = 'auto', $Configuration)
    if ($Requested -ne 'auto') { return $Requested }
    $controllers = $null
    if ($Configuration -and $Configuration.backend -in @('cuda', 'hip')) {
        $controllers = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
        $intelOnly = @($controllers | Where-Object {$_.PNPDeviceID -match '(?i)VEN_8086'}).Count -gt 0 -and
                     @($controllers | Where-Object {$_.PNPDeviceID -match '(?i)VEN_10DE|VEN_1002'}).Count -eq 0
        # Retain an existing CUDA/HIP choice, except when this machine reports
        # only Intel and that former hardware is absent. Its config stays intact.
        if (-not $intelOnly) { return [string]$Configuration.backend }
    }
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($smi) {
        $devices = @(& $smi.Source -L 2>$null)
        if ($LASTEXITCODE -eq 0 -and ($devices -join "`n") -match 'GPU \d+:') { return 'cuda' }
    }
    if ($null -eq $controllers) { $controllers = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue) }
    $amd = @($controllers | Where-Object { $_.PNPDeviceID -match '(?i)VEN_1002' })
    if ($amd.Count -gt 0) { return 'hip' }
    if (@($controllers | Where-Object {$_.PNPDeviceID -match '(?i)VEN_8086'}).Count -gt 0 -and
        @($controllers | Where-Object {$_.PNPDeviceID -match '(?i)VEN_10DE|VEN_1002'}).Count -eq 0) { return 'sycl' }
    throw 'No supported GPU candidate was detected. Install its graphics driver or explicitly select -Backend cuda/hip/sycl. Intel requires a compatible device.'
}

function Test-TinyStrataInteractiveConsole {
    return ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected -and
        [Environment]::GetCommandLineArgs() -notcontains '-NonInteractive' -and $Host.Name -eq 'ConsoleHost')
}

function Get-TinyStrataIntelRuntimeSelection {
    param([string]$Model, [string]$RequestedProfile, [object[]]$Controllers)
    if ($Model -notin @('qwen3.6-35b-a3b','tiel-coder-35b-a3b','gemma-4-26b-a4b-it','lfm2.5-24b-a2b','clover-35b-a3b-preview','qwen4-35b-a3b')) { throw 'Unsupported Intel model identity.' }
    if ($null -eq $Controllers) { $Controllers = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue) }
    $intel = @($Controllers | Where-Object { $_.PNPDeviceID -match '(?i)VEN_8086' })
    # WMI chooses a candidate package only. The installed binary must later
    # certify the actual selected SYCL device and its baseline capabilities.
    $knownB390 = $intel.Count -eq 1 -and $intel[0].PNPDeviceID -match '(?i)VEN_8086&DEV_B082(?:&|$)'
    $fast = switch ($Model) { 'tiel-coder-35b-a3b' {'b390-tiel-coder'} 'gemma-4-26b-a4b-it' {'b390-gemma4'} 'lfm2.5-24b-a2b' {'b390-lfm25'} 'clover-35b-a3b-preview' {'b390-clover'} 'qwen4-35b-a3b' {'b390-qwen4'} default {'b390-qwen36'} }
    if ($fast -eq 'b390-qwen4' -and (-not $knownB390 -or $RequestedProfile -eq 'generic')) { throw 'Intel Qwen4 requires the B390 AOT device and profile.' }
    if ($RequestedProfile -and $RequestedProfile -notin @('generic',$fast)) { throw 'Intel profile does not match the selected model.' }
    if ($RequestedProfile -and $RequestedProfile -ne 'generic' -and -not $knownB390) { throw 'B390 AOT tuning requires the known B390 device; select generic for another Intel GPU.' }
    if ($knownB390 -and $RequestedProfile -ne 'generic') { return [pscustomobject]@{Profile=$fast;AotTarget='intel_gpu_ptl_h'} }
    return [pscustomobject]@{Profile='generic';AotTarget=''}
}

function Select-TinyStrataBackend {
    param([string]$Requested = 'auto', [bool]$Interactive = $false)
    if (-not $Interactive) { return $Requested }
    if ($Requested -ne 'auto') { throw 'Use either -SelectBackend or an explicit -Backend; the explicit selection needs no prompt.' }
    if (-not (Test-TinyStrataInteractiveConsole)) {
        throw '-SelectBackend requires an interactive console. Use -Backend sycl (Intel), cuda, hip or auto in unattended installs.'
    }
    Write-Host 'Backend: [Enter/0] automatic (NVIDIA/AMD priority; Intel-only candidate), [1] CUDA, [2] HIP, [3] Intel SYCL (supported B390 or generic preview).'
    $choice = Read-Host 'Backend'
    switch ($choice.Trim()) { '' { return 'auto' } '0' { return 'auto' } '1' { return 'cuda' } '2' { return 'hip' } '3' { return 'sycl' } default { throw 'Unknown backend selection; no installation was prepared.' } }
}

function Get-TinyStrataHipCompiler {
    param([string]$Directory)
    foreach ($relative in @('lib\llvm\bin\clang++.exe', 'bin\clang++.exe')) {
        $candidate = Join-Path $Directory $relative
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    return $null
}

function Find-TinyStrataHipToolkit {
    param([string]$Directory)
    if ($Directory) {
        if ((Test-Path -LiteralPath $Directory -PathType Container) -and
            (Get-TinyStrataHipCompiler -Directory $Directory) -and
            (Test-Path -LiteralPath (Join-Path $Directory 'include\hip\hip_runtime.h') -PathType Leaf)) {
            return (Resolve-Path -LiteralPath $Directory).Path
        }
        throw "The selected AMD SDK is incomplete or does not exist: $Directory"
    }
    $roots = @()
    foreach ($name in @('HIP_PATH', 'ROCM_PATH')) { if ([Environment]::GetEnvironmentVariable($name)) { $roots += [Environment]::GetEnvironmentVariable($name) } }
    $sdk = Get-Command rocm-sdk.exe -ErrorAction SilentlyContinue
    if ($sdk) {
        $reported = @(& $sdk.Source path --root 2>$null)
        if ($LASTEXITCODE -eq 0) { $roots += @($reported | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) }) }
    }
    $installed = Join-Path $env:ProgramFiles 'AMD\ROCm'
    if (Test-Path -LiteralPath $installed -PathType Container) {
        $roots += $installed
        $roots += @(Get-ChildItem -LiteralPath $installed -Directory | Sort-Object Name -Descending | ForEach-Object FullName)
    }
    foreach ($root in @($roots | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
        if ((Get-TinyStrataHipCompiler -Directory $root) -and (Test-Path -LiteralPath (Join-Path $root 'include\hip\hip_runtime.h') -PathType Leaf)) {
            return (Resolve-Path -LiteralPath $root).Path
        }
    }
    throw 'AMD builds require an existing ROCm/HIP SDK with Clang, HIP headers and hipBLAS. Install the AMD SDK, then rerun with -Backend hip -HipDirectory <SDK root>. This installer does not replace GPU drivers.'
}

function Get-TinyStrataHipArchitectures {
    param([string]$Directory, [string]$Requested)
    if ($Requested) { return $Requested }
    if ($env:STRATA_HIP_ARCHS -match '^gfx[0-9a-f]+(;gfx[0-9a-f]+)*$') { return $env:STRATA_HIP_ARCHS }
    foreach ($relative in @('lib\llvm\bin\amdgpu-arch.exe', 'bin\amdgpu-arch.exe')) {
        $query = Join-Path $Directory $relative
        if (-not (Test-Path -LiteralPath $query -PathType Leaf)) { continue }
        # Ignore an unsupported integrated Radeon when a supported discrete
        # card is also present. Keep this list aligned with hip_backend.cmake.
        $supported = @('gfx1010', 'gfx1011', 'gfx1012', 'gfx1030', 'gfx1031', 'gfx1034', 'gfx1100', 'gfx1101', 'gfx1102', 'gfx1103', 'gfx1150', 'gfx1151', 'gfx1152', 'gfx1200', 'gfx1201')
        $archs = @(& $query 2>$null | ForEach-Object { $_.Trim() } | Where-Object { $_ -in $supported } | Select-Object -Unique)
        if ($LASTEXITCODE -eq 0 -and $archs.Count -gt 0) { return $archs -join ';' }
    }
    throw 'Could not determine the AMD GPU architecture. Pass -HipArchitectures gfx1201 (or the gfx target reported by your AMD SDK).'
}

function Test-TinyStrataRocmPackages {
    param([string]$Python, [string[]]$Names)
    # Missing device wheels are normal on the first SDK pass. Printing False
    # also avoids a Python traceback becoming a terminating error in WinPS 5.1.
    $probe = @'
from importlib.metadata import PackageNotFoundError, version
from sys import argv

try:
    print(all(version(name) == '10.2.0a20260930' for name in argv[1:]))
except PackageNotFoundError:
    print(False)
'@
    $report = @(& $Python -I -c $probe @Names 2>$null)
    return $LASTEXITCODE -eq 0 -and ($report -join '').Trim() -eq 'True'
}

function Get-TinyStrataPrivateHipRoot {
    param([string]$SdkExecutable)
    $reported = @(& $SdkExecutable path --root 2>$null)
    if ($LASTEXITCODE -ne 0 -or $reported.Count -ne 1) { throw 'The private AMD SDK could not report its root directory.' }
    return Find-TinyStrataHipToolkit -Directory ([string]$reported[0])
}

function Get-TinyStrataPrivateHipDirectory {
    param([string]$DestinationDirectory)
    $sdk = Join-Path $DestinationDirectory 'Scripts\rocm-sdk.exe'
    $python = Join-Path $DestinationDirectory 'Scripts\python.exe'
    if ((Test-Path -LiteralPath $sdk -PathType Leaf) -and
        -not (Test-TinyStrataRocmPackages -Python $python -Names @('rocm', 'rocm-sdk-core', 'rocm-sdk-devel', 'rocm-sdk-libraries'))) {
        return $DestinationDirectory + '-10.2.0a20260930'
    }
    return $DestinationDirectory
}

function Ensure-TinyStrataHipToolkit {
    param([string]$DestinationDirectory, [string]$Python, [string]$Directory, [string]$Architectures)
    # An explicitly supplied path is a deliberate selection; never replace it
    # with a downloaded SDK when it is misspelled or incomplete.
    if ($Directory) { return Find-TinyStrataHipToolkit -Directory $Directory }
    $basePackages = @('rocm', 'rocm-sdk-core', 'rocm-sdk-devel', 'rocm-sdk-libraries')
    # An old runtime may still be referenced by another saved model profile.
    # Keep it immutable and prepare a new pin in a different environment.
    $DestinationDirectory = Get-TinyStrataPrivateHipDirectory -DestinationDirectory $DestinationDirectory
    $venvPython = Join-Path $DestinationDirectory 'Scripts\python.exe'
    $sdk = Join-Path $DestinationDirectory 'Scripts\rocm-sdk.exe'
    # Automatic installs always use the tested private pin. A global HIP_PATH
    # or system SDK can be older and must not silently replace this choice.
    # Explicit -HipDirectory above remains a deliberate custom SDK selection.
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        & $Python -I -m venv $DestinationDirectory | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the private AMD SDK environment.' }
    }
    $baseReady = (Test-Path -LiteralPath $sdk -PathType Leaf) -and (Test-TinyStrataRocmPackages -Python $venvPython -Names $basePackages)
    # AMD ships the small "rocm" metapackage as an sdist at this pin; the
    # compiler/runtime/device payloads must still be prebuilt wheels.
    $pipOptions = @('-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-input', 'install', '--only-binary=:all:', '--no-binary=rocm', '--index-url', 'https://nightly.repo.amd.com/rocm/whl-next/')
    if (-not $baseReady) {
        Write-Host 'Preparing the private AMD ROCm compiler and libraries (several GB; no driver or system PATH changes)...'
        & $venvPython @pipOptions 'rocm[libraries,devel]==10.2.0a20260930' | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'The AMD ROCm SDK download/install failed. Rerun to reuse completed downloads.' }
        & $sdk init | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'The AMD ROCm SDK initialization failed.' }
    }
    $root = Get-TinyStrataPrivateHipRoot -SdkExecutable $sdk
    $targets = Get-TinyStrataHipArchitectures -Directory $root -Requested $Architectures
    $devicePackages = @($targets -split ';' | ForEach-Object { 'rocm-sdk-device-' + $_ })
    if (-not (Test-TinyStrataRocmPackages -Python $venvPython -Names $devicePackages)) {
        $extras = 'libraries,devel,' + (($targets -split ';' | ForEach-Object { 'device-' + $_ }) -join ',')
        Write-Host "Preparing AMD device libraries for $targets..."
        & $venvPython @pipOptions "rocm[$extras]==10.2.0a20260930" | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'The AMD GPU device-library download/install failed.' }
        & $sdk init | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'The AMD ROCm device-library initialization failed.' }
        $root = Get-TinyStrataPrivateHipRoot -SdkExecutable $sdk
    }
    return $root
}

function Get-TinyStrataHipRuntimeDirectories {
    param([string]$Directory)
    return @(@('bin', 'lib', 'lib\llvm\bin') | ForEach-Object { Join-Path $Directory $_ } | Where-Object { Test-Path -LiteralPath $_ -PathType Container })
}

function Test-TinyStrataCudaBuildArchitectures {
    param([string]$Architectures)
    $supported = @('75', '86', '89', '120')
    foreach ($architecture in ($Architectures -split ';')) {
        if ($architecture -notin $supported) { return $false }
    }
    return $true
}

function Get-TinyStrataBuildArchitectures {
    [CmdletBinding()]
    param()
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($smi) {
        $capabilities = @(& $smi.Source --query-gpu=compute_cap --format=csv,noheader 2>$null)
        if ($LASTEXITCODE -eq 0) {
            $architectures = @($capabilities | ForEach-Object {
                $architecture = $_.Trim().Replace('.', '')
                if (Test-TinyStrataCudaBuildArchitectures -Architectures $architecture) { $architecture }
            } | Select-Object -Unique)
            if ($architectures.Count -gt 0) { return $architectures -join ';' }
        }
    }
    return '86;89;120'
}

function Test-TinyStrataQwen4Architectures {
    param([string]$Architectures, [ValidateSet('cuda', 'hip')][string]$Backend = 'cuda')
    $supported = if ($Backend -eq 'hip') { @('gfx1200', 'gfx1201') } else { @('86', '89', '120') }
    return @($Architectures -split ';' | Where-Object { $_ -in $supported }).Count -gt 0
}

function Find-TinyStrataBuildTools {
    [CmdletBinding()]
    param()
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        throw 'Source builds require Visual Studio 2022 or 2026 C++ Build Tools. The portable TinyStrata package does not need them.'
    }
    # Read UTF-8 directly: the PowerShell console code page can corrupt the
    # localized descriptions in vswhere's JSON before ConvertFrom-Json sees it.
    $queryInfo = New-Object Diagnostics.ProcessStartInfo
    $queryInfo.FileName = $vswhere
    $queryInfo.Arguments = '-products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json -utf8'
    $queryInfo.UseShellExecute = $false
    $queryInfo.CreateNoWindow = $true
    $queryInfo.RedirectStandardOutput = $true
    $queryInfo.RedirectStandardError = $true
    $queryInfo.StandardOutputEncoding = New-Object Text.UTF8Encoding($false)
    $queryInfo.StandardErrorEncoding = New-Object Text.UTF8Encoding($false)
    $query = New-Object Diagnostics.Process
    $query.StartInfo = $queryInfo
    try {
        if (-not $query.Start()) { throw 'Could not start the Visual Studio installation query.' }
        $stdout = $query.StandardOutput.ReadToEndAsync()
        $stderr = $query.StandardError.ReadToEndAsync()
        $query.WaitForExit()
        $instances = $stdout.GetAwaiter().GetResult()
        $queryError = $stderr.GetAwaiter().GetResult()
        if ($query.ExitCode -ne 0) { throw "Could not query Visual Studio installations: $queryError" }
    } finally { $query.Dispose() }
    $parsedInstances = ConvertFrom-Json -InputObject $instances
    foreach ($instance in @($parsedInstances | Sort-Object { [version]$_.installationVersion } -Descending)) {
        if ([version]$instance.installationVersion -lt [version]'17.0' -or [version]$instance.installationVersion -ge [version]'19.0') { continue }
        $vsRoot = $instance.installationPath
        $devCmd = Join-Path $vsRoot 'Common7\Tools\VsDevCmd.bat'
        $cmake = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
        $ninja = Join-Path $vsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
        if (-not (Test-Path -LiteralPath $cmake)) {
            $command = Get-Command cmake.exe -ErrorAction SilentlyContinue
            if ($command) { $cmake = $command.Source }
        }
        if (-not (Test-Path -LiteralPath $ninja)) {
            $command = Get-Command ninja.exe -ErrorAction SilentlyContinue
            if ($command) { $ninja = $command.Source }
        }
        if ((Test-Path -LiteralPath $devCmd -PathType Leaf) -and (Test-Path -LiteralPath $cmake -PathType Leaf) -and (Test-Path -LiteralPath $ninja -PathType Leaf)) {
            return [pscustomobject]@{ VisualStudio = $vsRoot; Version = $instance.installationVersion; DevCmd = $devCmd; CMake = $cmake; Ninja = $ninja }
        }
    }
    throw 'Source builds need Visual Studio 2022/2026 C++ tools, a Windows SDK, CMake and Ninja. Install the portable TinyStrata release to avoid development tools.'
}

function Test-TinyStrataVisionBackend {
    param([string]$ExecutablePath, [string[]]$SearchDirectories = @(), [string]$Backend = 'cuda')
    if (-not (Test-Path -LiteralPath $ExecutablePath -PathType Leaf)) { return $false }
    if ($Backend -eq 'hip') { return @(Get-TinyStrataHipImports -ExecutablePath $ExecutablePath).Count -gt 0 }
    $previousPath = $env:PATH
    try {
        $env:PATH = (@($SearchDirectories) + @((Split-Path -Parent $ExecutablePath), $previousPath)) -join ';'
        $report = & $ExecutablePath --capabilities 2>$null
        if ($LASTEXITCODE -ne 0) { return $false }
        $capabilities = ($report -join [Environment]::NewLine) | ConvertFrom-Json
        return $capabilities.backend -eq $Backend -or ($Backend -eq 'cuda' -and $capabilities.cuda -eq $true) -or ($Backend -eq 'hip' -and $capabilities.hip -eq $true)
    } catch {
        return $false
    } finally {
        $env:PATH = $previousPath
    }
}

function Test-TinyStrataEngineBackend {
    param([string]$ExecutablePath, [string[]]$SearchDirectories = @(), [string]$Backend = 'cuda')
    if (Test-TinyStrataVisionBackend -ExecutablePath $ExecutablePath -SearchDirectories $SearchDirectories -Backend $Backend) { return $true }
    # Keep older CUDA builds reusable even though they predate --capabilities.
    if (-not (Test-Path -LiteralPath $ExecutablePath -PathType Leaf)) { return $false }
    $imports = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($ExecutablePath))
    return ($Backend -eq 'hip' -and $imports.Contains('amdhip64')) -or ($Backend -eq 'cuda' -and $imports.Contains('cudart64_'))
}

function Invoke-TinyStrataPortableBuild {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$SourceDirectory,
        [Parameter(Mandatory = $true)][string]$BuildDirectory,
        [string]$CudaDirectory,
        [ValidateSet('cuda', 'hip')][string]$Backend = 'cuda',
        [string]$HipDirectory,
        [ValidatePattern('^gfx[0-9a-f]+(;gfx[0-9a-f]+)*$')][string]$HipArchitectures,
        [ValidateScript({ Test-TinyStrataCudaBuildArchitectures -Architectures $_ })][string]$Architectures,
        [string]$Python,
        [ValidateRange(1, 32)][int]$Parallel = 4,
        [switch]$Clean
    )
    $tools = Find-TinyStrataBuildTools
    $cudaHost = $null
    $sourceRoot = (Resolve-Path -LiteralPath $SourceDirectory).Path
    $buildRoot = [System.IO.Path]::GetFullPath($BuildDirectory)
    if ($Backend -eq 'hip') {
        $hipRoot = Find-TinyStrataHipToolkit -Directory $HipDirectory
        $hipArchs = Get-TinyStrataHipArchitectures -Directory $hipRoot -Requested $HipArchitectures
        $hipCompiler = Get-TinyStrataHipCompiler -Directory $hipRoot
    } else {
        if (-not $Architectures) { $Architectures = Get-TinyStrataBuildArchitectures }
        $cudaRoot = (Resolve-Path -LiteralPath $CudaDirectory).Path
        $nvcc = Join-Path $cudaRoot 'bin\nvcc.exe'
        if (-not (Test-Path -LiteralPath $nvcc -PathType Leaf)) { throw "CUDA compiler not found: $nvcc" }
        $versionText = (& $nvcc --version) -join [Environment]::NewLine
        if ($LASTEXITCODE -ne 0) { throw 'Cannot determine the CUDA toolkit version.' }
        $compilerVersion = Get-TinyStrataCudaCompilerVersion -Text $versionText
        if (-not $compilerVersion) { throw 'Cannot determine the CUDA compiler patch version from nvcc --version.' }
        if (-not (Test-TinyStrataCudaCompilerVersion -Version $compilerVersion)) {
            throw 'This portable build helper requires CUDA 13.2.2 (nvcc 13.2.86) or newer. CUDA 13.2.0/13.2.1 miscompile IQ model kernels on Blackwell.'
        }
        $cudaHost = Get-TinyStrataCudaHostToolset -Tools $tools -CompilerVersion $compilerVersion
    }
    if (-not (Test-Path -LiteralPath (Join-Path $sourceRoot 'CMakeLists.txt') -PathType Leaf)) { throw 'Source directory is not a TinyStrata checkout.' }

    # Read Microsoft's developer-shell environment; do not mutate the user's
    # persistent PATH, install tools, alter existing build caches, or elevate.
    $before = @{}
    Get-ChildItem Env: | ForEach-Object { $before[$_.Name] = $_.Value }
    try {
        # ProcessStartInfo avoids Windows PowerShell 5.1 re-escaping CMD's
        # nested quotes around a Visual Studio path containing spaces.
        $setupInfo = New-Object Diagnostics.ProcessStartInfo
        $setupInfo.FileName = $env:ComSpec
        $vcvars = if ($cudaHost) { " -vcvars_ver=$($cudaHost.Version)" } else { '' }
        $setupInfo.Arguments = '/d /s /c ""{0}" -no_logo -arch=amd64 -host_arch=amd64{1} && set"' -f $tools.DevCmd,$vcvars
        $setupInfo.UseShellExecute = $false
        $setupInfo.CreateNoWindow = $true
        $setupInfo.RedirectStandardOutput = $true
        $setupInfo.RedirectStandardError = $true
        $setupProcess = [Diagnostics.Process]::Start($setupInfo)
        $setupOutput = $setupProcess.StandardOutput.ReadToEndAsync()
        $setupError = $setupProcess.StandardError.ReadToEndAsync()
        $setupProcess.WaitForExit()
        if ($setupProcess.ExitCode -ne 0) { throw "Visual Studio C++ environment setup failed: $($setupError.Result)" }
        $developerEnvironment = $setupOutput.Result -split '\r?\n'
        foreach ($line in $developerEnvironment) {
            if ($line -match '^([^=]+)=(.*)$') {
                [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
            }
        }
        if ($cudaHost -and $env:VCToolsVersion -ne $cudaHost.Version) {
            throw "Visual Studio did not initialize the selected MSVC $($cudaHost.Version) toolset."
        }
        $env:VSLANG = '1033'
        $configure = @('-S', $sourceRoot, '-B', $buildRoot, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', "-DTINYSTRATA_BACKEND=$($Backend.ToUpperInvariant())", '-DTINYSTRATA_LFM2=ON', '-DTINYSTRATA_GEMMA4=ON', '-DTINYSTRATA_INKLING2=ON', '-DSTRATA_PORTABLE=ON', "-DCMAKE_MAKE_PROGRAM=$($tools.Ninja)")
        $selectedArchs = if ($Backend -eq 'hip') { $hipArchs } else { $Architectures }
        $qwen4 = Test-TinyStrataQwen4Architectures -Backend $Backend -Architectures $selectedArchs
        $configure += $(if ($qwen4) { '-DTINYSTRATA_QWEN4=ON' } else { '-DTINYSTRATA_QWEN4=OFF' })
        if ($qwen4 -and $Python) { $configure += "-DPython3_EXECUTABLE=$Python" }
        if ($Backend -eq 'hip') {
            $env:HIP_PLATFORM = 'amd'
            $env:HIP_PATH = $hipRoot
            $env:ROCM_PATH = $hipRoot
            $env:PATH = ((Get-TinyStrataHipRuntimeDirectories -Directory $hipRoot) + @($env:PATH)) -join ';'
            $clangC = Join-Path (Split-Path -Parent $hipCompiler) 'clang.exe'
            $bitcode = Join-Path $hipRoot 'lib\llvm\amdgcn\bitcode'
            if (-not (Test-Path -LiteralPath $bitcode -PathType Container)) { $bitcode = Join-Path $hipRoot 'amdgcn\bitcode' }
            # An SDK under "C:\Program Files" has a space and backslashes. PowerShell 5.1 strips the quotes from a native
            # argument, which split -DCMAKE_HIP_FLAGS in two, and a backslash path written into CMakeHIPCompiler.cmake is an
            # invalid escape. Pass the flags through an initial-cache file and give CMake forward-slash paths.
            $hipRootCMake = $hipRoot.Replace('\','/')
            $hipFlags = '--rocm-path=\"{0}\" --rocm-device-lib-path=\"{1}\"' -f $hipRootCMake, $bitcode.Replace('\','/')
            $hipCache = Join-Path $buildRoot 'tinystrata-hip-flags.cmake'
            New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null
            [IO.File]::WriteAllText($hipCache, ('set(CMAKE_HIP_FLAGS "{0}" CACHE STRING "" FORCE)' -f $hipFlags), (New-Object Text.UTF8Encoding($false)))
            $configure += @('-C', $hipCache, "-DCMAKE_HIP_ARCHITECTURES=$hipArchs", "-DCMAKE_C_COMPILER=$clangC", "-DCMAKE_CXX_COMPILER=$hipCompiler", "-DCMAKE_HIP_COMPILER=$hipCompiler", "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$hipRootCMake", "-DCMAKE_PREFIX_PATH=$hipRootCMake")
            Write-Host "Building TinyStrata for AMD HIP architecture(s) $hipArchs. This can take several minutes."
        } else {
            $env:CUDA_PATH = $cudaRoot
            $env:PATH = (Join-Path $cudaRoot 'bin') + ';' + (Join-Path $cudaRoot 'bin\x64') + ';' + $env:PATH
            $configure += @("-DCMAKE_CUDA_ARCHITECTURES=$Architectures", "-DCMAKE_CUDA_COMPILER=$nvcc", "-DCUDAToolkit_ROOT=$cudaRoot")
            if ($cudaHost) {
                $configure += @("-DCMAKE_CUDA_HOST_COMPILER=$($cudaHost.Compiler)", "-DCMAKE_C_COMPILER=$($cudaHost.Compiler)", "-DCMAKE_CXX_COMPILER=$($cudaHost.Compiler)")
                Write-Host "Using MSVC $($cudaHost.Version) for CUDA 13.3 to avoid the MSVC 14.52 compiler failure."
            }
            Write-Host "Building TinyStrata for CUDA architecture(s) $Architectures. This can take several minutes."
        }
        & $tools.CMake @configure | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'TinyStrata CMake configuration failed.' }
        $buildArguments = @('--build', $buildRoot, '--config', 'Release', '--parallel', [string]$Parallel)
        if ($Clean) { $buildArguments += '--clean-first' }
        # Preserve Ninja's response files for the exact dependency/flag receipt.
        $buildArguments += @('--','-d','keeprsp')
        & $tools.CMake @buildArguments | Out-Host
        if ($LASTEXITCODE -ne 0) { throw 'TinyStrata native compilation failed.' }
        $exe = Join-Path $buildRoot 'tinystrata.exe'
        $kq = Join-Path $buildRoot 'strata_kq.dll'
        $visionExe = Join-Path $buildRoot 'tinystrata-vision.exe'
        $lfmExe = Join-Path $buildRoot 'tinystrata-lfm2.exe'
        $gemmaExe = Join-Path $buildRoot 'tinystrata-gemma4.exe'
        $inklingExe = Join-Path $buildRoot 'tinystrata-inkling2.exe'
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf) -or ($Backend -eq 'cuda' -and -not (Test-Path -LiteralPath $kq -PathType Leaf)) -or
            -not (Test-Path -LiteralPath $visionExe -PathType Leaf) -or -not (Test-Path -LiteralPath $lfmExe -PathType Leaf) -or
            -not (Test-Path -LiteralPath $gemmaExe -PathType Leaf) -or -not (Test-Path -LiteralPath $inklingExe -PathType Leaf)) {
            throw 'Expected TinyStrata language or vision build outputs are missing.'
        }
        if ($Backend -eq 'hip') { Install-TinyStrataHipRuntime -SearchDirectories @(Get-TinyStrataHipRuntimeDirectories -Directory $hipRoot) -EngineDirectory $buildRoot -SdkRoot $hipRoot }
        if (-not (Test-TinyStrataVisionBackend -ExecutablePath $visionExe -Backend $Backend)) { throw "The image encoder was not built with $Backend support." }
        foreach ($engine in @($exe, $lfmExe, $gemmaExe, $inklingExe)) {
            if (-not (Test-TinyStrataEngineBackend -ExecutablePath $engine -Backend $Backend)) { throw "The engine was not built with $Backend support: $engine" }
        }
        if ($qwen4 -and (-not (Test-Path -LiteralPath (Join-Path $buildRoot 'qwen4-tools\prepare_qwen4.py') -PathType Leaf) -or
                -not (Test-Path -LiteralPath (Join-Path $buildRoot 'qwen4-tools\draft_vocab.bin') -PathType Leaf) -or
                -not (Test-Path -LiteralPath (Join-Path $buildRoot 'tinystrata-qwen4.exe') -PathType Leaf))) {
            throw 'The selected GPU build did not produce the Qwen4 engine and packer.'
        }
        if ($Backend -eq 'hip') { $kq = $null } # HIP MMQ is linked statically, not strata_kq.dll.
        $inputProof = Get-TinyStrataNativeBuildInputs -Directory $buildRoot -SourceRoot $sourceRoot -Tools $tools -Backend $Backend `
            -ToolkitRoot $(if ($Backend -eq 'hip') { $hipRoot } else { $cudaRoot }) -Architectures $(if ($Backend -eq 'hip') { $hipArchs } else { $Architectures }) -CudaHost $cudaHost
        return [pscustomobject]@{ Exe = $exe; LfmExe = $lfmExe; GemmaExe = $gemmaExe; VisionExe = $visionExe; QuantizedKernels = $kq; CudaDirectory = $cudaRoot; HipDirectory = $hipRoot; Backend = $Backend; Architectures = $(if ($Backend -eq 'hip') { $hipArchs } else { $Architectures }); BuildInputs=$inputProof; VcRedistDirectory=$env:VCToolsRedistDir; VcToolsVersion=$env:VCToolsVersion }
    }
    finally {
        foreach ($entry in @(Get-ChildItem Env:)) {
            if (-not $before.ContainsKey($entry.Name)) { [Environment]::SetEnvironmentVariable($entry.Name, $null, 'Process') }
        }
        foreach ($key in $before.Keys) { [Environment]::SetEnvironmentVariable($key, $before[$key], 'Process') }
    }
}

# Functions merged into install.ps1. Shared helper contract:
# Get-VerifiedDownload -Uri <https URL> -Destination <file> -Sha256 <hex>
# returns the verified local file path and writes progress to the host only.

function Expand-TinyStrataRuntimeArchive {
    param(
        [Parameter(Mandatory=$true)][string]$Archive,
        [Parameter(Mandatory=$true)][string]$Destination,
        [string]$IncludePattern = '.*',
        [switch]$Flatten
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Directory]::CreateDirectory($Destination) | Out-Null
    $root = [IO.Path]::GetFullPath($Destination).TrimEnd('\') + '\'
    $zip = [IO.Compression.ZipFile]::OpenRead($Archive)
    try {
        foreach ($entry in $zip.Entries) {
            if (-not $entry.Name -or $entry.FullName -notmatch $IncludePattern) { continue }
            $relative = $entry.FullName.Replace('/', '\')
            if ($Flatten) { $relative = $entry.Name }
            $target = [IO.Path]::GetFullPath((Join-Path $Destination $relative))
            if (-not $target.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Unsafe path in archive: $($entry.FullName)"
            }
            [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
            $inputStream = $entry.Open()
            try {
                $outputStream = [IO.File]::Create($target)
                try { $inputStream.CopyTo($outputStream) } finally { $outputStream.Dispose() }
            } finally { $inputStream.Dispose() }
        }
    } finally { $zip.Dispose() }
}

function Test-TinyStrataPython {
    param([string]$Executable, [switch]$RequirePip)
    if (-not $Executable -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return $false }
    $check = "import struct,sys,venv,ensurepip;assert sys.version_info >= (3,10) and struct.calcsize('P')==8"
    if ($RequirePip) { $check = "import struct,sys,pip;assert sys.version_info >= (3,10) and struct.calcsize('P')==8" }
    try {
        & $Executable -I -B -c $check 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Find-TinyStrataPython {
    param([string]$RuntimeRoot)
    $candidates = New-Object System.Collections.Generic.List[string]
    $privatePython = Join-Path $RuntimeRoot 'python-3.13.16\python.exe'
    $candidates.Add($privatePython)
    foreach ($name in @('python.exe', 'python3.exe')) {
        $command = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command -and $command.Source -notmatch '\\WindowsApps\\') { $candidates.Add($command.Source) }
    }
    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) {
        try {
            $launchedPython = & $launcher.Source -3 -I -B -c 'import sys;print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0 -and $launchedPython) { $candidates.Add(($launchedPython | Select-Object -Last 1)) }
        } catch { }
    }
    foreach ($registryRoot in @('HKCU:\Software\Python\PythonCore', 'HKLM:\Software\Python\PythonCore')) {
        foreach ($key in @(Get-ChildItem -LiteralPath $registryRoot -ErrorAction SilentlyContinue)) {
            $installKey = Get-Item -LiteralPath ($key.PSPath + '\InstallPath') -ErrorAction SilentlyContinue
            if ($installKey) {
                $registeredPython = $installKey.GetValue('ExecutablePath')
                if (-not $registeredPython) { $registeredPython = Join-Path $installKey.GetValue('') 'python.exe' }
                if ($registeredPython) { $candidates.Add($registeredPython) }
            }
        }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-TinyStrataPython -Executable $candidate) { return $candidate }
    }
    return $null
}

function Backup-TinyStrataPython {
    param([string]$VenvRoot, [hashtable]$Transaction)
    if ($null -eq $Transaction -or $Transaction.ContainsKey('PythonBackup') -or -not (Test-Path -LiteralPath $VenvRoot -PathType Container)) { return }
    $backup = $VenvRoot + '.rollback-' + [Guid]::NewGuid().ToString('N')
    # Never traverse a linked venv while making a rollback snapshot.
    if (((Get-Item -LiteralPath $VenvRoot -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        @(Get-ChildItem -LiteralPath $VenvRoot -Recurse -Force | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) {
        throw 'The Python environment contains linked paths; dependency updates were not started.'
    }
    try { Copy-Item -LiteralPath $VenvRoot -Destination $backup -Recurse -Force -ErrorAction Stop }
    catch {
        if (([IO.Path]::GetFullPath($backup)).StartsWith([IO.Path]::GetFullPath($VenvRoot) + '.rollback-', [StringComparison]::OrdinalIgnoreCase) -and (Test-Path -LiteralPath $backup)) {
            Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction SilentlyContinue
        }
        throw "Could not snapshot the existing Python environment. It was not changed: $backup. $_"
    }
    $Transaction.PythonBackup = $backup
    $Transaction.PythonVenv = [IO.Path]::GetFullPath($VenvRoot)
}

function Complete-TinyStrataPythonTransaction {
    param([hashtable]$Transaction, [switch]$Rollback)
    if ($null -eq $Transaction -or -not $Transaction.ContainsKey('PythonBackup')) { return }
    $venv = $Transaction.PythonVenv
    $backup = [IO.Path]::GetFullPath($Transaction.PythonBackup)
    if (-not $backup.StartsWith($venv + '.rollback-', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid Python rollback snapshot.' }
    if ($Rollback) {
        $failed = $venv + '.failed-' + [Guid]::NewGuid().ToString('N')
        if (Test-Path -LiteralPath $venv) { [IO.Directory]::Move($venv, $failed) }
        [IO.Directory]::Move($backup, $venv)
        if (Test-Path -LiteralPath $failed) {
            if (-not ([IO.Path]::GetFullPath($failed)).StartsWith($venv + '.failed-', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid failed Python environment directory.' }
            Remove-Item -LiteralPath $failed -Recurse -Force
        }
    } else { Remove-Item -LiteralPath $backup -Recurse -Force }
    $Transaction.Remove('PythonBackup')
}

function Initialize-TinyStrataPython {
    param(
        [Parameter(Mandatory=$true)][string]$WorkRoot,
        [Parameter(Mandatory=$true)][string]$SourceRoot,
        [Parameter(Mandatory=$true)][string]$CacheRoot,
        [hashtable]$Transaction,
        [switch]$Qwen4
    )
    $runtimeRoot = Join-Path $WorkRoot 'runtime'
    $venvRoot = Join-Path $runtimeRoot '.venv'
    $venvPython = Join-Path $venvRoot 'Scripts\python.exe'
    [IO.Directory]::CreateDirectory($runtimeRoot) | Out-Null
    [IO.Directory]::CreateDirectory($CacheRoot) | Out-Null
    if (-not (Test-TinyStrataPython -Executable $venvPython -RequirePip)) {
        $basePython = Find-TinyStrataPython -RuntimeRoot $runtimeRoot
        if (-not $basePython) {
            Write-Host 'Downloading a private Python runtime...'
            # Full regular runtime from Python.org's Windows release manifest.
            # Unlike the embeddable ZIP, this includes venv and ensurepip.
            $archive = Get-VerifiedDownload `
                -Uri 'https://www.python.org/ftp/python/3.13.16/python-3.13.16-amd64.zip' `
                -Destination (Join-Path $CacheRoot 'python-3.13.16-amd64.zip') `
                -Sha256 'bbf675bb5e763c1efbb09a3a461b259d81598a63c30c4b0d7ea11b9f063df159'
            $pythonRoot = Join-Path $runtimeRoot 'python-3.13.16'
            Expand-TinyStrataRuntimeArchive -Archive $archive -Destination $pythonRoot
            $basePython = Join-Path $pythonRoot 'python.exe'
            if (-not (Test-TinyStrataPython -Executable $basePython)) { throw 'The private Python runtime did not start.' }
        }
        Write-Host 'Preparing the private Python environment...'
        Backup-TinyStrataPython -VenvRoot $venvRoot -Transaction $Transaction
        & $basePython -I -B -m venv $venvRoot | Out-Host
        if ($LASTEXITCODE -ne 0 -or -not (Test-TinyStrataPython -Executable $venvPython -RequirePip)) {
            throw 'Could not create the private Python environment.'
        }
    }
    # A healthy environment is reused without pip install or modifications.
    $requirements = @((Join-Path $SourceRoot 'requirements.txt'))
    if ($Qwen4) { $requirements += Join-Path $SourceRoot 'cmake\qwen4-requirements.txt' }
    $requirementCheck = @'
import importlib.metadata, re, sys
from pip._vendor.packaging.requirements import Requirement
for path in sys.argv[1:]:
    for raw in open(path, encoding='utf-8-sig'):
        spec = raw.split('#', 1)[0].strip()
        if not spec:
            continue
        requirement = Requirement(spec)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        match = re.fullmatch(r'==([^\s,*]+)', str(requirement.specifier))
        if not match or importlib.metadata.version(requirement.name) != match[1]:
            raise SystemExit(1)
'@
    $requirementsHealthy = $false
    try {
        $requirementCheck | & $venvPython -I -B - @requirements 2>$null | Out-Null
        $requirementsHealthy = $LASTEXITCODE -eq 0
        if ($requirementsHealthy) {
            & $venvPython -I -B -m pip --isolated --disable-pip-version-check check 2>$null | Out-Null
            $requirementsHealthy = $LASTEXITCODE -eq 0
        }
    } catch { $requirementsHealthy = $false }
    if ($requirementsHealthy) {
        Write-Host 'Reusing the existing Python environment.'
        return $venvPython
    }
    Write-Host 'Installing API dependencies...'
    Backup-TinyStrataPython -VenvRoot $venvRoot -Transaction $Transaction
    $requirementArguments = @($requirements | ForEach-Object { '-r'; $_ })
    & $venvPython -I -B -m pip --isolated --disable-pip-version-check --no-input install `
        --index-url https://pypi.org/simple --only-binary=:all: `
        @requirementArguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'API dependency installation failed.' }
    & $venvPython -I -B -m pip --isolated --disable-pip-version-check check | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'API dependency verification failed.' }
    return $venvPython
}

function Get-TinyStrataHipRuntimeFiles {
    param([string[]]$SearchDirectories)
    # Pick one SDK directory, never fill holes with another SDK or System32.
    $source = $null
    $runtimes = @()
    foreach ($directory in $SearchDirectories) {
        $runtimes = @(Get-ChildItem -LiteralPath $directory -Filter 'amdhip64*.dll' -File -ErrorAction SilentlyContinue)
        if ($runtimes.Count) { $source = $directory; break }
    }
    if (-not $source) { throw 'The selected AMD SDK has no HIP runtime DLL.' }
    $comgr = @(Get-ChildItem -LiteralPath $source -Filter 'amd_comgr*.dll' -File)
    if (-not $comgr.Count) { throw "The selected AMD SDK is missing its matching COMGR DLL: $source" }
    $files = @($runtimes) + @($comgr)
    # Import tables and dynamic-load names both contain the DLL basename. Check
    # ASCII and UTF-16 references without loading code or initializing a GPU.
    # Older SDKs predate kpack; require it only when referenced, but include it
    # when present. Likewise do not substitute a differently named COMGR DLL.
    $references = @()
    foreach ($runtime in $runtimes) {
        $bytes = [IO.File]::ReadAllBytes($runtime.FullName)
        foreach ($encoding in @([Text.Encoding]::ASCII, [Text.Encoding]::Unicode)) {
            $references += @([regex]::Matches($encoding.GetString($bytes), '(?i)(?:rocm_kpack|amd_comgr[0-9_]*)\.dll') | ForEach-Object Value)
        }
    }
    foreach ($name in @($references | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath (Join-Path $source $name) -PathType Leaf)) {
            throw "The selected AMD SDK is missing HIP runtime dependency $name in $source. No HIP DLLs were copied."
        }
    }
    $kpack = Join-Path $source 'rocm_kpack.dll'
    if (Test-Path -LiteralPath $kpack -PathType Leaf) { $files += Get-Item -LiteralPath $kpack }
    return @($files | Sort-Object Name -Unique)
}

function Get-TinyStrataHipImports {
    param([string]$ExecutablePath)
    # Read PE import descriptors only: never load an executable or its DLLs.
    $bytes = [IO.File]::ReadAllBytes($ExecutablePath)
    if ($bytes.Length -lt 64 -or [BitConverter]::ToUInt16($bytes, 0) -ne 0x5a4d) { return @() }
    try {
        $pe = [BitConverter]::ToInt32($bytes, 60)
        if ($pe -lt 0 -or $pe + 24 -gt $bytes.Length -or [BitConverter]::ToUInt32($bytes, $pe) -ne 0x4550) { throw 'invalid PE signature' }
        $sections = [BitConverter]::ToUInt16($bytes, $pe + 6)
        $optionalSize = [BitConverter]::ToUInt16($bytes, $pe + 20)
        $optional = $pe + 24
        $magic = [BitConverter]::ToUInt16($bytes, $optional)
        $directory = if ($magic -eq 0x20b) { 112 } elseif ($magic -eq 0x10b) { 96 } else { throw 'invalid optional header' }
        $sectionTable = $optional + $optionalSize
        if ($optionalSize -lt $directory + 16 -or $sections -gt 96 -or $sectionTable + 40 * $sections -gt $bytes.Length) { throw 'invalid PE headers' }
        $importRva = [BitConverter]::ToUInt32($bytes, $optional + $directory + 8)
        if (-not $importRva) { return @() }
        $offsetOf = {
            param([uint32]$Rva)
            for ($index = 0; $index -lt $sections; $index++) {
                $section = $sectionTable + 40 * $index
                $address = [BitConverter]::ToUInt32($bytes, $section + 12)
                $size = [BitConverter]::ToUInt32($bytes, $section + 16)
                $raw = [BitConverter]::ToUInt32($bytes, $section + 20)
                if ($Rva -ge $address -and $Rva -lt [long]$address + $size) {
                    $result = [long]$raw + $Rva - $address
                    if ($result -ge $bytes.Length) { throw 'invalid section data' }
                    return [int]$result
                }
            }
            throw 'unmapped import RVA'
        }
        $descriptor = & $offsetOf $importRva
        for ($count = 0; $count -lt 4096; $count++) {
            if ($descriptor + 20 -gt $bytes.Length) { throw 'truncated import table' }
            $nameRva = [BitConverter]::ToUInt32($bytes, $descriptor + 12)
            if (-not $nameRva) { return }
            $nameOffset = & $offsetOf $nameRva
            $end = [Array]::IndexOf($bytes, [byte]0, $nameOffset)
            if ($end -lt $nameOffset -or $end - $nameOffset -gt 256) { throw 'invalid import name' }
            $name = [Text.Encoding]::ASCII.GetString($bytes, $nameOffset, $end - $nameOffset)
            if ($name -match '^amdhip64(?:_[0-9]+)?\.dll$') { $name }
            $descriptor += 20
        }
        throw 'unterminated import table'
    } catch { throw "Cannot inspect HIP imports in $ExecutablePath : $_" }
}

function Install-TinyStrataHipRuntime {
    param([string[]]$SearchDirectories, [Parameter(Mandatory=$true)][string]$EngineDirectory, [string]$SdkRoot)
    # Windows searches the executable directory before System32, then PATH.
    # AMD's Windows llama.cpp guide requires this matching three-DLL set:
    # https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/llamacpp.html#copy-the-hip-runtime-libraries
    $files = @(Get-TinyStrataHipRuntimeFiles -SearchDirectories $SearchDirectories)
    $destination = [IO.Path]::GetFullPath($EngineDirectory).TrimEnd('\')
    $windows = [IO.Path]::GetFullPath([Environment]::GetEnvironmentVariable('SystemRoot')).TrimEnd('\')
    if ($destination -eq $windows -or $destination.StartsWith($windows + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'HIP runtime DLLs must be installed beside TinyStrata, outside the Windows directory.'
    }
    $runtimeImports = @()
    foreach ($executable in @(Get-ChildItem -LiteralPath $destination -Filter 'tinystrata*.exe' -File -ErrorAction SilentlyContinue)) {
        foreach ($name in @(Get-TinyStrataHipImports -ExecutablePath $executable.FullName)) {
            $runtimeImports += $name
            if ($files.Name -notcontains $name) {
                throw "The selected AMD SDK does not provide $name required by $($executable.Name). Rebuild TinyStrata with this SDK; an old app-local or system DLL will not be substituted."
            }
        }
    }
    $runtimeImports = @($runtimeImports | Select-Object -Unique)
    if ($runtimeImports.Count -gt 1) { throw 'The native engines require different HIP runtimes. Rebuild them with one SDK.' }
    $runtimeName = if ($runtimeImports.Count) { $runtimeImports[0] } else { @($files | Where-Object { $_.Name -like 'amdhip64*.dll' })[0].Name }
    $dependencies = @()
    foreach ($dependency in @('hipblas.dll', 'rocblas.dll', 'rocsolver.dll', 'libhipblaslt.dll', 'libtensilelite-host.dll')) {
        foreach ($directory in $SearchDirectories) {
            $path = Join-Path $directory $dependency
            if (Test-Path -LiteralPath $path -PathType Leaf) {
                $dependencies += [ordered]@{ path = [IO.Path]::GetFullPath($path); sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
                break
            }
        }
    }
    if (@($dependencies | Where-Object { [IO.Path]::GetFileName($_.path) -eq 'hipblas.dll' }).Count -ne 1 -or
        @($dependencies | Where-Object { [IO.Path]::GetFileName($_.path) -eq 'rocblas.dll' }).Count -ne 1) {
        throw 'The selected AMD SDK is missing matching HIP/rocBLAS math libraries. No runtime DLLs were copied.'
    }
    $manifest = [ordered]@{
        schema = 1; runtime_dll = $runtimeName
        lib_dirs = @($SearchDirectories | ForEach-Object { [IO.Path]::GetFullPath($_) } | Select-Object -Unique)
        files = @($files | ForEach-Object { [ordered]@{ name = $_.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() } })
        dependencies = $dependencies
    }
    if ($SdkRoot) {
        if (-not (Test-Path -LiteralPath $SdkRoot -PathType Container)) { throw 'The selected HIP SDK root is missing.' }
        $manifest['sdk_root'] = [IO.Path]::GetFullPath($SdkRoot)
    }
    $manifestBytes = (New-Object Text.UTF8Encoding($false)).GetBytes(($manifest | ConvertTo-Json -Depth 5))
    $payloads = @($files | ForEach-Object { [pscustomobject]@{ Name = $_.Name; Source = $_.FullName; Bytes = $null } })
    $payloads += [pscustomobject]@{ Name = '.tinystrata-hip-runtime.json'; Source = $null; Bytes = $manifestBytes }

    # Native CLI guard uses this fixed-format proof after checking the actual
    # loaded app-local runtime/version and all three hashes independently.
    # Publish it in the same rollback transaction as the JSON and core DLLs.
    $proofBytes = [byte[]]@()
    $runtimeSource = @($files | Where-Object { $_.Name -eq $runtimeName })[0]
    $comgrFiles = @($files | Where-Object { $_.Name -match '^amd_comgr(?:_[0-9]+)?\.dll$' })
    $runtimeBytes = [IO.File]::ReadAllBytes($runtimeSource.FullName)
    $references = @()
    foreach ($encoding in @([Text.Encoding]::ASCII, [Text.Encoding]::Unicode)) {
        $references += @([regex]::Matches($encoding.GetString($runtimeBytes), '(?i)amd_comgr(?:_[0-9]+)?\.dll') | ForEach-Object Value)
    }
    $selectedComgr = @($comgrFiles | Where-Object { $references -contains $_.Name })
    if ($selectedComgr.Count -eq 0 -and $comgrFiles.Count -eq 1) { $selectedComgr = $comgrFiles }
    $kpackFiles = @($files | Where-Object { $_.Name -eq 'rocm_kpack.dll' })
    if ($selectedComgr.Count -eq 1 -and $kpackFiles.Count -eq 1) {
        $proofFiles = @($runtimeSource, $selectedComgr[0], $kpackFiles[0]) | Sort-Object Name
        $proofText = "TINYSTRATA_HIP_VMM_V1`n"
        foreach ($file in $proofFiles) {
            $proofText += $file.Name.ToLowerInvariant() + ' ' + (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant() + "`n"
        }
        $proofBytes = [Text.Encoding]::ASCII.GetBytes($proofText)
    }
    # An older SDK writes an empty proof, invalidating any prior small-grain
    # grant without blocking its verified/coarse runtime compatibility path.
    $payloads += [pscustomobject]@{ Name = '.tinystrata-hip-vmm.txt'; Source = $null; Bytes = $proofBytes }

    $changes = @()
    foreach ($file in $payloads) {
        $target = Join-Path $destination $file.Name
        if (Test-Path -LiteralPath $target -PathType Leaf) {
            if ($null -ne $file.Bytes) { $same = [Convert]::ToBase64String([IO.File]::ReadAllBytes($target)) -eq [Convert]::ToBase64String($file.Bytes) }
            else { $same = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $file.Source -Algorithm SHA256).Hash }
            if ($same) { continue }
        }
        if ((Test-Path -LiteralPath $target) -and
            ((Get-Item -LiteralPath $target).PSIsContainer -or ((Get-Item -LiteralPath $target).Attributes -band [IO.FileAttributes]::ReadOnly))) {
            throw "Cannot install the selected AMD runtime: $target is not a writable DLL file. Choose a writable TinyStrata engine directory."
        }
        $changes += [pscustomobject]@{ Source = $file.Source; Bytes = $file.Bytes; Target = $target; Name = $file.Name; Existed = (Test-Path -LiteralPath $target -PathType Leaf) }
    }
    if (-not $changes.Count) { return }
    $stage = Join-Path $destination ('.tinystrata-hip-' + [Guid]::NewGuid().ToString('N'))
    $installed = @()
    $keepBackup = $false
    try {
        [IO.Directory]::CreateDirectory($stage) | Out-Null
        # Read/validate the complete source set before replacing any target.
        foreach ($change in $changes) {
            $staged = Join-Path $stage $change.Name
            if ($null -ne $change.Bytes) { [IO.File]::WriteAllBytes($staged, $change.Bytes) }
            else { Copy-Item -LiteralPath $change.Source -Destination $staged -ErrorAction Stop }
        }
        # SDK updates or a failed copy must not publish a mixed generation.
        # Compare staged bytes to the manifest captured before any replacement.
        foreach ($entry in $manifest.files) {
            $staged = Join-Path $stage $entry.name
            $checked = if (Test-Path -LiteralPath $staged -PathType Leaf) { $staged } else { Join-Path $destination $entry.name }
            if ((Get-FileHash -LiteralPath $checked -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) {
                throw "The selected HIP SDK changed while preparing $($entry.name). No runtime DLLs were published."
            }
        }
        foreach ($entry in $dependencies) {
            if ((Get-FileHash -LiteralPath $entry.path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) {
                throw "The selected HIP math SDK changed while preparing $($entry.path). No runtime DLLs were published."
            }
        }
        foreach ($change in $changes) {
            $staged = Join-Path $stage $change.Name
            if ($change.Existed) { [IO.File]::Replace($staged, $change.Target, (Join-Path $stage ($change.Name + '.old'))) }
            else { [IO.File]::Move($staged, $change.Target) }
            $installed += $change
        }
    } catch {
        $failure = $_
        foreach ($change in @($installed | Sort-Object Name -Descending)) {
            try {
                if ($change.Existed) { [IO.File]::Replace((Join-Path $stage ($change.Name + '.old')), $change.Target, (Join-Path $stage ($change.Name + '.failed'))) }
                else { [IO.File]::Delete($change.Target) }
            } catch { $keepBackup = $true }
        }
        $extra = if ($keepBackup) { " Recovery files remain in $stage." } else { ' Existing HIP DLLs were left unchanged.' }
        throw "Cannot install the selected AMD runtime beside TinyStrata. The engine directory must be writable and its DLLs must not be in use: $destination. $failure$extra"
    } finally {
        # This generated staging directory is confined to the named engine directory.
        if (-not $keepBackup -and (Test-Path -LiteralPath $stage)) {
            if (-not ([IO.Path]::GetFullPath($stage)).StartsWith($destination + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid HIP staging directory.' }
            Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction Stop
        }
    }
}

function Initialize-TinyStrataRuntime {
    param(
        [Parameter(Mandatory=$true)][string]$RuntimeRoot,
        [Parameter(Mandatory=$true)][string]$CacheRoot,
        [string[]]$SearchDirectories = @(),
        [string[]]$HipRuntimeDirectories = @(),
        [string]$HipSdkRoot,
        [string]$EngineDirectory,
        [ValidateSet('cuda', 'hip')][string]$Backend = 'cuda'
    )
    [IO.Directory]::CreateDirectory($RuntimeRoot) | Out-Null
    [IO.Directory]::CreateDirectory($CacheRoot) | Out-Null
    $cudaDirectories = New-Object System.Collections.Generic.List[string]
    $search = @($SearchDirectories | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } | Select-Object -Unique)
    # Only the deliberately selected SDK can provide HIP binaries. Loader
    # fallback directories may already contain a previous app-local runtime.
    $runtimeSearch = $search
    if ($Backend -eq 'hip') {
        $runtimeSearch = @($HipRuntimeDirectories | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } | Select-Object -Unique)
        if (-not $runtimeSearch.Count) { throw 'The selected AMD SDK runtime directories are required.' }
    }
    $haveCuda = $true
    foreach ($dll in $(if ($Backend -eq 'hip') { @('amdhip64*.dll', 'hipblas.dll', 'rocblas.dll') } else { @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll') })) {
        $found = $null
        foreach ($directory in $runtimeSearch) {
            $candidate = @(Get-ChildItem -LiteralPath $directory -Filter $dll -File -ErrorAction SilentlyContinue)
            if ($candidate.Count -gt 0) { $found = $directory; break }
        }
        if (-not $found) { $haveCuda = $false; break }
        $cudaDirectories.Add($found)
    }
    if ($Backend -eq 'hip' -and -not $haveCuda) { throw 'The selected AMD SDK is missing HIP/hipBLAS/rocBLAS runtime DLLs in its bin/lib folders.' }
    if ($Backend -eq 'hip') {
        if (-not $EngineDirectory) { throw 'A TinyStrata engine directory is required to select the AMD runtime on Windows.' }
        Install-TinyStrataHipRuntime -SearchDirectories $runtimeSearch -EngineDirectory $EngineDirectory -SdkRoot $HipSdkRoot
    }
    # Keep already installed, sufficiently recent CRT libraries. Older system
    # copies must not override newer MSVC exports required by the engine.
    $systemDirectory = [Environment]::SystemDirectory
    $haveVc = $true
    foreach ($dll in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll')) {
        $candidate = Join-Path $systemDirectory $dll
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { $haveVc = $false; break }
        $info = [Diagnostics.FileVersionInfo]::GetVersionInfo($candidate)
        if ($info.FileMajorPart -lt 14 -or ($info.FileMajorPart -eq 14 -and $info.FileMinorPart -lt 51)) {
            $haveVc = $false; break
        }
    }
    # Pinned official CUDA 13.2.2 redistributables. Only runtime DLLs are
    # extracted; this does not install the full toolkit or NVIDIA driver.
    $packages = @(
        @{
            Name = 'cuda_cudart-13.2.2.zip'
            Uri = 'https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.2.86-archive.zip'
            Sha256 = '024e0c1055343d9d2a7d35c90fb7695db14cc2f05bb962198eb18b92c73b32be'
            Pattern = '/bin/(x64/)?[^/]+\.dll$'
        },
        @{
            Name = 'libcublas-13.2.2.zip'
            Uri = 'https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.4.1.3-archive.zip'
            Sha256 = 'bc6f590490134f4dbe29672b72e536c44362cc5f738a0f7e48c8c3c141e9b24a'
            Pattern = '/bin/(x64/)?[^/]+\.dll$'
        },
        @{
            Name = 'vc-runtime-14.52.36815.vsix'
            Uri = 'https://download.visualstudio.microsoft.com/download/pr/f78411dd-a322-4033-97d4-6a65512ee337/3a1c232793a80f6d794b21847e1dc90df1ca3db005a5f70548b510249bd2ca58/Microsoft.VC.14.52.CRT.Redist.X64.base.vsix'
            Sha256 = '3a1c232793a80f6d794b21847e1dc90df1ca3db005a5f70548b510249bd2ca58'
            Pattern = '/x64/Microsoft\.VC[0-9]+\.(CRT|OpenMP)/[^/]+\.dll$'
        }
    )
    foreach ($package in $packages) {
        if ($package.Name -like 'vc-runtime*' -and $haveVc) { continue }
        if ($package.Name -notlike 'vc-runtime*' -and $haveCuda) { continue }
        Write-Host ('Preparing runtime: ' + $package.Name)
        $archive = Get-VerifiedDownload -Uri $package.Uri `
            -Destination (Join-Path $CacheRoot $package.Name) -Sha256 $package.Sha256
        Expand-TinyStrataRuntimeArchive -Archive $archive -Destination $RuntimeRoot `
            -IncludePattern $package.Pattern -Flatten
    }
    $required = @()
    if (-not $haveCuda) { $required += @('cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll') }
    if (-not $haveVc) { $required += @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'vcomp140.dll') }
    foreach ($requiredDll in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $RuntimeRoot $requiredDll) -PathType Leaf)) {
            throw "Runtime package is missing $requiredDll."
        }
    }
    if (-not $haveVc -and $EngineDirectory) {
        [IO.Directory]::CreateDirectory($EngineDirectory) | Out-Null
        # App-local CRTs override older System32 versions. PATH alone does not.
        $vcNames = @('msvcp140*.dll', 'vcruntime140*.dll', 'vcomp140.dll', 'concrt140.dll', 'vccorlib140.dll')
        foreach ($pattern in $vcNames) {
            foreach ($file in @(Get-ChildItem -LiteralPath $RuntimeRoot -Filter $pattern -File)) {
                $target = Join-Path $EngineDirectory $file.Name
                if ([IO.Path]::GetFullPath($target) -eq [IO.Path]::GetFullPath($file.FullName)) { continue }
                Copy-Item -LiteralPath $file.FullName -Destination $target -Force
            }
        }
    }
    $directories = @()
    if ($haveCuda) { $directories += @($cudaDirectories | Select-Object -Unique) }
    if ($Backend -eq 'hip') { $directories += $search }
    if (-not $haveCuda -or -not $haveVc) { $directories += $RuntimeRoot }
    return @($directories | Select-Object -Unique)
}

function Get-TinyStrataConfig {
    param([string]$Path)
    if (Test-Path -LiteralPath $Path -PathType Leaf) { return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
    return $null
}

function Get-TinyStrataSavedProcess {
    param([string]$StatePath, [string]$ConfigPath, [string]$SourcePath, [int]$ApiPort)
    if (-not (Test-Path -LiteralPath $StatePath -PathType Leaf)) { return $null }
    try {
        $state = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
        if ($state.config -ne $ConfigPath -or $state.source -ne $SourcePath -or $state.port -ne $ApiPort) { return $null }
        $process = Get-Process -Id $state.pid -ErrorAction Stop
        # PowerShell 7.5+ decodes ISO JSON dates as DateTime; 5.1 keeps strings.
        $started = if ($state.started -is [DateTime]) { $state.started.ToUniversalTime().ToString('o') } else { [string]$state.started }
        if ($process.StartTime.ToUniversalTime().ToString('o') -ne $started) { return $null }
        $details = Get-CimInstance Win32_Process -Filter ("ProcessId={0}" -f $state.pid)
        if (-not $details.CommandLine -or $details.CommandLine.IndexOf($ConfigPath, [StringComparison]::OrdinalIgnoreCase) -lt 0 -or
            $details.CommandLine -notmatch 'serve\.server') { return $null }
        $process | Add-Member -NotePropertyName TinyStrataApiSourceFingerprint -NotePropertyValue $state.api_source_fingerprint -Force
        return $process
    } catch { return $null }
}

function Get-TinyStrataApiSourceFingerprint {
    param([string]$SourceRoot)
    $root = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
    $paths = New-Object 'System.Collections.Generic.List[string]'
    foreach ($name in @('requirements.txt', 'run.py')) { $paths.Add((Join-Path $root $name)) }
    foreach ($file in Get-ChildItem -LiteralPath (Join-Path $root 'serve') -Recurse -File) {
        if ($file.Extension -in @('.py', '.jinja')) { $paths.Add($file.FullName) }
    }
    $paths.Sort([StringComparer]::Ordinal)
    $entries = foreach ($path in $paths) {
        $name = $path.Substring($root.Length + 1).Replace('\', '/')
        '{0}:{1}' -f $name, (Get-FileHash -LiteralPath $path -Algorithm SHA256 -ErrorAction Stop).Hash
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes(($entries -join "`n")))).Replace('-', '').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

function Test-TinyStrataRunningApiCurrent {
    param($Server, $Configuration, [string]$SourceRoot, [string]$Backend,
          [string]$WorkRoot, [bool]$IncludeUI = $false, [string]$Vision)
    if (-not $Configuration.exe -or $Configuration.backend -ne $Backend -or
        $Server.TinyStrataApiSourceFingerprint -ne (Get-TinyStrataApiSourceFingerprint -SourceRoot $SourceRoot)) { return $false }
    $exe = [string]$Configuration.exe
    if (-not [IO.Path]::IsPathRooted($exe)) { $exe = Join-Path $SourceRoot $exe }
    if ($Backend -eq 'sycl') {
        try {
            . (Join-Path $SourceRoot 'cmake\install-intel-runtime.ps1')
            . (Join-Path $SourceRoot 'cmake\intel-runtime-package.ps1')
            $catalog = Join-Path $SourceRoot 'cmake\intel-runtime-catalog.json'
            $target = if ($Configuration.intel_profile -eq 'generic') { '' } else { 'intel_gpu_ptl_h' }
            $artifact = Get-TinyStrataIntelRuntimeArtifact -CatalogPath $catalog -Profile $Configuration.intel_profile -Model $Configuration.model_name -AotTarget $target
            if (-not (Test-TinyStrataIntelRuntimeCurrent -Configuration $Configuration -WorkRoot $WorkRoot -Artifact $artifact)) { return $false }
            $mode = if ($Configuration.arch -eq 'lfm2moe') { 'no' } else { $Vision }
            if ($mode -and $Configuration.vision_mode -ne $mode) { return $false }
            if ($IncludeUI) {
                . (Join-Path $SourceRoot 'cmake\install-intel-ui-runtimes.ps1')
                Assert-TinyStrataIntelUiRuntimesCurrent -SourceRoot $SourceRoot -WorkRoot $WorkRoot -CatalogPath $catalog -SelectedModel $Configuration.model_name -AotTarget $target -Vision $Vision
            }
            return $true
        } catch { return $false }
    }
    $fingerprint = Get-TinyStrataSourceFingerprint -Directory $SourceRoot -NativeOnly -Backend $Backend
    # Source and binary identity suffice for an already running installation.
    # Starting from a cached build still requires the full toolchain proof.
    try {
        $stamp = Get-Content -LiteralPath (Join-Path (Split-Path -Parent $exe) '.tinystrata-native-build.json') -Raw -ErrorAction Stop | ConvertFrom-Json
        $name = Split-Path -Leaf $exe
        return ($stamp.schema -eq 2 -and $stamp.backend -eq $Backend -and $stamp.source_fingerprint -eq $fingerprint -and
                $stamp.files.$name -eq (Get-FileHash -LiteralPath $exe -Algorithm SHA256 -ErrorAction Stop).Hash)
    } catch { return $false }
}

function Get-TinyStrataRunningApiProfiles {
    param([string]$SourceRoot, [string]$RuntimeRoot, [string[]]$Families, [int]$Port, [string]$Backend = 'auto')
    $configRoot = Join-Path $RuntimeRoot '.tinystrata'
    foreach ($name in $Families) {
        $family = Get-TinyStrataModelFamily -Name $name -Backend $Backend
        $statePath = Join-Path $RuntimeRoot $family.StateFile
        $state = Get-TinyStrataConfig -Path $statePath
        $savedPort = 0
        if (-not $state -or -not [int]::TryParse([string]$state.port, [ref]$savedPort) -or
            $savedPort -lt 1 -or $savedPort -gt 65535 -or ($Port -and $savedPort -ne $Port)) { continue }
        $configPath = Join-Path $configRoot $family.ConfigFile
        if ($family.Name -eq 'qwen36' -and $state.config -eq (Join-Path $configRoot 'config-qwen36.json')) {
            $configPath = [string]$state.config
        }
        $cfg = Get-TinyStrataConfig -Path $configPath
        if (-not $cfg -or (($cfg.backend -eq 'sycl') -ne ($Backend -eq 'sycl'))) { continue }
        $server = Get-TinyStrataSavedProcess -StatePath $statePath -ConfigPath $configPath -SourcePath $SourceRoot -ApiPort $savedPort
        if ($server) {
            $originalConfigPath = $configPath
            $originalStatePath = $statePath
            if ($Backend -eq 'sycl') {
                $health = Invoke-TinyStrataApi -BaseUrl "http://127.0.0.1:$savedPort" -Path '/health'
                $active = @('qwen36','tiel','gemma4','lfm2','clover','qwen4') | ForEach-Object { Get-TinyStrataModelFamily -Name $_ -Backend sycl } |
                          Where-Object { $_.Model -eq $health.model } | Select-Object -First 1
                if (-not $active -or $health.backend -ne 'sycl') { throw 'The saved Intel API does not identify a supported active model; it was left unchanged.' }
                $family = $active
                $configPath = Join-Path $configRoot $family.ConfigFile
                $statePath = Join-Path $RuntimeRoot $family.StateFile
                $cfg = Get-TinyStrataConfig -Path $configPath
                if (-not $cfg -or $cfg.backend -ne 'sycl' -or $cfg.model_name -ne $health.model -or $cfg.intel_profile -ne $health.intel_profile) {
                    throw 'The active Intel profile is missing or differs from the running API; it was left unchanged.'
                }
            }
            [pscustomobject]@{ Family=$family; ConfigPath=$configPath; Configuration=$cfg; StatePath=$statePath; Port=$savedPort; Server=$server;
                              OriginalConfigPath=$originalConfigPath; OriginalStatePath=$originalStatePath }
        }
    }
}

function Test-TinyStrataPortOwner {
    param([int]$ApiPort, [int]$RootProcessId)
    $listeners = @(Get-NetTCPConnection -LocalPort $ApiPort -State Listen -ErrorAction SilentlyContinue)
    if ($listeners.Count -eq 0) { return $false }
    foreach ($listener in $listeners) {
        $owner = [int]$listener.OwningProcess
        $matched = $false
        for ($depth = 0; $depth -lt 8 -and $owner -gt 0; $depth++) {
            if ($owner -eq $RootProcessId) { $matched = $true; break }
            $details = Get-CimInstance Win32_Process -Filter ("ProcessId={0}" -f $owner)
            if (-not $details) { break }
            $owner = [int]$details.ParentProcessId
        }
        if (-not $matched) { return $false }
    }
    return $true
}

function Invoke-TinyStrataApi {
    param([string]$BaseUrl, [string]$Path, [string]$Method = 'GET', [hashtable]$Headers = @{}, [string]$Python)
    # Invoke-RestMethod cannot send UTF-8 header bytes consistently across
    # Windows PowerShell and pwsh. Pass only the non-ASCII case to the API's
    # interpreter, with the credential on stdin (ASCII-safe on both shells).
    if ($Headers['Authorization'] -match '[^\x00-\x7f]') {
        if (-not $Python -or $BaseUrl -notmatch '^http://127\.0\.0\.1:[0-9]+$') { throw 'Expected a local TinyStrata API.' }
        $port = ([uri]$BaseUrl).Port
        $code = @'
import base64,http.client,json,sys
port,path,method=sys.argv[1:]
headers={'Authorization':base64.b64decode(sys.stdin.buffer.readline())}
body=b'{}' if method=='POST' else None
if body:headers['Content-Type']='application/json'
c=http.client.HTTPConnection('127.0.0.1',int(port),timeout=5)
try:
    c.request(method,path,body,headers)
    r=c.getresponse()
    if not 200<=r.status<300:sys.exit('TinyStrata API returned HTTP '+str(r.status))
    print(json.dumps(json.loads(r.read())))
except Exception:
    sys.exit('TinyStrata API request failed.')
finally:c.close()
'@
        $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Headers.Authorization))
        $raw = $encoded | & $Python -I -X utf8 -B -c $code $port $Path $Method
        if ($LASTEXITCODE -ne 0) { throw 'TinyStrata API request failed.' }
        return ($raw | ConvertFrom-Json)
    }
    $request = @{ Uri = $BaseUrl + $Path; Method = $Method; Headers = $Headers; TimeoutSec = 5; UseBasicParsing = $true; ErrorAction = 'Stop' }
    if ($Method -eq 'POST') { $request.ContentType = 'application/json'; $request.Body = '{}' }
    return Invoke-RestMethod @request
}

function Test-TinyStrataInferenceReady {
    param($Health, $Configuration)
    $requireImages = -not ($Configuration -and ($Configuration.vision_mode -eq 'no' -or $Configuration.arch -eq 'lfm2moe'))
    # Re-downloading the model cannot fix a temporary VRAM shortage.
    return [bool]($Health.loaded -and (-not $requireImages -or $Health.images -or
        ($Health.PSObject.Properties['vision_paused_reason'] -and $Health.vision_paused_reason -ceq 'low_vram')))
}

function Get-TinyStrataModelFamily {
    param([string]$Name = 'qwen36', [string]$Backend = 'auto')
    if ($Backend -eq 'sycl') {
        if ($Name -in @('qwen36','qwen3.6')) { return [pscustomobject]@{ Name='qwen36'; Model='qwen3.6-35b-a3b'; Arch='qwen35moe'; IntelProfile='b390-qwen36'; ConfigFile='config-sycl.json'; StateFile='server-state-sycl.json'; NativeFile='tinystrata-intel.exe'; Port=18085 } }
        if ($Name -in @('tiel','tiel-coder')) { return [pscustomobject]@{ Name='tiel'; Model='tiel-coder-35b-a3b'; Arch='qwen35moe'; IntelProfile='b390-tiel-coder'; ConfigFile='config-tiel-coder-sycl.json'; StateFile='server-state-tiel-coder-sycl.json'; NativeFile='tinystrata-intel.exe'; Port=18085 } }
        if ($Name -in @('gemma4','gemma-4')) { return [pscustomobject]@{ Name='gemma4'; Model='gemma-4-26b-a4b-it'; Arch='gemma4'; IntelProfile='b390-gemma4'; ConfigFile='config-gemma4-sycl.json'; StateFile='server-state-gemma4-sycl.json'; NativeFile='tinystrata-intel.exe'; Port=18085 } }
        if ($Name -in @('lfm2','lfm2.5')) { return [pscustomobject]@{ Name='lfm2'; Model='lfm2.5-24b-a2b'; Arch='lfm2moe'; IntelProfile='b390-lfm25'; ConfigFile='config-lfm2-sycl.json'; StateFile='server-state-lfm2-sycl.json'; NativeFile='tinystrata-intel.exe'; Port=18085 } }
        if ($Name -eq 'clover') { return [pscustomobject]@{ Name='clover'; Model='clover-35b-a3b-preview'; Arch='clover_moe'; IntelProfile='b390-clover'; ConfigFile='config-clover-sycl.json'; StateFile='server-state-clover-sycl.json'; NativeFile='tinystrata-intel.exe'; Port=18085 } }
        if ($Name -eq 'qwen4') { return [pscustomobject]@{ Name='qwen4'; Model='qwen4-35b-a3b'; Arch='qwen4exp'; IntelProfile='b390-qwen4'; ConfigFile='config-qwen4-sycl.json'; StateFile='server-state-qwen4-sycl.json'; NativeFile='tinystrata-intel.exe'; Port=18085 } }
        throw 'Select a pinned Intel model; a published model-specific runtime is required.'
    }
    switch ($Name) {
        { $_ -in @('qwen36', 'qwen3.6') } {
            return [pscustomobject]@{ Name = 'qwen36'; ConfigFile = 'config.json'; StateFile = 'server-state.json'; NativeFile = 'tinystrata.exe'; Port = 18080 }
        }
        { $_ -in @('lfm2', 'lfm2.5') } {
            return [pscustomobject]@{ Name = 'lfm2'; ConfigFile = 'config-lfm2.json'; StateFile = 'server-state-lfm2.json'; NativeFile = 'tinystrata-lfm2.exe'; Port = 18081 }
        }
        { $_ -in @('gemma4', 'gemma-4') } {
            return [pscustomobject]@{ Name = 'gemma4'; ConfigFile = 'config-gemma4.json'; StateFile = 'server-state-gemma4.json'; NativeFile = 'tinystrata-gemma4.exe'; Port = 18082 }
        }
        'clover' {
            return [pscustomobject]@{ Name = 'clover'; ConfigFile = 'config-clover.json'; StateFile = 'server-state-clover.json'; NativeFile = 'tinystrata.exe'; Port = 18083 }
        }
        { $_ -in @('tiel', 'tiel-coder') } {
            return [pscustomobject]@{ Name = 'tiel'; ConfigFile = 'config-tiel-coder.json'; StateFile = 'server-state-tiel-coder.json'; NativeFile = 'tinystrata.exe'; Port = 18084 }
        }
        { $_ -in @('inkling2', 'inkling-2-mini') } {
            return [pscustomobject]@{ Name = 'inkling2'; Model = 'inkling-2-mini'; Arch = 'inkling2_loop'; ConfigFile = 'config-inkling2.json'; StateFile = 'server-state-inkling2.json'; NativeFile = 'tinystrata-inkling2.exe'; Port = 18086 }
        }
        'qwen4' {
            return [pscustomobject]@{ Name = 'qwen4'; Model = 'qwen4-35b-a3b'; Arch = 'qwen4exp'; ConfigFile = 'config-qwen4.json'; StateFile = 'server-state-qwen4.json'; NativeFile = 'tinystrata-qwen4.exe'; Port = 18087 }
        }
        default { throw "Unsupported TinyStrata model family: $Name" }
    }
}

function Initialize-TinyStrataUiSource {
    param([string]$SourceRoot, [string]$WorkRoot)
    $uiRoot = Join-Path $SourceRoot 'ui'
    $runner = Join-Path $SourceRoot 'run-ui.bat'
    $required = @('ui\launch.py', 'ui\server.py', 'ui\requirements.txt', 'ui\web\index.html', 'run-ui.bat')
    $complete = $true
    foreach ($path in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot $path) -PathType Leaf)) { $complete = $false; break }
    }
    if ($complete) { return }
    if ((Test-Path -LiteralPath (Join-Path $SourceRoot '.git')) -or
        ((Get-Item -LiteralPath $SourceRoot -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'The optional UI is missing from this Git checkout or linked source directory. Update the checkout first; the API was left unchanged.'
    }
    if (Test-Path -LiteralPath $uiRoot) {
        $existingUiPaths = @(Get-Item -LiteralPath $uiRoot -Force) + @(Get-ChildItem -LiteralPath $uiRoot -Recurse -Force)
        if (@($existingUiPaths | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count -gt 0) {
            throw 'The existing UI contains a linked path; it was left unchanged.'
        }
    }
    if ((Test-Path -LiteralPath $runner) -and ((Get-Item -LiteralPath $runner -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'The UI launcher is a linked path; it was left unchanged.'
    }
    $cacheRoot = Join-Path $WorkRoot 'installer'
    $commit = Invoke-RestMethod -Uri 'https://api.github.com/repos/kbc20f11/TinyStrata/commits/main' `
        -Headers @{ 'User-Agent' = 'TinyStrata-UI-Installer'; Accept = 'application/vnd.github+json' } -TimeoutSec 30
    $revision = [string]$commit.sha
    if ($revision -notmatch '^[a-f0-9]{40}$') { throw 'GitHub returned an invalid TinyStrata revision.' }
    $archive = Join-Path $cacheRoot ("TinyStrata-$revision.zip")
    Write-Host "Preparing the optional UI ($($revision.Substring(0, 7)))..."
    Get-TinyStrataOfficialFile -Uri ("https://codeload.github.com/kbc20f11/TinyStrata/zip/$revision") -Destination $archive
    $staging = Join-Path $cacheRoot ('ui-source-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $staging -Force | Out-Null
    $unpacked = Join-Path $staging ("TinyStrata-$revision")
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName -match ':') { throw 'GitHub source archive contains an unexpected path.' }
            $target = [IO.Path]::GetFullPath((Join-Path $staging $entry.FullName.Replace('/', '\')))
            if (-not $entry.Name -and $target.TrimEnd('\') -eq $unpacked) { continue }
            if (-not $target.StartsWith($unpacked + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'GitHub source archive contains an unexpected path.' }
            $relative = $target.Substring($unpacked.Length + 1)
            if (-not $entry.Name -or ($relative -ne 'run-ui.bat' -and -not $relative.StartsWith('ui\', [StringComparison]::OrdinalIgnoreCase))) { continue }
            New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $false)
        }
    } finally { $zip.Dispose() }
    foreach ($path in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $unpacked $path) -PathType Leaf)) { throw 'Downloaded TinyStrata UI sources are incomplete.' }
    }
    # Add only the optional UI. API source, binaries, settings and model files
    # stay in place, so an already running API does not need to restart.
    $backup = Join-Path $staging 'previous-ui'
    New-Item -ItemType Directory -Path $backup | Out-Null
    foreach ($existing in @($uiRoot, $runner)) {
        if (Test-Path -LiteralPath $existing) { Copy-Item -LiteralPath $existing -Destination $backup -Recurse -Force }
    }
    Copy-Item -LiteralPath (Join-Path $unpacked 'ui') -Destination $SourceRoot -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $unpacked 'run-ui.bat') -Destination $runner -Force
}

function Initialize-TinyStrataUiDependencies {
    param([string]$SourceRoot, [string]$WorkRoot, [string]$Python)
    $requirements = Join-Path $SourceRoot 'ui\requirements.txt'
    $venvRoot = Join-Path $WorkRoot 'runtime\.venv'
    if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) { throw 'Optional UI requirements are missing. Update the UI sources first.' }
    # Never direct pip at a global interpreter, even if an existing runtime path
    # was replaced or linked. pip also gets its own --require-virtualenv guard.
    $privateCheck = 'from pathlib import Path;import sys;assert sys.prefix != sys.base_prefix and Path(sys.prefix).resolve()==Path(sys.argv[1]).resolve()'
    $privateReady = $false
    try {
        & $Python -I -B -c $privateCheck $venvRoot 2>$null | Out-Null
        $privateReady = $LASTEXITCODE -eq 0
    } catch { $privateReady = $false }
    if (-not $privateReady) { throw 'Optional UI dependencies require this installation''s private Python virtual environment; no packages were installed.' }
    $requirementCheck = @'
import importlib.metadata, re, sys
for raw in open(sys.argv[1], encoding='utf-8-sig'):
    spec = raw.split('#', 1)[0].strip()
    if not spec:
        continue
    match = re.fullmatch(r'([A-Za-z0-9_.-]+)==([^\s]+)', spec)
    if not match or importlib.metadata.version(match[1]) != match[2]:
        raise SystemExit(1)
'@
    # DDGS exposes a lazy proxy from its package root. Import the implementation
    # as well: metadata/pip check alone cannot detect missing package files or a
    # dependency which cannot actually load in this private interpreter.
    $importCheck = 'from ddgs.ddgs import DDGS; assert callable(DDGS)'
    $healthy = $false
    $repairUiPackages = $false
    try {
        $requirementCheck | & $Python -I -B - $requirements 2>$null | Out-Null
        $healthy = $LASTEXITCODE -eq 0
        if ($healthy) {
            & $Python -I -B -m pip --isolated --require-virtualenv --disable-pip-version-check check 2>$null | Out-Null
            $healthy = $LASTEXITCODE -eq 0
        }
        if ($healthy) {
            $repairUiPackages = $true # Also retain repair intent if native stderr throws in Windows PowerShell.
            & $Python -I -B -c $importCheck 2>$null | Out-Null
            $healthy = $LASTEXITCODE -eq 0
            $repairUiPackages = -not $healthy
        }
    } catch { $healthy = $false }
    if ($healthy) { Write-Host 'Reusing the optional UI dependencies.'; return }
    Write-Host 'Installing optional UI search dependencies in the private environment...'
    $installArguments = @('-I', '-B', '-m', 'pip', '--isolated', '--require-virtualenv', '--disable-pip-version-check', '--no-input', 'install',
                          '--index-url', 'https://pypi.org/simple', '--only-binary=:all:')
    if ($repairUiPackages) { $installArguments += '--force-reinstall' }
    $installArguments += @('-r', $requirements)
    & $Python @installArguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Optional UI dependency installation failed. The API was left unchanged.' }
    & $Python -I -B -m pip --isolated --require-virtualenv --disable-pip-version-check check | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Optional UI dependency verification failed. The API was left unchanged.' }
    $requirementCheck | & $Python -I -B - $requirements | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'Optional UI dependency version verification failed. The API was left unchanged.' }
    & $Python -I -B -c $importCheck | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "DDGS could not be loaded by the UI's private Python: $Python. The UI was not started; inspect the import error above." }
}

function Initialize-TinyStrataShellLink {
    if ('TinyStrata.WindowsShellLink' -as [type]) { return }
    # WScript.Shell can replace characters outside the system code page
    # before saving them, even in a Unicode .lnk file. Use IShellLinkW directly.
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text;

namespace TinyStrata {
    public sealed class WindowsShellLink {
        [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
        private class ShellLink {}

        // Keep the method order of IShellLinkW in the Windows SDK.
        [ComImport, Guid("000214F9-0000-0000-C000-000000000046")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IShellLinkW {
            void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int length, IntPtr findData, uint flags);
            void GetIDList(out IntPtr idList);
            void SetIDList(IntPtr idList);
            void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder description, int length);
            void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string description);
            void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder directory, int length);
            void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string directory);
            void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder arguments, int length);
            void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string arguments);
            void GetHotkey(out ushort hotkey);
            void SetHotkey(ushort hotkey);
            void GetShowCmd(out int showCmd);
            void SetShowCmd(int showCmd);
            void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int length, out int index);
            void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
            void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved);
            void Resolve(IntPtr window, uint flags);
            void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
        }

        public string TargetPath { get; private set; }
        public string Arguments { get; private set; }
        public string WorkingDirectory { get; private set; }
        public string IconPath { get; private set; }
        public int IconIndex { get; private set; }
        public int ShowCommand { get; private set; }

        public static void Save(string filename, string target, string arguments, string directory,
                                string description, string icon, int iconIndex) {
            object instance = new ShellLink();
            try {
                var link = (IShellLinkW)instance;
                link.SetPath(target);
                link.SetArguments(arguments);
                link.SetWorkingDirectory(directory);
                link.SetDescription(description);
                link.SetShowCmd(7); // SW_SHOWMINNOACTIVE
                link.SetIconLocation(icon, iconIndex);
                ((IPersistFile)instance).Save(filename, true);
            } finally {
                Marshal.FinalReleaseComObject(instance);
            }
        }

        public static WindowsShellLink Read(string filename) {
            object instance = new ShellLink();
            try {
                ((IPersistFile)instance).Load(filename, 0); // STGM_READ
                var link = (IShellLinkW)instance;
                var text = new StringBuilder(32768);
                var result = new WindowsShellLink();
                link.GetPath(text, text.Capacity, IntPtr.Zero, 0);
                result.TargetPath = text.ToString();
                link.GetArguments(text, text.Capacity);
                result.Arguments = text.ToString();
                link.GetWorkingDirectory(text, text.Capacity);
                result.WorkingDirectory = text.ToString();
                int iconIndex, showCmd;
                link.GetIconLocation(text, text.Capacity, out iconIndex);
                link.GetShowCmd(out showCmd);
                result.IconPath = text.ToString();
                result.IconIndex = iconIndex;
                result.ShowCommand = showCmd;
                return result;
            } finally {
                Marshal.FinalReleaseComObject(instance);
            }
        }
    }
}
'@
}

function Initialize-TinyStrataDesktopShortcut {
    param([string]$SourceRoot, [string]$WorkRoot,
          [string]$DesktopDirectory = [Environment]::GetFolderPath('DesktopDirectory'),
          [string]$Backend = 'auto', [string]$IntelProfile = 'b390-qwen36')
    # Resolve the user's actual shell Desktop, including OneDrive/redirection;
    # never assume that it is a directory named Desktop under USERPROFILE.
    if (-not $DesktopDirectory) { throw 'The current user desktop directory could not be found.' }
    $source = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
    $work = [IO.Path]::GetFullPath($WorkRoot).TrimEnd('\')
    $stateRoot = Join-Path $work $(if ($Backend -eq 'sycl') { 'runtime\ui-sycl' } else { 'runtime\ui' })
    $helperPath = Join-Path $stateRoot 'desktop-launch.ps1'
    $shortcutPath = Join-Path $DesktopDirectory $(if ($Backend -ne 'sycl') { 'TinyStrata.lnk' }
        elseif ($IntelProfile -eq 'generic') { 'TinyStrata Intel (Preview).lnk' } else { 'TinyStrata Intel.lnk' })
    foreach ($path in @($helperPath, $shortcutPath)) {
        if (Test-Path -LiteralPath $path) {
            $item = Get-Item -LiteralPath $path -Force
            if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "The shortcut destination is linked or is a directory; it was left unchanged: $path"
            }
        }
    }
    [IO.Directory]::CreateDirectory($stateRoot) | Out-Null
    [IO.Directory]::CreateDirectory($DesktopDirectory) | Out-Null
    # Keep this launcher outside the source/update directory. No model or port
    # is pinned here: ui/launch.py reads the saved UI selections on each click.
    $helperText = ('$tinyStrataSource = ''{0}''' -f $source.Replace("'", "''")) + "`r`n" +
                  ('$tinyStrataWork = ''{0}''' -f $work.Replace("'", "''")) + "`r`n" +
                  ('$tinyStrataBackend = ''{0}''' -f $Backend.Replace("'", "''")) + "`r`n" +
                  ('$tinyStrataIntelProfile = ''{0}''' -f $(if ($Backend -eq 'sycl') { $IntelProfile.Replace("'", "''") } else { '' })) + "`r`n"
    $helperText += @'
$ErrorActionPreference = 'Stop'
$tinyStrataState = Join-Path $tinyStrataWork 'runtime\ui'
if ($tinyStrataBackend -eq 'sycl') { $tinyStrataState = Join-Path $tinyStrataWork 'runtime\ui-sycl' }
$tinyStrataStdout = Join-Path $tinyStrataState 'desktop-launch.stdout.log'
$tinyStrataStderr = Join-Path $tinyStrataState 'desktop-launch.stderr.log'
function ConvertTo-TinyStrataWindowsArgument {
    param([string]$Value)
    # Quote for CreateProcess/CommandLineToArgvW, not for another shell.
    return '"' + [regex]::Replace([regex]::Replace($Value, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1') + '"'
}
try {
    $tinyStrataPython = Join-Path $tinyStrataWork 'runtime\.venv\Scripts\python.exe'
    $tinyStrataLauncher = Join-Path $tinyStrataSource 'ui\launch.py'
    if (-not (Test-Path -LiteralPath $tinyStrataPython -PathType Leaf) -or
        -not (Test-Path -LiteralPath $tinyStrataLauncher -PathType Leaf)) {
        throw 'TinyStrata files are missing. Run the UI installer again to repair the installation.'
    }
    $tinyStrataArguments = @('-B', $tinyStrataLauncher, '--source-dir', $tinyStrataSource, '--work-dir', $tinyStrataWork)
    if ($tinyStrataBackend -eq 'sycl') { $tinyStrataArguments += @('--backend', 'sycl') }
    $tinyStrataCommandLine = ($tinyStrataArguments | ForEach-Object { ConvertTo-TinyStrataWindowsArgument $_ }) -join ' '
    $tinyStrataProcess = Start-Process -FilePath $tinyStrataPython -ArgumentList $tinyStrataCommandLine `
        -WorkingDirectory $tinyStrataSource -WindowStyle Hidden -RedirectStandardOutput $tinyStrataStdout `
        -RedirectStandardError $tinyStrataStderr -Wait -PassThru
    if ($tinyStrataProcess.ExitCode -ne 0) { throw "TinyStrata launcher exited with code $($tinyStrataProcess.ExitCode)." }
} catch {
    ($_ | Out-String) | Add-Content -LiteralPath $tinyStrataStderr -Encoding UTF8
    try {
        Add-Type -AssemblyName System.Windows.Forms
        [void][System.Windows.Forms.MessageBox]::Show("TinyStrata could not start.`n`nSee: $tinyStrataStderr", 'TinyStrata', 'OK', 'Error')
    } catch { }
    exit 1
}
exit 0
'@
    # Windows PowerShell 5.1 needs the BOM to read Unicode installation paths.
    $temporary = $helperPath + '.' + [Guid]::NewGuid().ToString('N') + '.tmp'
    [IO.File]::WriteAllText($temporary, $helperText, (New-Object Text.UTF8Encoding($true)))
    Move-Item -LiteralPath $temporary -Destination $helperPath -Force
    Initialize-TinyStrataShellLink
    # Save a complete link before replacing our named shortcut. An interrupted
    # COM save must not truncate an existing working link or touch other files.
    $shortcutTemporary = Join-Path $DesktopDirectory ('.TinyStrata-' + [Guid]::NewGuid().ToString('N') + '.lnk')
    $target = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $arguments = '-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}"' -f $helperPath
    $description = if ($Backend -eq 'sycl') { 'Start TinyStrata for Intel and open the chat UI' } else { 'Start TinyStrata and open the chat UI' }
    $icon = Join-Path $source 'ui\web\terminal-logo.ico'
    $iconIndex = 0
    if (-not (Test-Path -LiteralPath $icon -PathType Leaf)) {
        $icon = Join-Path $env:WINDIR 'System32\shell32.dll'
        $iconIndex = 1
    }
    try {
        [TinyStrata.WindowsShellLink]::Save($shortcutTemporary, $target, $arguments, $source, $description, $icon, $iconIndex)
        if (-not (Test-Path -LiteralPath $shortcutTemporary -PathType Leaf)) {
            throw "Windows did not save the desktop shortcut in $DesktopDirectory."
        }
        Move-Item -LiteralPath $shortcutTemporary -Destination $shortcutPath -Force -ErrorAction Stop
    } finally {
        if (Test-Path -LiteralPath $shortcutTemporary -PathType Leaf) {
            Remove-Item -LiteralPath $shortcutTemporary -Force -ErrorAction SilentlyContinue
        }
    }
    if ($Backend -eq 'sycl') {
        $legacyPath = Join-Path $DesktopDirectory 'TinyStrata Intel (Experimental).lnk'
        $legacy = Get-Item -LiteralPath $legacyPath -Force -ErrorAction SilentlyContinue
        if ($legacy -and -not $legacy.PSIsContainer -and -not ($legacy.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            $oldShortcut = $null
            try { $oldShortcut = [TinyStrata.WindowsShellLink]::Read($legacyPath) } catch { }
            if ($oldShortcut -and $oldShortcut.TargetPath -eq $target -and $oldShortcut.Arguments -eq $arguments) {
                Remove-Item -LiteralPath $legacyPath -ErrorAction Continue
            }
        }
    }
    Write-Host "Desktop shortcut: $shortcutPath"
}

function Initialize-TinyStrataOptionalUI {
    param([string]$SourceRoot, [string]$WorkRoot, [int]$ApiPort,
          [int]$UiPort = 3000, [string]$Family = 'qwen36', [switch]$ConfigureOnly,
          [string]$Backend = 'auto', [string]$IntelProfile = 'b390-qwen36', [string]$Vision)
    $launcher = Join-Path $SourceRoot 'ui\launch.py'
    $python = Join-Path $WorkRoot 'runtime\.venv\Scripts\python.exe'
    $retryEntry = if ($Backend -eq 'sycl') { 'the TinyStrata Intel desktop shortcut, or ui\launch.py --backend sycl with this installation --work-dir' } else { Join-Path $SourceRoot 'run-ui.bat' }
    Initialize-TinyStrataUiSource -SourceRoot $SourceRoot -WorkRoot $WorkRoot
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "The UI needs the installed Python runtime: $python" }
    Initialize-TinyStrataUiDependencies -SourceRoot $SourceRoot -WorkRoot $WorkRoot -Python $python
    # The entry point belongs to installation, not to the first successful UI
    # start. Keep it available for NoStart and for recovery after a start error.
    try {
        if ($Backend -eq 'sycl') { Initialize-TinyStrataDesktopShortcut -SourceRoot $SourceRoot -WorkRoot $WorkRoot -Backend sycl -IntelProfile $IntelProfile }
        else { Initialize-TinyStrataDesktopShortcut -SourceRoot $SourceRoot -WorkRoot $WorkRoot }
    }
    catch {
        $shortcutFailure = "The desktop shortcut could not be created: $($_.Exception.Message) Start TinyStrata with $retryEntry."
        try {
            $shortcutLog = Join-Path $WorkRoot $(if ($Backend -eq 'sycl') { 'runtime\ui-sycl\shortcut-install.log' } else { 'runtime\ui\shortcut-install.log' })
            [IO.Directory]::CreateDirectory((Split-Path -Parent $shortcutLog)) | Out-Null
            [IO.File]::AppendAllText($shortcutLog, ([DateTime]::UtcNow.ToString('o') + ' ' + $shortcutFailure + [Environment]::NewLine), (New-Object Text.UTF8Encoding($false)))
            $shortcutFailure += " Details: $shortcutLog"
        } catch { }
        Write-Warning $shortcutFailure
    }
    $arguments = @('-B', $launcher, '--source-dir', $SourceRoot, '--work-dir', $WorkRoot,
                   '--api-port', [string]$ApiPort, '--port', [string]$UiPort, '--model-family', $Family)
    if ($Backend -eq 'sycl') { $arguments += @('--backend', 'sycl', '--intel-profile', $IntelProfile) }
    if ($Vision) { $arguments += @('--vision', $(if ($Family -eq 'lfm2') { 'no' } else { $Vision })) }
    if ($ConfigureOnly) { $arguments += '--configure-only' }
    else { $arguments += '--no-api-start' } # The installer already prepared the API, including intentional unloaded mode.
    try {
        & $python @arguments | ForEach-Object { Write-Host $_ }
        if ($LASTEXITCODE -ne 0) { throw "UI launcher exited with code $LASTEXITCODE." }
    } catch {
        $logs = Join-Path $WorkRoot $(if ($Backend -eq 'sycl') { 'runtime\ui-sycl' } else { 'runtime\ui' })
        $retryFailure = if ($Backend -eq 'sycl') { $retryEntry } else { 'the TinyStrata desktop shortcut or ' + $retryEntry }
        throw "The optional UI could not be prepared or started: $($_.Exception.Message) The API was not stopped. See $logs\launch.log and $logs\ui.stderr.log; retry with $retryFailure."
    }
    if ($ConfigureOnly) { Write-Host "UI prepared. Start it with $retryEntry." }
}

function Enter-TinyStrataInstallationGuard {
    param([string]$WorkRoot)
    [IO.Directory]::CreateDirectory($WorkRoot) | Out-Null
    $path = Join-Path ([IO.Path]::GetFullPath($WorkRoot)) '.tinystrata-installing.json'
    if ((Test-Path -LiteralPath $path) -and ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "The installer guard is linked and was left unchanged: $path"
    }
    $stream = $null
    try {
        # Readers may inspect the guard; a second writer cannot acquire it.
        # OpenOrCreate also lets a new installer repair an unlocked stale guard.
        $stream = [IO.File]::Open($path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::Read)
        $owner = [Diagnostics.Process]::GetCurrentProcess()
        $epoch = [DateTime]::SpecifyKind([DateTime]'1970-01-01', [DateTimeKind]::Utc)
        $token = [Guid]::NewGuid().ToString('D')
        $record = [ordered]@{ schema = 1; pid = $owner.Id; started_unix = ($owner.StartTime.ToUniversalTime() - $epoch).TotalSeconds; token = $token }
        $bytes = (New-Object Text.UTF8Encoding($false)).GetBytes(($record | ConvertTo-Json))
        $stream.SetLength(0)
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
        return [pscustomobject]@{ Path = $path; Stream = $stream; Token = $token }
    } catch {
        if ($stream) { $stream.Dispose() }
        throw "Cannot acquire the TinyStrata installer guard. Another installer may be preparing this installation, or the work directory is not writable: $path. $_"
    }
}

function Exit-TinyStrataInstallationGuard {
    param($Guard)
    if (-not $Guard) { return }
    $Guard.Stream.Dispose()
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        try {
            if (-not (Test-Path -LiteralPath $Guard.Path -PathType Leaf)) { return }
            $record = [IO.File]::ReadAllText($Guard.Path) | ConvertFrom-Json
            # A competing installer may acquire the unlocked file first. Never
            # remove its guard; FileShare.Read also prevents deletion while locked.
            if ($record.token -eq $Guard.Token) { [IO.File]::Delete($Guard.Path) }
            return
        } catch {
            if ($attempt -eq 4) { throw "The installer finished but could not remove its guard. Run the installer again to repair it: $($Guard.Path). $_" }
            # A concurrent read of the marker can briefly deny deletion on Windows.
            [Threading.Thread]::Sleep(20)
        }
    }
}

function ConvertTo-TinyStrataUpdateArgument {
    param([AllowEmptyString()][string]$Value)
    return '"' + [regex]::Replace([regex]::Replace($Value, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1') + '"'
}

function Invoke-TinyStrataUpdateServiceControl {
    param([ValidateSet('stop', 'restore')][string]$Operation,
          [string]$SourceRoot, [string]$WorkRoot, $Snapshot)
    $source = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
    $work = [IO.Path]::GetFullPath($WorkRoot).TrimEnd('\')
    $python = Join-Path $work 'runtime\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        $states = @()
        $runtime = Join-Path $work 'runtime'
        if (Test-Path -LiteralPath $runtime -PathType Container) {
            $states += @(Get-ChildItem -LiteralPath $runtime -Filter 'server-state*.json' -File)
            $uiState = Join-Path $runtime 'ui\ui-process.json'
            if (Test-Path -LiteralPath $uiState -PathType Leaf) { $states += Get-Item -LiteralPath $uiState }
            $intelUiState = Join-Path $runtime 'ui-sycl\ui-process.json'
            if (Test-Path -LiteralPath $intelUiState -PathType Leaf) { $states += Get-Item -LiteralPath $intelUiState }
        }
        foreach ($file in $states) {
            $record = [IO.File]::ReadAllText($file.FullName) | ConvertFrom-Json
            if ($record.pid -and (Get-Process -Id $record.pid -ErrorAction SilentlyContinue)) {
                throw 'Cannot safely inspect a running saved service without this installation private Python. No process was stopped.'
            }
        }
        if ($Operation -eq 'restore' -and ($Snapshot.Apis.Count -or $Snapshot.Uis.Count)) {
            throw 'The installation private Python is missing; previous services could not be restored.'
        }
        return [pscustomobject]@{ SourceRoot = $source; WorkRoot = $work; Api = $null; Apis = @(); Ui = $null; Uis = @(); Stopped = $false }
    }
    # The inspector is an immutable part of this already loaded installer.
    # It has no model imports and exchanges JSON through UTF-8 stdin/stdout.
    # Process handles, creation times, exact argv/cwd, private interpreter and
    # every listening PID are verified before any service is terminated.
    $code = @'
"""Embedded by the installer; no model imports and no process-name-only kills."""
import ctypes,datetime,hashlib,http.client,json,os,subprocess,sys,time
from pathlib import Path
from urllib.parse import quote
import psutil

class PendingServer(RuntimeError):pass
class BusyServer(RuntimeError):pass

PROFILES={'qwen3.6-35b-a3b':('qwen36','config.json','server-state.json'),
 'gemma-4-26b-a4b-it':('gemma4','config-gemma4.json','server-state-gemma4.json'),
 'lfm2.5-24b-a2b':('lfm2','config-lfm2.json','server-state-lfm2.json'),
 'clover-35b-a3b-preview':('clover','config-clover.json','server-state-clover.json'),
 'tiel-coder-35b-a3b':('tiel','config-tiel-coder.json','server-state-tiel-coder.json'),
 'inkling-2-mini':('inkling2','config-inkling2.json','server-state-inkling2.json'),
 'qwen4-35b-a3b':('qwen4','config-qwen4.json','server-state-qwen4.json')}
INTEL_PROFILES={model:(family,'config-sycl.json' if family=='qwen36' else filename[:-5]+'-sycl.json',
    'server-state-sycl.json' if family=='qwen36' else statename[:-5]+'-sycl.json')
    for model,(family,filename,statename) in PROFILES.items() if family != 'inkling2'}
def norm(p):return os.path.normcase(str(Path(p).resolve()))
def same(a,b):
    try:return os.path.samefile(a,b)
    except OSError:return False
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def stamp(value):return datetime.datetime.fromisoformat(str(value).replace('Z','+00:00')).timestamp()
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.update-'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)
def process(pid):
    try:return psutil.Process(int(pid))
    except (psutil.NoSuchProcess,ValueError,TypeError):return None
def listeners(port):
    return {x.pid for x in psutil.net_connections(kind='tcp') if x.status==psutil.CONN_LISTEN and x.laddr.port==port}
def request(port,path,config=None,method='GET'):
    headers={}
    # Identity checks happen before trusting the local listener. Never send
    # credentials to /health or /local-ui-health, including the UI process.
    if config and path not in ('/health','/local-ui-health'):
        key=os.environ.get('TINYSTRATA_API_KEY') or read(config).get('api_key')
        keys=key if isinstance(key,list) else str(key or '').split(',')
        first=next((str(k).strip() for k in keys if str(k).strip()),None)
        if first:headers['Authorization']='Bearer '+first.encode('utf-8').decode('latin-1')
    body=b'{}' if method=='POST' else None
    if body:headers['Content-Type']='application/json'
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=300 if method=='POST' else 5)
    try:
        c.request(method,path,body,headers);r=c.getresponse();data=json.loads(r.read(2**20))
        if r.status!=200:raise RuntimeError(f'HTTP {r.status} from local port {port} {path}')
        return data
    finally:c.close()
def meta(p):
    with p.oneshot():return {'pid':p.pid,'parent':p.ppid(),'started':p.create_time(),'command':p.cmdline(),
                            'cwd':p.cwd(),'executable':p.exe()}
def options(command,kind,source):
    if len(command)<3 or command[1]!='-B':raise RuntimeError('The saved interpreter command is not a managed launch')
    if kind=='api':
        if command[2:4]!=['-m','serve.server']:raise RuntimeError('The API command is not the managed server')
        rest=command[4:];allowed={'--engine','--config','--port','--host'}
    else:
        if norm(command[2])!=norm(source/'ui/server.py'):raise RuntimeError('The UI command belongs to another source directory')
        rest=command[3:];allowed={'--port','--api-port','--data-dir'}
    result={}
    i=0
    while i<len(rest):
        if kind=='api' and rest[i]=='--lazy' and '--lazy' not in result:
            result['--lazy']=True;i+=1;continue
        if i+1>=len(rest):raise RuntimeError('The saved server command has unexpected arguments')
        if rest[i] not in allowed or rest[i] in result:raise RuntimeError('The saved server command has unexpected options')
        result[rest[i]]=rest[i+1]
        i+=2
    return result
def verify_process(m,command,source,python):
    if not same_invocation(m['command'],command,python) or norm(m['cwd'])!=norm(source):raise RuntimeError('Server command or working directory changed; no process was stopped')
    if not any(same(m['executable'],p) for p in interpreter_images(python)):
        raise RuntimeError('The server interpreter image belongs to another installation')
def interpreter_images(python):
    # A Microsoft Store App Execution Alias is not the physical image reported
    # for its process. This inspector is itself launched by the verified private
    # venv, so its current OS image is an independent trusted identity too.
    return (python,getattr(sys,'_base_executable',sys.executable),psutil.Process(os.getpid()).exe())
def same_invocation(actual,expected,python):
    images=interpreter_images(python)
    return (isinstance(actual,list) and isinstance(expected,list) and len(actual)==len(expected) and
            len(actual)>1 and actual[1:]==expected[1:] and
            any(same(actual[0],p) for p in images) and any(same(expected[0],p) for p in images))
def connection_value(value,*,key=False):
    if value is None or value=='' or value==[]:return ()
    if key:
        values=value if isinstance(value,list) else str(value).split(',')
        return tuple(sorted(set(str(v).strip() for v in values)))
    return tuple(value) if isinstance(value,list) else (value,)
def host_environment(value):
    return {v.strip().lower().rstrip('.') for v in value.split(',') if v.strip()}
def verify_connection_settings(original,active,owner,requires_key=False):
    # Compare privately before any unload/stop. Never put connection values,
    # process environment contents or secret fingerprints into the snapshot.
    before,after=read(original),read(active)
    for field in ('api_key','allowed_hosts','cors_origins','trusted_origins'):
        if connection_value(before.get(field),key=field=='api_key')!=connection_value(after.get(field),key=field=='api_key'):
            raise RuntimeError('The running API uses different per-profile connection settings; services were left unchanged. Align those settings explicitly before updating.')
    try:
        environment=owner.environ()
        inherited={name:environment.get(name,'') for name in ('TINYSTRATA_API_KEY','STRATA_ALLOWED_HOSTS')}
        del environment
    except (psutil.Error,OSError):
        raise RuntimeError('The running API connection environment could not be verified; services were left unchanged') from None
    old_key=connection_value(inherited['TINYSTRATA_API_KEY'],key=True)
    new_key=connection_value(os.environ.get('TINYSTRATA_API_KEY',''),key=True)
    configured_key=connection_value(before.get('api_key'),key=True)
    # Older APIs could require a key supplied only by a different application.
    # Never stop a protected listener and bring it back without authentication.
    if requires_key and not (new_key or configured_key):
        raise RuntimeError('The running API requires authentication. Configure TINYSTRATA_API_KEY or api_key before updating. Services were left unchanged.')
    if (old_key or configured_key)!=(new_key or configured_key):
        raise RuntimeError('The running API uses different inherited connection settings; services were left unchanged. Use the same connection environment before updating.')
    configured_hosts={str(v).strip().lower().rstrip('.') for v in connection_value(before.get('allowed_hosts'))}
    if (configured_hosts|host_environment(inherited['STRATA_ALLOWED_HOSTS']))!=(configured_hosts|host_environment(os.environ.get('STRATA_ALLOWED_HOSTS',''))):
        raise RuntimeError('The running API uses different inherited connection settings; services were left unchanged. Use the same connection environment before updating.')
def collect(source,work):
    runtime=work/'runtime';python=runtime/'.venv/Scripts/python.exe';records=[]
    paths=[*runtime.glob('server-state*.json')]
    uistate=runtime/'ui/ui-process.json'
    if uistate.exists():paths.append(uistate)
    intel_uistate=runtime/'ui-sycl/ui-process.json'
    if intel_uistate.exists():paths.append(intel_uistate)
    for path in paths:
        state=read(path)
        if not isinstance(state,dict) or type(state.get('pid')) is not int:continue
        root=process(state['pid'])
        if root is None:continue
        m=meta(root)
        if 'started' not in state or abs(m['started']-stamp(state['started']))>.00001:
            raise RuntimeError(f'Saved process identity changed for {path.name}; it was left unchanged')
        kind='ui' if path in (uistate,intel_uistate) else 'api';command=m['command'];args=options(command,kind,source)
        verify_process(m,command,source,python)
        port=int(args.get('--port',0))
        if not 0<port<65536:raise RuntimeError('Invalid saved server port')
        if kind=='api':
            config=Path(state.get('config',''))
            if norm(state.get('source',''))!=norm(source) or int(state.get('port',0))!=port:
                raise RuntimeError('Saved API source or port does not match its running command')
            if norm(args.get('--config',''))!=norm(config) or norm(config.parent)!=norm(runtime/'.tinystrata') or not config.is_file():
                raise RuntimeError('The API configuration is outside this installation')
            if args.get('--engine')!='tinystrata':raise RuntimeError('The API uses a different engine')
        else:
            if not same_invocation(state.get('command'),command,python):raise RuntimeError('Saved UI command does not match its running process')
            config=None
            data=runtime/('ui-sycl' if path==intel_uistate else 'ui')
            if '--data-dir' in args and norm(args['--data-dir'])!=norm(data):
                raise RuntimeError('The UI history directory belongs to another installation')
        owners=listeners(port)
        if not owners:raise PendingServer(f'The recorded {kind} is still starting on port {port}; retry after it is ready')
        verified=[m]
        if kind=='ui' and state.get('launcher_pid')==m['parent']:
            wrapper=process(m['parent'])
            if wrapper is not None:
                wm=meta(wrapper)
                if wm['started']>m['started']:raise RuntimeError('The saved UI wrapper PID has been reused')
                verify_process(wm,command,source,python)
                verified.append(wm)
        for owner in owners:
            if owner==m['pid']:continue
            child=process(owner)
            if child is None:raise RuntimeError('The listener changed during inspection')
            cm=meta(child)
            if cm['parent']!=m['pid'] or cm['started']<m['started']:raise RuntimeError('A server port belongs to another process')
            verify_process(cm,command,source,python);verified.append(cm)
        health=request(port,'/local-ui-health' if kind=='ui' else '/health')
        if kind=='ui':
            if health.get('app')!='tinystrata-ui' or health.get('pid') not in owners or int(health.get('api_port',0))!=int(args.get('--api-port',0)):
                raise RuntimeError('The UI listener identity does not match this installation')
            for key,expected in (('source_dir',source),('data_dir',data)):
                if key in health and norm(health[key])!=norm(expected):raise RuntimeError('The UI serves another installation')
            item={'Kind':'ui','Backend':'sycl' if path==intel_uistate else 'auto','Port':port,'ApiPort':int(args['--api-port']),
                  'DataDir':str(data),'StatePath':str(path),'Processes':verified,'Command':command}
        else:
            if health.get('service') not in ('strata','tinystrata') or health.get('status')!='ok' or health.get('model') not in PROFILES:
                raise RuntimeError('The API is switching or does not identify a supported active model')
            intel=read(config).get('backend')=='sycl'
            if intel!=(health.get('backend')=='sycl'):raise RuntimeError('The API backend differs from its saved configuration')
            profiles=INTEL_PROFILES if intel else PROFILES
            if health['model'] not in profiles:raise RuntimeError('The API active model is not supported by its backend')
            model=health['model'];family,filename,statename=profiles[model]
            active=runtime/'.tinystrata'/filename
            if not active.is_file():raise RuntimeError('The active model profile is missing; the API was left running')
            if intel and (read(active).get('backend')!='sycl' or read(active).get('model_name')!=model or
                          read(active).get('intel_profile')!=health.get('intel_profile')):
                raise RuntimeError('The active Intel model/profile differs from its saved configuration')
            owner=process(next(iter(owners)))
            if owner is None:raise RuntimeError('The API listener changed during connection-setting inspection')
            verify_connection_settings(config,active,owner,health.get('api_key'))
            item={'Kind':'api','Family':family,'Backend':'sycl' if intel else read(config).get('backend','auto'),
                  'IntelProfile':health.get('intel_profile') if intel else None,'Port':port,'Host':args.get('--host') or read(config).get('host') or '127.0.0.1','Config':str(active),'Model':model,'Loaded':bool(health.get('loaded')),
                  'OriginalConfig':str(config),'StatePath':str(runtime/statename),'Processes':verified,'Command':command}
        if any(x['Kind']==kind and x['Port']==port for x in records):continue
        records.append(item)
    return records
def idle(item):
    if item['Kind']!='api':return
    status=request(item['Port'],'/status',item['OriginalConfig'])
    control=request(item['Port'],'/v1/model/switch',item['OriginalConfig'])
    library=request(item['Port'],'/v1/models',item['OriginalConfig'])
    if status.get('busy') or status.get('queued') or control.get('switching') or control.get('in_flight'):
        raise BusyServer(f"TinyStrata on port {item['Port']} is busy; no service was stopped")
    if control.get('downloading') or any(x.get('management',{}).get('delete_reason')=='downloading' for x in library.get('data',[])):
        raise BusyServer('A model download is running; no service was stopped')
    if 'downloading' not in control:
        # First upgrade: the already loaded legacy API has no installer gate
        # or aggregate download flag. Query every supported model's job, rather
        # than relying on the active model's "active" delete-lock reason.
        for row in library.get('data',[]):
            if row.get('id') in PROFILES:
                job=request(item['Port'],'/v1/model/download?model='+quote(row['id'],safe=''),item['OriginalConfig'])
                if job.get('state') in ('downloading','verifying','loading') or job.get('running'):
                    raise BusyServer('A model download is running; no service was stopped')
def drain(items,timeout=300):
    # The installation guard prevents new admissions. Existing generation,
    # switch and download jobs finish normally; no STOP/cancel request is sent.
    deadline=time.monotonic()+timeout
    while True:
        try:
            for item in items:idle(item)
            return
        except BusyServer:
            if time.monotonic()>=deadline:raise
            time.sleep(.25)
def hold(m):
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.TerminateProcess.argtypes=[ctypes.c_void_p,ctypes.c_uint];kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    handle=kernel.OpenProcess(0x1000|0x0001|0x100000,False,m['pid'])
    if not handle:raise RuntimeError('Cannot acquire a verified process handle; services were left unchanged')
    p=process(m['pid'])
    if p is None or meta(p)!=m:
        kernel.CloseHandle(handle);raise RuntimeError('Process identity changed during inspection')
    return kernel,handle
def active_children(p,known):
    console=Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/conhost.exe'
    result=[]
    for child in p.children(recursive=True):
        if child.pid in known:continue
        # CREATE_NEW_PROCESS_GROUP may add Windows' own console host. It exits
        # with its verified parent; it is never a process-name kill target.
        if child.ppid() in known and same(child.exe(),console):continue
        result.append(child)
    return result
def stop(source,work):
    items=collect(source,work);apis=[x for x in items if x['Kind']=='api'];uis=[x for x in items if x['Kind']=='ui']
    selected=next((a for u in uis for a in apis if a['Port']==u['ApiPort']),apis[0] if apis else None)
    snapshot={'SourceRoot':str(source),'WorkRoot':str(work),'Api':selected,'Apis':apis,'Ui':uis[0] if uis else None,'Uis':uis,'Stopped':False}
    handles=[];stopping=False
    try:
        drain(items)
        # A switch admitted before the guard may have changed the active model.
        items=collect(source,work);apis=[x for x in items if x['Kind']=='api'];uis=[x for x in items if x['Kind']=='ui']
        selected=next((a for u in uis for a in apis if a['Port']==u['ApiPort']),apis[0] if apis else None)
        snapshot.update(Api=selected,Apis=apis,Ui=uis[0] if uis else None,Uis=uis)
        for item in items:
            idle(item)
            for m in item['Processes']:handles.append((item,m,*hold(m)))
        known={m['pid'] for item in items for m in item['Processes']}
        for item in uis:
            for m in item['Processes']:
                p=process(m['pid'])
                if p is not None and active_children(p,known):
                    raise RuntimeError('The UI has active tool/search child processes; no service was stopped')
        for item in apis:
            idle(item)
            if item.get('Loaded') is False:
                # A bootstrap/lazy API can have no native engine at all, so
                # /unload may be unsupported. Images advertised by /health
                # describe capability, not a resident encoder. Only skip the
                # request when no native/Vision/unknown child is still alive.
                resident=False
                for m in item['Processes']:
                    p=process(m['pid'])
                    if p is not None and active_children(p,known):resident=True;break
                if not resident:continue
            result=request(item['Port'],'/unload',item['OriginalConfig'],'POST')
            if result.get('status') not in ('unloaded','not loaded'):raise RuntimeError('The model did not unload safely; services were left running')
        # Unload has joined native workers. Never kill an unverified model or
        # arbitrary descendant merely because it shares a process name.
        for item in apis:
            idle(item)
            for m in item['Processes']:
                p=process(m['pid'])
                extra=[(c.pid,c.name()) for c in active_children(p,known)] if p is not None else []
                if extra:
                    raise RuntimeError(f'The API still has active child processes {extra}; no API was terminated')
        stopping=True
        for item,m,kernel,handle in reversed(handles):
            if kernel.WaitForSingleObject(handle,0)==0:continue
            p=process(m['pid'])
            try:observed=meta(p) if p is not None else None
            except psutil.NoSuchProcess:
                # A venv redirector exits naturally as soon as its verified
                # listening child has ended. Its held original handle proves
                # this is completion, rather than a reused PID.
                if kernel.WaitForSingleObject(handle,100)==0:continue
                raise
            if observed!=m:
                if kernel.WaitForSingleObject(handle,0)==0:continue
                raise RuntimeError('Server identity changed before stopping')
            # The verified redirector can exit after the identity check but before
            # TerminateProcess. Only the original held handle confirms its exit.
            terminated=kernel.TerminateProcess(handle,0)
            error=ctypes.get_last_error() if not terminated else 0
            wait=kernel.WaitForSingleObject(handle,5000)
            if wait!=0:
                raise RuntimeError(f"A verified server did not stop ({item['Kind']} port {item['Port']}, PID {m['pid']}, termination error {error}, wait result {wait})")
        snapshot['Stopped']=True
        return snapshot
    except BaseException as error:
        error.snapshot=snapshot
        raise
    finally:
        for _,_,kernel,handle in handles:kernel.CloseHandle(handle)
def revision(source):
    # The stdlib-only launcher owns the receipt's file list. Import it under a
    # private name without executing main; no API/UI/server/model is created.
    # Duplicating its list here missed calculator.py and web_page.py, falsely
    # rejecting a newly restored UI as stale after a safe update rollback.
    import importlib.util
    spec=importlib.util.spec_from_file_location('_tinystrata_update_ui_revision',source/'ui/launch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.backend_revision(source)
def resume(source,work,snapshot,api_source_fingerprint=None):
    if norm(snapshot.get('SourceRoot',''))!=norm(source) or norm(snapshot.get('WorkRoot',''))!=norm(work):
        raise RuntimeError('The saved service snapshot belongs to a different installation')
    python=work/'runtime/.venv/Scripts/python.exe';results=[]
    for item in [*snapshot.get('Apis',[]),*snapshot.get('Uis',[])]:
        kind=item['Kind'];port=item['Port'];owners=listeners(port)
        if owners:
            # A normal successful installer may already have restarted it. A
            # changed/foreign current listener is never killed or overwritten.
            current=next((x for x in collect(source,work) if x['Kind']==kind and x['Port']==port),None)
            if current is None:raise RuntimeError(f'Port {port} is now owned by another service; it was left unchanged')
            if kind=='api' and current['Model']==item['Model'] and item['Loaded'] and not current['Loaded']:
                idle(current)
                result=request(port,'/load',current['OriginalConfig'],'POST')
                if result.get('status') not in ('loaded','already loaded'):raise RuntimeError('The previously loaded model could not be restored')
            results.append({'kind':kind,'port':port,'reused':True,'model':current.get('Model')});continue
        if kind=='api':
            config=Path(item['Config'])
            if not config.is_file():raise RuntimeError('The saved active API profile is missing; no replacement model was selected')
            command=[str(python),'-B','-m','serve.server','--engine','tinystrata','--config',str(config),'--port',str(port),'--host',item.get('Host','127.0.0.1')]
            if not item['Loaded']:command.append('--lazy')
        else:command=[str(python),'-B',str(source/'ui/server.py'),'--port',str(port),'--api-port',str(item['ApiPort']),'--data-dir',item.get('DataDir',str(work/'runtime/ui'))]
        logs=Path(item.get('DataDir',str(work/'runtime/ui'))) if kind=='ui' else work/'runtime';logs.mkdir(parents=True,exist_ok=True)
        with (logs/(kind+'.stdout.log')).open('ab') as out,(logs/(kind+'.stderr.log')).open('ab') as err:
            p=subprocess.Popen(command,cwd=source,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'},creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        created=psutil.Process(p.pid).create_time()
        state={'pid':p.pid,'started':datetime.datetime.fromtimestamp(created,datetime.timezone.utc).isoformat().replace('+00:00','Z')}
        state.update({'config':item['Config'],'source':str(source),'port':port,'api_source_fingerprint':api_source_fingerprint}
                     if kind=='api' else {'command':command})
        atomic(item['StatePath'],state)
        deadline=time.monotonic()+(180 if kind=='api' else 20)
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError(f'The restored {kind} exited with code {p.returncode}; inspect {logs}')
            try:
                current=next((x for x in collect(source,work) if x['Kind']==kind and x['Port']==port),None)
                if current:
                    if kind=='api' and current['Model']!=item['Model']:raise RuntimeError('The restored API selected a different model')
                    if kind=='ui' and request(port,'/local-ui-health').get('backend_revision')!=revision(source):raise RuntimeError('The restored UI loaded a stale backend')
                    break
            except (ConnectionError,OSError,http.client.HTTPException,PendingServer):pass
            time.sleep(.2)
        else:raise RuntimeError(f'The restored {kind} did not become ready; inspect {logs}')
        # Restore a previously loaded model only; never initiate a download.
        if kind=='api' and item['Loaded'] and not current.get('Loaded'):
            result=request(port,'/load',item['Config'],'POST')
            if result.get('status') not in ('loaded','already loaded'):raise RuntimeError('The previously loaded model could not be restored')
        results.append({'kind':kind,'port':port,'reused':False,'model':item.get('Model')})
    return results
def main():
    req=json.load(sys.stdin);source=Path(req['SourceRoot']).resolve();work=Path(req['WorkRoot']).resolve()
    if source==work or source in work.parents:raise RuntimeError('The work directory must remain outside the source')
    if norm(sys.prefix)!=norm(work/'runtime/.venv'):raise RuntimeError('Service inspection requires this installation private Python')
    marker=work/'.tinystrata-installing.json'
    if req['Operation']=='stop':
        guard=read(marker);owner=process(guard.get('pid'));ancestors={p.pid for p in psutil.Process().parents()}
        if (guard.get('schema')!=1 or owner is None or owner.pid not in ancestors or
            abs(owner.create_time()-float(guard.get('started_unix',0)))>.01):
            raise RuntimeError('Acquire this installer installation guard before stopping services')
    elif marker.exists():raise RuntimeError('Release the installation guard before restoring services')
    try:
        result=stop(source,work) if req['Operation']=='stop' else resume(source,work,req['Snapshot'],req.get('ApiSourceFingerprint'))
        print(json.dumps({'ok':True,'result':result},ensure_ascii=True))
    except Exception as error:
        print(json.dumps({'ok':False,'error':str(error),'snapshot':getattr(error,'snapshot',None)},ensure_ascii=True))
        return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
'@
    $apiSourceFingerprint = if ($Operation -eq 'restore' -and $Snapshot.Apis) { Get-TinyStrataApiSourceFingerprint -SourceRoot $source }
    $request = @{ Operation = $Operation; SourceRoot = $source; WorkRoot = $work; Snapshot = $Snapshot; ApiSourceFingerprint = $apiSourceFingerprint } | ConvertTo-Json -Depth 30 -Compress
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.FileName = $python
    $start.Arguments = (@('-I', '-X', 'utf8', '-B', '-c', $code) | ForEach-Object { ConvertTo-TinyStrataUpdateArgument ([string]$_) }) -join ' '
    $start.WorkingDirectory = $source
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = New-Object Text.UTF8Encoding($false)
    $start.StandardErrorEncoding = New-Object Text.UTF8Encoding($false)
    $start.EnvironmentVariables.Remove('STRATA_API_KEY')
    $start.EnvironmentVariables['PYTHONUTF8'] = '1'
    $start.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
    $child = New-Object Diagnostics.Process
    $child.StartInfo = $start
    try {
        if (-not $child.Start()) { throw 'The service inspector did not start.' }
        $stdout = $child.StandardOutput.ReadToEndAsync()
        $stderr = $child.StandardError.ReadToEndAsync()
        $bytes = (New-Object Text.UTF8Encoding($false)).GetBytes($request)
        $child.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
        $child.StandardInput.Close()
        $child.WaitForExit()
        $text = $stdout.GetAwaiter().GetResult()
        $errorText = $stderr.GetAwaiter().GetResult()
        if (-not $text.Trim()) { throw "The service inspector exited with code $($child.ExitCode) before returning JSON. $errorText" }
        try { $result = ConvertFrom-Json -InputObject $text }
        catch { throw "The service inspector could not return its result. $errorText" }
        if ($child.ExitCode -ne 0 -or -not $result.ok) {
            $failure = New-Object InvalidOperationException ([string]$result.error)
            if ($result.snapshot) { $failure.Data['TinyStrataServices'] = $result.snapshot }
            throw $failure
        }
        return $result.result
    } finally { $child.Dispose() }
}

function Stop-TinyStrataOwnedServicesForUpdate {
    param([string]$SourceRoot, [string]$WorkRoot)
    # Caller acquires the installation guard before this call. New APIs reject
    # new work under that guard; legacy APIs receive two idle checks + unload.
    return Invoke-TinyStrataUpdateServiceControl -Operation stop -SourceRoot $SourceRoot -WorkRoot $WorkRoot
}

function Restore-TinyStrataOwnedServicesAfterUpdate {
    param($Snapshot, [string]$SourceRoot, [string]$WorkRoot, [switch]$NoBrowser)
    if (-not $Snapshot) { return }
    # Call only after restoring/committing sources and releasing the guard.
    # Existing newly started owned listeners are reused. Settings, histories,
    # model files and API keys are never copied back from an old snapshot.
    $restored = @(Invoke-TinyStrataUpdateServiceControl -Operation restore -SourceRoot $SourceRoot -WorkRoot $WorkRoot -Snapshot $Snapshot)
    foreach ($service in $restored) {
        if ($service.kind) { Write-Host ("Restored {0} on port {1}." -f $service.kind, $service.port) }
    }
}

function Assert-TinyStrataInstallationIdle {
    param([string]$SourceRoot, [string]$WorkRoot)
    $source = [IO.Path]::GetFullPath($SourceRoot).TrimEnd('\')
    $work = [IO.Path]::GetFullPath($WorkRoot).TrimEnd('\')
    foreach ($process in @(Get-CimInstance Win32_Process -ErrorAction Stop)) {
        $command = [string]$process.CommandLine
        $path = [string]$process.ExecutablePath
        $native = $process.Name -like 'tinystrata*.exe' -and
                  ($path.StartsWith($work + '\', [StringComparison]::OrdinalIgnoreCase) -or
                   $path.StartsWith($source + '\', [StringComparison]::OrdinalIgnoreCase) -or
                   $command.IndexOf($work, [StringComparison]::OrdinalIgnoreCase) -ge 0)
        $python = $process.Name -like 'python*.exe' -and
                  ($command -match 'serve\.server|ui[\\/]launch\.py|ui[\\/]server\.py|\bui\.server\b') -and
                  ($command.IndexOf($source, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                   $command.IndexOf($work, [StringComparison]::OrdinalIgnoreCase) -ge 0)
        if ($native -or $python) { throw "Stop TinyStrata's API, UI and model processes for this installation before preparing an update or runtime (PID $($process.ProcessId))." }
    }
}

function Backup-TinyStrataUpdateSettings {
    param([string]$WorkRoot)
    # Only small installer-owned settings participate in rollback. Never copy
    # model files, databases, keys in other files, or mutable chat history.
    $paths = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($backend in @('auto','sycl')) {
        foreach ($name in @('qwen36','tiel','gemma4','lfm2','clover','qwen4')) {
            $family = Get-TinyStrataModelFamily -Name $name -Backend $backend
            $path = Join-Path (Join-Path $WorkRoot 'runtime\.tinystrata') $family.ConfigFile
            [void]$paths.Add($path); [void]$paths.Add($path + '.bak')
        }
    }
    foreach ($relative in @('runtime\.tinystrata\config-qwen36.json','runtime\.tinystrata\config-qwen36.json.bak',
                            'runtime\.tinystrata\config-inkling2.json','runtime\.tinystrata\config-inkling2.json.bak',
                            'runtime\.tinystrata\config-qwen4.json','runtime\.tinystrata\config-qwen4.json.bak',
                            'runtime\ui\settings.json','runtime\ui-sycl\settings.json')) { [void]$paths.Add((Join-Path $WorkRoot $relative)) }
    foreach ($path in $paths) {
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Cannot snapshot linked installation settings.' }
            [pscustomobject]@{ Path=$path; Bytes=[IO.File]::ReadAllBytes($path) }
        } else { [pscustomobject]@{ Path=$path; Bytes=$null } }
    }
}

function Restore-TinyStrataUpdateSettings {
    param($Snapshot)
    foreach ($entry in $Snapshot) {
        $path = [string]$entry.Path
        if (Test-Path -LiteralPath $path) {
            if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Cannot restore linked installation settings.' }
        }
        if ($null -eq $entry.Bytes) { if (Test-Path -LiteralPath $path -PathType Leaf) { [IO.File]::Delete($path) }; continue }
        $temporary = $path + '.restore-' + [Guid]::NewGuid().ToString('N')
        try {
            [IO.Directory]::CreateDirectory((Split-Path -Parent $path)) | Out-Null
            [IO.File]::WriteAllBytes($temporary, [byte[]]$entry.Bytes)
            if (Test-Path -LiteralPath $path -PathType Leaf) { [IO.File]::Replace($temporary, $path, [NullString]::Value) }
            else { [IO.File]::Move($temporary, $path) }
        } finally { if (Test-Path -LiteralPath $temporary -PathType Leaf) { [IO.File]::Delete($temporary) } }
    }
}

function New-TinyStrataNativeGeneration {
    param([string]$WorkRoot, [string]$Backend, [string]$FromDirectory, [string]$SourceRoot)
    $root = [IO.Path]::GetFullPath((Join-Path $WorkRoot 'native'))
    $generation = Join-Path $root ($Backend + '-' + [Guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($generation) | Out-Null
    if ($FromDirectory) {
        # Copy only application binaries and their app-local CRT, never build
        # caches or old SDK runtime DLLs/manifest. The selected SDK supplies those.
        foreach ($file in @(Get-ChildItem -LiteralPath $FromDirectory -File)) {
            if ($file.Name -match '^(tinystrata(?:-[a-z0-9]+)?\.exe|strata[^\\/]*\.dll|(?:msvcp140[^\\/]*|vcruntime140[^\\/]*|vcomp140|concrt140|vccorlib140)\.dll)$') {
                Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $generation $file.Name) -ErrorAction Stop
            }
        }
        if (Test-Path -LiteralPath (Join-Path $generation 'tinystrata-qwen4.exe') -PathType Leaf) {
            $plan = Get-Content -LiteralPath (Join-Path $SourceRoot "cmake\windows-api-$Backend.json") -Raw | ConvertFrom-Json
            $tools = Join-Path $generation 'qwen4-tools'
            [IO.Directory]::CreateDirectory($tools) | Out-Null
            foreach ($name in $plan.qwen4_tools) {
                Copy-Item -LiteralPath (Join-Path $FromDirectory "qwen4-tools\$name") -Destination $tools -ErrorAction Stop
            }
        }
    }
    return $generation
}

function Remove-TinyStrataNativeGeneration {
    param([string]$WorkRoot, [string]$Directory)
    if (-not $Directory -or -not (Test-Path -LiteralPath $Directory)) { return }
    $root = [IO.Path]::GetFullPath((Join-Path $WorkRoot 'native')).TrimEnd('\') + '\'
    $target = [IO.Path]::GetFullPath($Directory)
    if (-not $target.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid unpublished native generation directory.' }
    Remove-Item -LiteralPath $target -Recurse -Force
}

function Test-TinyStrataIntelRuntimeCurrent {
    param($Configuration, [string]$WorkRoot, $Artifact)
    # A source revision and an installed immutable runtime have separate lives.
    # Reuse only the current pinned package, not merely a valid older inventory.
    # The caller resolves Artifact through the validated model/profile catalog.
    if (-not $Configuration -or $Configuration.backend -ne 'sycl' -or -not $Configuration.exe -or
        $Configuration.intel_profile -ne $Artifact.profile) { return $false }
    try {
        $exe = [IO.Path]::GetFullPath([string]$Configuration.exe)
        $directory = Split-Path -Parent $exe
        $native = [IO.Path]::GetFullPath((Join-Path $WorkRoot 'native')).TrimEnd('\')
        if (-not [string]::Equals((Split-Path -Parent $directory), $native, [StringComparison]::OrdinalIgnoreCase) -or
            (Split-Path -Leaf $directory) -notmatch '^sycl-[a-f0-9]{32}$' -or
            (Split-Path -Leaf $exe) -ne 'tinystrata-intel.exe') { return $false }
        $plan = Get-TinyStrataIntelStagePlan -StageDirectory $directory
        $entry = @($plan.Files | Where-Object { $_.RelativePath -eq 'tinystrata-intel.exe' })
        if ($Configuration.vision_mode -eq 'gpu') {
            $encoder = Join-Path $directory 'tinystrata-vision.exe'
            if ($Configuration.vision_exe -ne $encoder -or -not (Test-Path -LiteralPath $encoder -PathType Leaf) -or
                ($Configuration.vision -and ($Configuration.vision.exe -ne $encoder -or $Configuration.vision.gpu -ne $true))) { return $false }
        }
        return $entry.Count -eq 1 -and $entry[0].Sha256 -eq $Artifact.executable_sha256 -and
               $plan.Manifest.ImportedFromManifestSha256 -eq $Artifact.manifest_sha256
    } catch {
        # Missing/corrupt saved generations take the existing verified import
        # transaction. Their files and the saved configuration are not changed
        # unless the replacement has passed all preparation checks.
        return $false
    }
}

function Assert-TinyStrataIntelManagedDeviceSelection {
    param($Configuration)
    if (-not $Configuration) { return }
    # The managed catalog/probe currently certifies enumerated device0 only.
    # Preserve custom profiles, but never certify a different native selection
    # using device0's identity. A future multi-device selector needs its own gate.
    if ($null -ne $Configuration.gpu -and [string]$Configuration.gpu -ne '0') {
        throw 'The managed Intel installer validates device0 only; the existing custom GPU selection was left unchanged.'
    }
    $nativeArguments = @($Configuration.args)
    for ($index=0; $index -lt $nativeArguments.Count; $index++) {
        if ($nativeArguments[$index] -eq '--device' -and ($index+1 -ge $nativeArguments.Count -or [string]$nativeArguments[$index+1] -ne '0')) {
            throw 'The managed Intel installer validates device0 only; the existing native --device selection was left unchanged.'
        }
    }
}

function Assert-TinyStrataIntelCapabilities {
    param([string]$Python, [string]$SourceRoot, [string]$Executable,
          [string[]]$DllDirectories, [string]$ExpectedSha256,
          [string]$Profile = 'b390-qwen36', [bool]$AllowLegacy = $false,
          [string]$CatalogPath, [string]$ExpectedAotTarget, [string]$Model = 'qwen3.6-35b-a3b', [bool]$RequireImages = $false)
    if ($ExpectedSha256 -notmatch '^[a-fA-F0-9]{64}$') { throw 'Intel runtime executable SHA256 evidence is missing.' }
    # Explicit preparation-layer probe only. The pure stage importer never
    # executes a binary. Native --capabilities exits before device/model setup;
    # its report proves compiled paths, not hardware/quality approval.
    $code = @'
import json, subprocess, sys
sys.path.insert(0, sys.argv[1])
from serve.intel_capabilities import capability_environment, probe_capabilities, validate_capabilities
try:
    cfg = {"backend": "sycl", "cwd": sys.argv[1], "exe": sys.argv[2], "lib_dirs": sys.argv[8:]}
    observed = probe_capabilities(cfg, expected_sha256=sys.argv[4])
    paths = ("scalar",) if sys.argv[3] == "generic" else ("scalar", "dp4a", "int8_xmx")
    required = {path: [18] for path in paths} if sys.argv[6] == "tiel-coder-35b-a3b" else None
    validate_capabilities(observed.report, model=sys.argv[6], profile=sys.argv[3], allow_legacy=sys.argv[5] == "true", required_types=required,
                          require_images=sys.argv[7] == "true")
    device = None
    if not observed.legacy:
        native = subprocess.run([cfg["exe"], "--device-info", "--device", "0"], env=capability_environment(cfg), cwd=str(__import__('pathlib').Path(cfg['exe']).parent),
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="strict", timeout=10,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if native.returncode != 0 or len(native.stdout) > 65536:
            raise ValueError("Intel selected-device inspection failed; install a compatible graphics driver/runtime")
        device = json.loads(native.stdout)
        # Rehash after both native metadata commands, even when the capability
        # result itself is cached. A replaced binary cannot certify a device.
        observed = probe_capabilities(cfg, expected_sha256=sys.argv[4])
    print(json.dumps({"validated": True, "sha256": observed.sha256, "legacy": observed.legacy,
                      "capabilities_schema": observed.report.get("capabilities_schema"),
                      "aot_target": observed.report.get("build", {}).get("aot_target"), "device": device,
                      "model": sys.argv[6], "profile": sys.argv[3], "images_required": sys.argv[7] == "true"}))
except Exception as error:
    print(json.dumps({"validated": False, "error": str(error)}))
    raise SystemExit(1)
'@
    $legacy = if ($AllowLegacy -and -not $RequireImages -and $Model -eq 'qwen3.6-35b-a3b') { 'true' } else { 'false' }
    $images = if ($RequireImages) { 'true' } else { 'false' }
    $arguments = @('-I', '-B', '-', $SourceRoot, $Executable, $Profile, $ExpectedSha256.ToLowerInvariant(), $legacy, $Model, $images) + @($DllDirectories)
    $lines = @($code | & $Python @arguments)
    if ($LASTEXITCODE -ne 0) { throw ('Intel runtime/model/profile capability validation failed before configuration: ' + (($lines -join ' ') | Select-Object -First 1)) }
    try { $observed = ($lines -join "`n") | ConvertFrom-Json }
    catch { throw 'Intel capability validation did not return a valid result.' }
    if ($observed.validated -ne $true -or $observed.sha256 -ne $ExpectedSha256 -or $observed.model -ne $Model -or $observed.profile -ne $Profile -or
        ((-not $AllowLegacy -or $RequireImages) -and ($observed.legacy -ne $false -or $observed.capabilities_schema -ne 1)) -or
        ($RequireImages -and $observed.images_required -ne $true) -or
        (Get-FileHash -LiteralPath $Executable -Algorithm SHA256).Hash -ne $ExpectedSha256) {
        throw 'Intel capability validation was not bound to the verified executable/model/profile.'
    }
    if (-not $observed.legacy) {
        if ($ExpectedAotTarget -and $observed.aot_target -ne $ExpectedAotTarget) { throw 'Intel compiled AOT target differs from the pinned runtime package.' }
        $null = Assert-TinyStrataIntelDevice -Report $observed.device -CatalogPath $CatalogPath -Profile $Profile -AotTarget $observed.aot_target
    }
    return $observed
}

function Invoke-TinyStrataInstaller {
    param([string]$SourceDirectory, [string]$WorkingDirectory, [int]$ApiPort,
          [bool]$DoNotStart, [bool]$DoNotDownload = $true, [bool]$InspectOnly, [bool]$BuildAgain, [bool]$RefreshSource,
          [string]$Family = 'qwen36', [string]$Backend = 'auto', [string]$HipDirectory, [string]$HipArchitectures,
          [bool]$IncludeUI = $false, [int]$UiPort = 3000, [string]$Revision, [bool]$FamilyExplicit = $false,
          [bool]$UiPortExplicit = $false, [string]$IntelRuntimeDirectory,
          [string]$IntelProfile = 'b390-qwen36', [bool]$SelectBackend = $false, [bool]$IntelProfileExplicit = $false,
          [string]$Vision)
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitProcess) { throw 'Run this installer in 64-bit Windows PowerShell or PowerShell.' }
    $sourceRoot = [IO.Path]::GetFullPath($SourceDirectory).TrimEnd('\')
    $sourceReady = Test-TinyStrataSource -Directory $sourceRoot
    $archiveInstall = $sourceReady -and -not (Test-Path -LiteralPath (Join-Path $sourceRoot '.git')) -and
                      -not ((Get-Item -LiteralPath $sourceRoot -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)
    if ($Revision -and $archiveInstall) { $RefreshSource = $true }
    if ($RefreshSource -and $Revision -and (Test-TinyStrataSourceRevision -Directory $sourceRoot -Revision $Revision)) { $RefreshSource = $false }
    if ($IncludeUI) { $DoNotDownload = $true }
    $intelOfflineStage = [bool]$IntelRuntimeDirectory
    if (-not $sourceReady) { Assert-TinyStrataSourceDestination -Directory $sourceRoot }
    if (-not $WorkingDirectory) { $WorkingDirectory = $sourceRoot + '-work' }
    $workRoot = [IO.Path]::GetFullPath($WorkingDirectory).TrimEnd('\')
    if ($workRoot -eq $sourceRoot -or $workRoot.StartsWith($sourceRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'WorkDir must be outside the source directory.' }
    $runtimeRoot = Join-Path $workRoot 'runtime'
    if ($SelectBackend) { $Backend = Select-TinyStrataBackend -Requested $Backend -Interactive $true }
    if ($IntelRuntimeDirectory -and $Backend -notin @('auto','sycl')) { throw '-IntelRuntimeDirectory requires an Intel backend selection.' }
    if ($IntelProfile -notin @('generic','b390-qwen36','b390-tiel-coder','b390-gemma4','b390-lfm25','b390-clover','b390-qwen4')) { throw 'Unknown Intel profile.' }
    $portAutomatic = $ApiPort -eq 0
    $familyExplicitHere = if ($PSBoundParameters.ContainsKey('FamilyExplicit')) { $FamilyExplicit } else { $PSBoundParameters.ContainsKey('Family') }
    $selectedFamily = if ($Backend -eq 'sycl') { Get-TinyStrataModelFamily -Name $Family -Backend sycl } else { Get-TinyStrataModelFamily -Name $Family }
    $configPath = Join-Path (Join-Path $runtimeRoot '.tinystrata') $selectedFamily.ConfigFile
    $statePath = Join-Path $runtimeRoot $selectedFamily.StateFile
    $cfg = Get-TinyStrataConfig -Path $configPath
    $selectedBackend = Get-TinyStrataBackend -Requested $Backend -Configuration $cfg
    if ($Vision -and $Vision -notin @('gpu','cpu','no')) { throw 'Vision must be gpu, cpu or no.' }
    if ($IntelRuntimeDirectory -and $selectedBackend -ne 'sycl') { throw '-IntelRuntimeDirectory requires an Intel backend selection; use -Backend sycl explicitly.' }
    $uiSelection = @{}
    if ($Vision) { $uiSelection.Vision = $Vision }
    if ($selectedBackend -eq 'sycl') {
        $intelSettings = Join-Path $runtimeRoot 'ui-sycl\settings.json'
        $settings = $null
        if ($IncludeUI -and (Test-Path -LiteralPath $intelSettings -PathType Leaf)) {
            try { $settings = Get-Content -LiteralPath $intelSettings -Raw -Encoding UTF8 | ConvertFrom-Json } catch { }
        }
        $familyHint = if ($familyExplicitHere) { $Family } elseif ($settings -and $settings.model_family -in @('qwen36','qwen3.6','tiel','tiel-coder','gemma4','gemma-4','lfm2','lfm2.5','clover','qwen4')) { $settings.model_family } else { 'qwen36' }
        $selectedFamily = Get-TinyStrataModelFamily -Name $familyHint -Backend sycl
        $profileExplicitHere = if ($PSBoundParameters.ContainsKey('IntelProfileExplicit')) { $IntelProfileExplicit } else { $PSBoundParameters.ContainsKey('IntelProfile') }
        $intelRuntimeSelection = Get-TinyStrataIntelRuntimeSelection -Model $selectedFamily.Model -RequestedProfile $(if ($profileExplicitHere) {$IntelProfile} else {''})
        $IntelProfile = $intelRuntimeSelection.Profile
        $configPath = Join-Path (Join-Path $runtimeRoot '.tinystrata') $selectedFamily.ConfigFile
        $statePath = Join-Path $runtimeRoot $selectedFamily.StateFile
        $cfg = Get-TinyStrataConfig -Path $configPath
        Assert-TinyStrataIntelManagedDeviceSelection -Configuration $cfg
        $uiSelection.Backend = 'sycl'; $uiSelection.IntelProfile = $IntelProfile
        if (-not $UiPortExplicit) {
            $UiPort = 3005
            if ($settings -and $settings.port -ge 1 -and $settings.port -le 65535) { $UiPort = [int]$settings.port }
        }
    }
    if ($selectedBackend -eq 'sycl' -and $selectedFamily.Arch -ne 'lfm2moe' -and $Vision -eq 'cpu') { throw 'Intel images require -Vision gpu or -Vision no.' }
    $selectedVision = if ($selectedFamily.Arch -eq 'lfm2moe') { 'no' } elseif ($Vision) { $Vision }
        elseif ($cfg -and $cfg.vision_mode -in @('gpu','no')) { $cfg.vision_mode }
        elseif ($selectedBackend -eq 'sycl' -and $selectedFamily.Name -eq 'qwen4') { 'gpu' } else { 'no' }
    if ($ApiPort -eq 0) { $ApiPort = if ($cfg -and $cfg.port) { [int]$cfg.port } else { $selectedFamily.Port } }
    if ($ApiPort -lt 1 -or $ApiPort -gt 65535) { throw 'Port must be between 1 and 65535.' }
    if ($IncludeUI -and ($UiPort -lt 1 -or $UiPort -gt 65535 -or $UiPort -eq $ApiPort)) {
        throw 'UiPort must be between 1 and 65535 and different from the API port.'
    }
    $baseUrl = "http://127.0.0.1:$ApiPort"
    if ($InspectOnly) {
        Write-Host "Source:  $sourceRoot"
        Write-Host "Work:    $workRoot"
        Write-Host "Config:  $configPath"
        Write-Host "API:     $baseUrl/v1"
        if ($IncludeUI) { Write-Host "UI:      http://127.0.0.1:$UiPort" }
        if (-not $sourceReady -or $RefreshSource) { Write-Host 'First download TinyStrata sources from GitHub (no git installation required).' }
        Write-Host "Backend: $selectedBackend"
        if ($selectedBackend -eq 'sycl') {
            Write-Host "Intel $($selectedFamily.Model), vision=$selectedVision; requested profile $IntelProfile is not a hardware approval."
            Write-Host 'Use the pinned published runtime package, or an offline -IntelRuntimeDirectory, in an immutable native/sycl-* generation; no SDK/driver/PATH changes.'
            Write-Host 'Dedicated model-specific -sycl configuration and ui-sycl history/settings; existing CUDA/HIP state stays separate.'
            if ($IncludeUI -and -not $intelOfflineStage) { Write-Host 'Prepare published dedicated runtimes for UI model switching; model weights are downloaded only when requested.' }
            elseif ($IncludeUI) { Write-Host 'Offline stage: do not download additional model runtimes.' }
        }
        Write-Host 'Plan: reuse installed components; prepare Python/dependencies; reuse or build the selected GPU engine; prepare its runtime; save configuration.'
        if ($selectedBackend -eq 'hip') { Write-Host 'AMD: use the private pinned ROCm 10.2.0a20260930 SDK (HIP 7.17) by default; -HipDirectory selects a custom SDK; Qwen/LFM select native FP8 when available, otherwise INT8; Gemma uses INT8.' }
        if (-not $DoNotStart) {
            Write-Host $(if (-not $DoNotDownload) { 'Then start the API and install the selected model if needed.' }
                elseif ($IncludeUI) { 'Then start the API; download a model later from Models.' }
                else { 'Then start the API; download a model later on request through the API.' })
        }
        if ($IncludeUI) { Write-Host $(if ($DoNotStart) { 'Prepare the optional UI launcher without starting services.' } else { 'Then start the optional UI and open it in the browser.' }) }
        return
    }
    $updateGuard = $null
    $ownedServices = $null
    $updateFailure = $null
    $updateSettings = $null
    $rollbackPreparation = $null
    $rollbackIncomplete = $false
    try {
    $updateServices = $RefreshSource -or $BuildAgain -or $HipDirectory -or ($Revision -and $IncludeUI -and $archiveInstall) -or
                      ($selectedBackend -eq 'sycl' -and $IntelRuntimeDirectory)
    $runningTarget = $null
    if ($sourceReady -and (-not $IncludeUI -or $selectedBackend -eq 'sycl')) {
        $families = @($selectedFamily.Name)
        if (-not $familyExplicitHere) {
            $otherFamilies = if ($selectedBackend -eq 'sycl') { @('qwen36','gemma4','lfm2','clover','tiel','qwen4') } else { @('qwen36','gemma4','lfm2','clover','tiel','inkling2') }
            if ($selectedBackend -in @('cuda', 'hip')) { $otherFamilies += 'qwen4' }
            $families = @($families + $otherFamilies | Select-Object -Unique)
        }
        $profiles = @(Get-TinyStrataRunningApiProfiles -SourceRoot $sourceRoot -RuntimeRoot $runtimeRoot -Families $families `
            -Port $(if ($portAutomatic) { 0 } else { $ApiPort }) -Backend $selectedBackend)
        if ($profiles.Count) {
            $runningTarget = $profiles[0]
            if (-not $updateServices -and -not $DoNotStart) {
                foreach ($profile in $profiles) {
                    $backendForProfile = Get-TinyStrataBackend -Requested $Backend -Configuration $profile.Configuration
                    if (Test-TinyStrataRunningApiCurrent -Server $profile.Server -Configuration $profile.Configuration -SourceRoot $sourceRoot -Backend $backendForProfile -WorkRoot $workRoot -IncludeUI $IncludeUI -Vision $Vision) { continue }
                    $runningTarget = $profile
                    $updateServices = $true
                    Write-Host "The running $($profile.Family.Name) API needs updated sources or a new native build. Updating this installation..."
                    break
                }
            }
            $selectedFamily = $runningTarget.Family
            $configPath = $runningTarget.ConfigPath
            $statePath = $runningTarget.StatePath
            $cfg = $runningTarget.Configuration
            $ApiPort = $runningTarget.Port
            $selectedBackend = Get-TinyStrataBackend -Requested $Backend -Configuration $cfg
            if ($selectedBackend -eq 'sycl') {
                $intelRuntimeSelection = Get-TinyStrataIntelRuntimeSelection -Model $selectedFamily.Model -RequestedProfile $(if ($profileExplicitHere) { $IntelProfile } else { [string]$cfg.intel_profile })
                $IntelProfile = $intelRuntimeSelection.Profile
                $uiSelection.IntelProfile = $IntelProfile
                $selectedVision = if ($selectedFamily.Arch -eq 'lfm2moe') { 'no' } elseif ($Vision) { $Vision } elseif ($cfg.vision_mode -eq 'gpu') { 'gpu' } else { 'no' }
            }
            $baseUrl = "http://127.0.0.1:$ApiPort"
        }
    }
    # CUDA/HIP WithUI uses the selected settings directly instead of scanning
    # profiles. Resolve its API before testing whether preparation needs to
    # quiesce the other consumers of the shared installation.
    $previousServer = $null
    if (-not $updateServices -and (Test-Path -LiteralPath $statePath -PathType Leaf)) {
        try {
            $savedState = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
            $previousServer = Get-TinyStrataSavedProcess -StatePath $statePath -ConfigPath $configPath -SourcePath $sourceRoot -ApiPort $savedState.port
        } catch { $previousServer = $null }
        if ($previousServer -and $savedState.port -ne $ApiPort) { throw "This installation already runs on port $($savedState.port). Stop that instance before changing its port." }
    }
    if ($sourceReady -and -not $runningTarget -and -not $previousServer -and -not $updateServices -and (Test-Path -LiteralPath $runtimeRoot -PathType Container)) {
        # A UI-only installation, or the other backend on a shared work root,
        # still consumes the same sources/venv. Presence only requests the
        # strict inspector; a PID alone never authorizes stopping a service.
        $serviceStates = @(Get-ChildItem -LiteralPath $runtimeRoot -Filter 'server-state*.json' -File)
        foreach ($relative in @('ui\ui-process.json','ui-sycl\ui-process.json')) {
            $path = Join-Path $runtimeRoot $relative
            if (Test-Path -LiteralPath $path -PathType Leaf) { $serviceStates += Get-Item -LiteralPath $path }
        }
        foreach ($path in $serviceStates) {
            $record = Get-TinyStrataConfig -Path $path.FullName
            if ($record.pid -and (Get-Process -Id $record.pid -ErrorAction SilentlyContinue)) { $updateServices = $true; break }
        }
    }
    if ($updateServices) {
        $updateGuard = Enter-TinyStrataInstallationGuard -WorkRoot $workRoot
        $ownedServices = Stop-TinyStrataOwnedServicesForUpdate -SourceRoot $sourceRoot -WorkRoot $workRoot
        if (@($ownedServices.Apis | Where-Object { $_.Backend -eq 'sycl' }).Count -or @($ownedServices.Uis | Where-Object { $_.Backend -eq 'sycl' }).Count) {
            $updateSettings = @(Backup-TinyStrataUpdateSettings -WorkRoot $workRoot)
        }
        $ownedApi = if ($runningTarget) {
            $ownedServices.Apis | Where-Object { $_.Port -eq $runningTarget.Port } | Select-Object -First 1
        } else { @($ownedServices.Apis | Where-Object { ($_.Backend -eq 'sycl') -eq ($selectedBackend -eq 'sycl') } | Select-Object -First 1)[0] }
        if ($ownedApi) {
            if (-not $familyExplicitHere) {
                $selectedFamily = Get-TinyStrataModelFamily -Name $ownedApi.Family -Backend $(if ($ownedApi.Backend -eq 'sycl') { 'sycl' } else { 'auto' })
                $configPath = [string]$ownedApi.Config
                $statePath = Join-Path $runtimeRoot $selectedFamily.StateFile
                $cfg = Get-TinyStrataConfig -Path $configPath
                $selectedBackend = Get-TinyStrataBackend -Requested $Backend -Configuration $cfg
                if ($selectedBackend -eq 'sycl') {
                    $intelRuntimeSelection = Get-TinyStrataIntelRuntimeSelection -Model $selectedFamily.Model -RequestedProfile $(if ($profileExplicitHere) { $IntelProfile } else { [string]$cfg.intel_profile })
                    $IntelProfile = $intelRuntimeSelection.Profile
                    $uiSelection.IntelProfile = $IntelProfile
                    $selectedVision = if ($selectedFamily.Arch -eq 'lfm2moe') { 'no' } elseif ($Vision) { $Vision } elseif ($cfg.vision_mode -eq 'gpu') { 'gpu' } else { 'no' }
                }
            }
            if ($portAutomatic) { $ApiPort = [int]$ownedApi.Port }
        }
        $ownedUi = $ownedServices.Uis | Where-Object { ($_.Backend -eq 'sycl') -eq ($selectedBackend -eq 'sycl') } | Select-Object -First 1
        if ($ownedUi -and -not $UiPortExplicit) { $UiPort = [int]$ownedUi.Port }
        if ($IncludeUI -and $ApiPort -eq $UiPort) { throw 'The UI and API must use different ports.' }
        $baseUrl = "http://127.0.0.1:$ApiPort"
    }
    $server = if ($runningTarget -and -not $updateServices -and $runningTarget.OriginalConfigPath) {
        Get-TinyStrataSavedProcess -StatePath $runningTarget.OriginalStatePath -ConfigPath $runningTarget.OriginalConfigPath -SourcePath $sourceRoot -ApiPort $ApiPort
    } else { Get-TinyStrataSavedProcess -StatePath $statePath -ConfigPath $configPath -SourcePath $sourceRoot -ApiPort $ApiPort }
    if ($server -and $selectedBackend -eq 'sycl' -and $IntelRuntimeDirectory) { throw 'Stop the selected Intel API before importing another runtime generation.' }
    if ($server -and $selectedBackend -eq 'sycl') {
        if ($Vision -and $cfg.vision_mode -ne $selectedVision) {
            throw 'Stop this installation''s API and UI before changing its Intel image selection, then rerun the installer. The running services were left unchanged.'
        }
        . (Join-Path $sourceRoot 'cmake\install-intel-runtime.ps1')
        . (Join-Path $sourceRoot 'cmake\intel-runtime-package.ps1')
        $currentArtifact = Get-TinyStrataIntelRuntimeArtifact -CatalogPath (Join-Path $sourceRoot 'cmake\intel-runtime-catalog.json') `
            -Profile $IntelProfile -Model $selectedFamily.Model -AotTarget $intelRuntimeSelection.AotTarget
        if (-not (Test-TinyStrataIntelRuntimeCurrent -Configuration $cfg -WorkRoot $workRoot -Artifact $currentArtifact)) {
            throw 'The running Intel API uses an older or invalid runtime package. Stop this installation''s API and UI, then rerun the installer to update it.'
        }
        if ($IncludeUI) {
            . (Join-Path $sourceRoot 'cmake\install-intel-ui-runtimes.ps1')
            Assert-TinyStrataIntelUiRuntimesCurrent -SourceRoot $sourceRoot -WorkRoot $workRoot `
                -CatalogPath (Join-Path $sourceRoot 'cmake\intel-runtime-catalog.json') `
                -SelectedModel $selectedFamily.Model -AotTarget $intelRuntimeSelection.AotTarget -Vision $Vision
        }
    }
    if ($server -and $DoNotStart) {
        if ($IncludeUI) { Initialize-TinyStrataOptionalUI -SourceRoot $sourceRoot -WorkRoot $workRoot -ApiPort $ApiPort -UiPort $UiPort -Family $selectedFamily.Name -ConfigureOnly @uiSelection }
        Write-Host "Installation already prepared; existing API left unchanged (PID $($server.Id))."
        return
    }
    if (-not $DoNotStart) {
        $listeners = @(Get-NetTCPConnection -LocalPort $ApiPort -State Listen -ErrorAction SilentlyContinue)
        if ($listeners.Count -gt 0 -and (-not $server -or -not (Test-TinyStrataPortOwner -ApiPort $ApiPort -RootProcessId $server.Id))) {
            throw "Port $ApiPort is already in use by another process. It was left unchanged. Use -Port to choose another port."
        }
    }
    if (-not $server) {
        $sourceChange = $null
        $generation = $null
        $candidateConfig = $null
        $installationGuard = $updateGuard
        $pythonTransaction = @{}
        $preparationCommitted = $false
        $intelConfigurations = New-Object 'System.Collections.Generic.List[object]'
        $intelGenerations = New-Object 'System.Collections.Generic.List[string]'
        try {
        if (-not $installationGuard) { $installationGuard = Enter-TinyStrataInstallationGuard -WorkRoot $workRoot }
        Assert-TinyStrataInstallationIdle -SourceRoot $sourceRoot -WorkRoot $workRoot
        if ($selectedBackend -eq 'cuda') {
            $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
            if (-not $smi) { throw 'A working NVIDIA GPU driver is required for -Backend cuda.' }
            & $smi.Source -L | ForEach-Object { Write-Host $_ }
            if ($LASTEXITCODE -ne 0) { throw 'The NVIDIA driver is not working. GPU drivers are not replaced by this installer.' }
        }
        $cacheRoot = Join-Path $workRoot 'downloads'
        if (-not $sourceReady -or $RefreshSource) { $sourceChange = Initialize-TinyStrataSource -SourceRoot $sourceRoot -CacheRoot $cacheRoot -Refresh:$RefreshSource -Revision $Revision }
        $nativeFingerprint = if ($selectedBackend -ne 'sycl') { Get-TinyStrataSourceFingerprint -Directory $sourceRoot -NativeOnly -Backend $selectedBackend } else { $null }
        $nativeBuildInputs = $null
        $cudaArchitectures = if ($selectedBackend -eq 'cuda') { Get-TinyStrataBuildArchitectures } else { '' }
        $qwen4Build = $selectedBackend -eq 'cuda' -and (Test-TinyStrataQwen4Architectures -Architectures $cudaArchitectures)
        if ($selectedFamily.Name -eq 'qwen4' -and $selectedBackend -eq 'cuda' -and -not $qwen4Build) {
            throw 'Qwen4 requires Windows CUDA on SM86, SM89 or SM120, or RDNA 4 HIP on gfx1200 or gfx1201.'
        }
        $qwen4Python = $qwen4Build
        if ($selectedBackend -eq 'sycl') {
            $qwen4Python = $IntelProfile -eq 'b390-qwen4'
            if (-not $qwen4Python -and $IncludeUI -and -not $IntelRuntimeDirectory -and $intelRuntimeSelection.AotTarget) {
                . (Join-Path $sourceRoot 'cmake\install-intel-runtime.ps1')
                . (Join-Path $sourceRoot 'cmake\intel-runtime-package.ps1')
                $runtimeCatalog = Get-TinyStrataIntelRuntimeCatalog (Join-Path $sourceRoot 'cmake\intel-runtime-catalog.json')
                $qwen4Python = $runtimeCatalog.availability -eq 'published' -and @($runtimeCatalog.artifacts | Where-Object profile -CEQ 'b390-qwen4').Count -gt 0
            }
        }
        $python = Initialize-TinyStrataPython -WorkRoot $workRoot -SourceRoot $sourceRoot -CacheRoot $cacheRoot -Transaction $pythonTransaction -Qwen4:$qwen4Python
        if ($selectedBackend -eq 'hip') {
            $hipRoot = Ensure-TinyStrataHipToolkit -DestinationDirectory (Join-Path $workRoot 'rocm-venv') -Python $python -Directory $HipDirectory -Architectures $HipArchitectures
            $hipArchs = Get-TinyStrataHipArchitectures -Directory $hipRoot -Requested $HipArchitectures
            $qwen4Build = Test-TinyStrataQwen4Architectures -Backend hip -Architectures $hipArchs
            if ($selectedFamily.Name -eq 'qwen4' -and -not $qwen4Build) {
                throw 'Qwen4 on HIP requires RDNA 4 (gfx1200 or gfx1201).'
            }
            if ($qwen4Build) {
                $python = Initialize-TinyStrataPython -WorkRoot $workRoot -SourceRoot $sourceRoot -CacheRoot $cacheRoot -Transaction $pythonTransaction -Qwen4
            }
            Write-Host "AMD HIP SDK: $hipRoot ($hipArchs); automatic KV selection."
        }
        # Source installs keep this separate from the fingerprinted source tree.
        # The Windows ZIP already ships it. Never fetch weights during setup.
        $proofreadInstaller = Join-Path $sourceRoot 'serve\proofread_runtime.py'
        if ($qwen4Build -and $selectedBackend -in @('cuda','hip') -and (Test-Path -LiteralPath $proofreadInstaller -PathType Leaf)) {
            & $python -I -B $proofreadInstaller --install
            if ($LASTEXITCODE -ne 0) {
                Write-Warning 'Qwen4 Japanese proofreading is unavailable. Chat will keep the original reply. Retry setup to install the CPU helper.'
            }
        }
        if ($selectedBackend -eq 'sycl') {
            $intelHelper = Join-Path $sourceRoot 'cmake\install-intel-runtime.ps1'
            $packageHelper = Join-Path $sourceRoot 'cmake\intel-runtime-package.ps1'
            $catalogPath = Join-Path $sourceRoot 'cmake\intel-runtime-catalog.json'
            if (-not (Test-Path -LiteralPath $intelHelper -PathType Leaf) -or -not (Test-Path -LiteralPath $packageHelper -PathType Leaf)) { throw 'Intel runtime helpers are missing; update TinyStrata sources.' }
            . $intelHelper
            . $packageHelper
            $receivedIntel = $null
            if (-not $IntelRuntimeDirectory) {
                $currentArtifact = Get-TinyStrataIntelRuntimeArtifact -CatalogPath $catalogPath -Profile $IntelProfile -Model $selectedFamily.Model -AotTarget $intelRuntimeSelection.AotTarget
                if ($BuildAgain -or -not (Test-TinyStrataIntelRuntimeCurrent -Configuration $cfg -WorkRoot $workRoot -Artifact $currentArtifact)) {
                    $receivedIntel = Receive-TinyStrataIntelRuntime -CatalogPath $catalogPath -CacheRoot $cacheRoot -Profile $IntelProfile -Model $selectedFamily.Model -AotTarget $intelRuntimeSelection.AotTarget
                    $IntelRuntimeDirectory = $receivedIntel.StageDirectory
                }
            }
            if ($IntelRuntimeDirectory) {
                $stage = Get-TinyStrataIntelStagePlan -StageDirectory $IntelRuntimeDirectory
                if ($IntelProfile -notin @('generic','b390-qwen4') -and $stage.Manifest.MklEnabled -ne $true) { throw 'The B390 profile requires an app-local MKL-enabled Intel stage.' }
                $generation = Join-Path (Join-Path $workRoot 'native') ('sycl-' + [Guid]::NewGuid().ToString('N'))
                $imported = Install-TinyStrataIntelRuntime -StageDirectory $stage.Root -Destination $generation
                $exe = $imported.Exe
                $dllDirs = @($imported.DllDirectories)
            } else {
                if (-not $cfg -or $cfg.backend -ne 'sycl' -or -not $cfg.exe) { throw 'No published Intel runtime or verified offline stage is available.' }
                $exe = [IO.Path]::GetFullPath([string]$cfg.exe)
                $savedGeneration = Split-Path -Parent $exe
                $nativeRoot = [IO.Path]::GetFullPath((Join-Path $workRoot 'native')).TrimEnd('\') + '\'
                if (-not [string]::Equals((Split-Path -Parent $savedGeneration), $nativeRoot.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase) -or
                    (Split-Path -Leaf $savedGeneration) -notmatch '^sycl-[a-f0-9]{32}$' -or
                    (Split-Path -Leaf $exe) -ne 'tinystrata-intel.exe') { throw 'Saved Intel runtime is not an installed immutable sycl generation; specify -IntelRuntimeDirectory.' }
                $stage = Get-TinyStrataIntelStagePlan -StageDirectory $savedGeneration
                if (($IntelProfile -notin @('generic','b390-qwen4') -and $stage.Manifest.MklEnabled -ne $true) -or [string]$stage.Manifest.ImportedFromManifestSha256 -notmatch '^[a-fA-F0-9]{64}$') { throw 'Saved Intel runtime import evidence is missing; specify -IntelRuntimeDirectory.' }
                $dllDirs = @($savedGeneration)
            }
            if (($stage.Manifest.Qwen4Tools -eq $true) -ne ($IntelProfile -eq 'b390-qwen4')) { throw 'The Intel stage does not match the requested Qwen4 profile.' }
            $exeEvidence = @($stage.Files | Where-Object { $_.RelativePath -eq 'tinystrata-intel.exe' })
            if ($exeEvidence.Count -ne 1) { throw 'Intel stage has no unique executable hash evidence.' }
            $null = Assert-TinyStrataIntelCapabilities -Python $python -SourceRoot $sourceRoot -Executable $exe -DllDirectories $dllDirs `
                    -ExpectedSha256 $exeEvidence[0].Sha256 -Profile $IntelProfile -Model $selectedFamily.Model -AllowLegacy (-not [bool]$IntelRuntimeDirectory) -CatalogPath $catalogPath `
                -ExpectedAotTarget $(if ($receivedIntel) { $receivedIntel.Artifact.aot_target } else { '' }) -RequireImages ($selectedVision -eq 'gpu')
            if ($IntelRuntimeDirectory) { Write-Host "Imported $($imported.FileCount) verified Intel runtime/license files and validated native model/profile capabilities into an immutable generation." }
        } else {
        $search = @()
        if ($cfg -and $cfg.lib_dirs -and $cfg.backend -eq $selectedBackend) { $search += @($cfg.lib_dirs) }
        $cudaRoots = @()
        if (Test-Path -LiteralPath $workRoot -PathType Container) {
            $cudaRoots += @(Get-ChildItem -LiteralPath $workRoot -Directory -Filter 'cuda-*' | Sort-Object Name -Descending | ForEach-Object { $_.FullName })
        }
        if ($env:CUDA_PATH) { $cudaRoots += $env:CUDA_PATH }
        foreach ($cudaRoot in $cudaRoots) { $search += Join-Path $cudaRoot 'bin'; $search += Join-Path $cudaRoot 'bin\x64' }
        $hipRuntimeDirs = @()
        if ($selectedBackend -eq 'hip') {
            $hipRuntimeDirs = @(Get-TinyStrataHipRuntimeDirectories -Directory $hipRoot)
            $search = $hipRuntimeDirs
        }
        $search += $runtimeRoot
        $exe = $null
        $requestedArchitectures = if ($selectedBackend -eq 'hip') { $hipArchs } else { $cudaArchitectures }
        $reuseTools = $null
        try { $reuseTools = Find-TinyStrataBuildTools } catch { } # unknown selected toolchain cannot certify reuse
        $reuseCudaHost = $null
        $requestedToolkit = if ($selectedBackend -eq 'hip') { $hipRoot } else { '' }
        if ($selectedBackend -eq 'cuda') {
            foreach ($root in $cudaRoots) {
                if (Test-TinyStrataCudaToolkit -Directory $root) { $requestedToolkit = [IO.Path]::GetFullPath($root); break }
            }
            if ($reuseTools -and $requestedToolkit) {
                try {
                    $text = (& (Join-Path $requestedToolkit 'bin\nvcc.exe') --version 2>$null) -join [Environment]::NewLine
                    if ($LASTEXITCODE -ne 0) { throw 'Cannot verify the selected CUDA compiler for cache reuse.' }
                    $reuseVersion = Get-TinyStrataCudaCompilerVersion -Text $text
                    if (-not $reuseVersion) { throw 'Cannot verify the selected CUDA compiler version for cache reuse.' }
                    $reuseCudaHost = Get-TinyStrataCudaHostToolset -Tools $reuseTools -CompilerVersion $reuseVersion
                } catch {
                    $reuseTools = $null
                }
            }
        }
        if (-not $BuildAgain) {
            $candidates = @()
            if ($cfg -and $cfg.exe) {
                $savedExe = [string]$cfg.exe
                if (-not [IO.Path]::IsPathRooted($savedExe)) { $savedExe = Join-Path $sourceRoot $savedExe }
                $candidates += Join-Path (Split-Path -Parent $savedExe) 'tinystrata.exe'
            }
            foreach ($folder in $(if ($selectedBackend -eq 'hip') { @('build-hip', 'build-hip\Release') } else { @('build', 'build\Release', 'build-cuda-132', 'build-cuda') })) { $candidates += Join-Path $workRoot ($folder + '\tinystrata.exe') }
            foreach ($folder in @('bin', 'build', 'build\Release')) { $candidates += Join-Path $sourceRoot ($folder + '\tinystrata.exe') }
            foreach ($candidate in $candidates) {
                if ((Test-Path -LiteralPath $candidate -PathType Leaf) -and
                    (Test-TinyStrataNativeBuildStamp -Directory (Split-Path -Parent $candidate) -Fingerprint $nativeFingerprint -Backend $selectedBackend -Architectures $requestedArchitectures -ToolkitRoot $requestedToolkit -Tools $reuseTools -CudaHost $reuseCudaHost -RequireSelectedTools -Qwen4:$qwen4Build) -and
                    ($selectedBackend -eq 'hip' -or (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $candidate) 'strata_kq.dll') -PathType Leaf)) -and
                    (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $candidate) 'tinystrata-lfm2.exe') -PathType Leaf) -and
                    (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $candidate) 'tinystrata-gemma4.exe') -PathType Leaf) -and
                    (Test-TinyStrataEngineBackend -ExecutablePath $candidate -SearchDirectories $search -Backend $selectedBackend) -and
                    (Test-TinyStrataVisionBackend -ExecutablePath (Join-Path (Split-Path -Parent $candidate) 'tinystrata-vision.exe') -SearchDirectories $search -Backend $selectedBackend)) {
                    $exe = $candidate
                    $nativeStampPath = Join-Path (Split-Path -Parent $candidate) '.tinystrata-native-build.json'
                    if (Test-Path -LiteralPath $nativeStampPath -PathType Leaf) {
                        $nativeBuildInputs = (Get-Content -LiteralPath $nativeStampPath -Raw | ConvertFrom-Json).build_inputs
                    }
                    break
                }
            }
        }
        if (-not $exe) {
            Write-Host 'No local TinyStrata engine found; preparing the first source build.'
            $null = Ensure-TinyStrataBuildTools -CacheDirectory $cacheRoot
            $generation = New-TinyStrataNativeGeneration -WorkRoot $workRoot -Backend $selectedBackend
            if ($selectedBackend -eq 'hip') {
                $build = Invoke-TinyStrataPortableBuild -SourceDirectory $sourceRoot -BuildDirectory $generation -Backend hip -HipDirectory $hipRoot -HipArchitectures $hipArchs -Python $python
            } else {
                $cuda = Ensure-TinyStrataCudaToolkit -DestinationDirectory (Join-Path $workRoot 'cuda-13.2') -CacheDirectory $cacheRoot -SearchDirectories $cudaRoots
                $build = Invoke-TinyStrataPortableBuild -SourceDirectory $sourceRoot -BuildDirectory $generation -CudaDirectory $cuda -Architectures $requestedArchitectures -Python $python
                $search += Join-Path $cuda 'bin'; $search += Join-Path $cuda 'bin\x64'
            }
            $exe = $build.Exe
            $nativeBuildInputs = $build.BuildInputs
        } elseif ($selectedBackend -eq 'hip') {
            # Prepare a new immutable runtime generation. Other saved profiles
            # and failed updates keep their previous core/math combination.
            $generation = New-TinyStrataNativeGeneration -WorkRoot $workRoot -Backend hip `
                -FromDirectory (Split-Path -Parent $exe) -SourceRoot $sourceRoot
            $exe = Join-Path $generation 'tinystrata.exe'
        }
        $search += Split-Path -Parent $exe
        $search += $runtimeRoot
        $dllDirs = @(Initialize-TinyStrataRuntime -RuntimeRoot $runtimeRoot -CacheRoot $cacheRoot -SearchDirectories $search -HipRuntimeDirectories $hipRuntimeDirs -HipSdkRoot $hipRoot -EngineDirectory (Split-Path -Parent $exe) -Backend $selectedBackend)
        if ($generation) { Write-TinyStrataNativeBuildStamp -Directory $generation -SourceRoot $sourceRoot -Backend $selectedBackend -BuildInputs $nativeBuildInputs }
        if ($cfg -and $cfg.lib_dirs -and $cfg.backend -eq $selectedBackend) {
            # Keep HIP math libraries from the selected SDK ahead of a saved
            # SDK's directories; its matching core runtime is now app-local.
            if ($selectedBackend -eq 'hip') { $dllDirs = @($dllDirs + @($cfg.lib_dirs) | Select-Object -Unique) }
            else { $dllDirs = @(@($cfg.lib_dirs) + $dllDirs | Select-Object -Unique) }
        }
        }
        $selectedExe = Join-Path (Split-Path -Parent $exe) $selectedFamily.NativeFile
        [IO.Directory]::CreateDirectory((Split-Path -Parent $configPath)) | Out-Null
        $candidateConfig = $configPath + '.prepare-' + [Guid]::NewGuid().ToString('N')
        if (Test-Path -LiteralPath $configPath -PathType Leaf) { Copy-Item -LiteralPath $configPath -Destination $candidateConfig -ErrorAction Stop }
        $arguments = @('-B', (Join-Path $sourceRoot 'run.py'), '--model-family', $selectedFamily.Name,
                       '--config', $candidateConfig, '--exe', $selectedExe, '--backend', $selectedBackend, '--configure-only')
        if ($selectedBackend -eq 'sycl') {
            $arguments += @('--intel-profile', $IntelProfile, '--vision', $selectedVision)
            if ($selectedVision -eq 'gpu') {
                $imageExe = Join-Path (Split-Path -Parent $exe) 'tinystrata-vision.exe'
                if (-not (Test-Path -LiteralPath $imageExe -PathType Leaf)) { throw 'The selected Intel runtime has no verified image encoder; install an image-capable runtime before enabling -Vision gpu.' }
                $arguments += @('--vision-exe', $imageExe)
            }
        }
        elseif ($selectedFamily.Name -ne 'inkling2') { $arguments += @('--vision-exe', (Join-Path (Split-Path -Parent $exe) 'tinystrata-vision.exe')) }
        if ($selectedBackend -ne 'sycl' -and $Vision) { $arguments += @('--vision', $(if ($selectedFamily.Arch -eq 'lfm2moe') { 'no' } else { $Vision })) }
        foreach ($directory in $dllDirs) { $arguments += @('--lib-dir', $directory) }
        $arguments += @('--port', [string]$ApiPort)
        if ($selectedBackend -eq 'sycl') { Write-Host "Preparing Intel $($selectedFamily.Model) settings with requested profile $IntelProfile, vision=$selectedVision; actual device approval remains native." }
        else { Write-Host 'Preparing API settings (hardware and VRAM settings remain automatic by default)...' }
        $previousTransaction = [Environment]::GetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', 'Process')
        try {
            [Environment]::SetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', $installationGuard.Token, 'Process')
            & $python @arguments
        } finally {
            # PowerShell's .NET binder can turn $null into an empty string;
            # recent .NET preserves empty environment values instead of deleting
            # them. Restore absence explicitly, while retaining real values.
            if ($null -eq $previousTransaction) {
                Remove-Item -LiteralPath Env:\TINYSTRATA_INSTALLER_TRANSACTION -ErrorAction SilentlyContinue
            } else {
                [Environment]::SetEnvironmentVariable('TINYSTRATA_INSTALLER_TRANSACTION', $previousTransaction, 'Process')
            }
        }
        if ($LASTEXITCODE -ne 0) { throw 'TinyStrata configuration failed.' }
        $prepared = Get-TinyStrataConfig -Path $candidateConfig
        if (-not $prepared -or $prepared.backend -ne $selectedBackend -or $prepared.exe -ne $selectedExe) { throw 'Prepared configuration does not match the selected native runtime.' }
        if ($selectedBackend -eq 'sycl' -and ($prepared.intel_profile -ne $IntelProfile -or $prepared.model_name -ne $selectedFamily.Model -or
            $prepared.arch -ne $selectedFamily.Arch -or $prepared.vision_mode -ne $selectedVision -or
            ($selectedVision -eq 'no' -and $prepared.vision) -or
            ($selectedVision -eq 'gpu' -and ($prepared.vision_exe -ne $imageExe -or ($prepared.vision -and ($prepared.vision.exe -ne $imageExe -or $prepared.vision.gpu -ne $true)))) -or
            @($prepared.lib_dirs).Count -ne 1 -or [string]$prepared.lib_dirs[0] -ne (Split-Path -Parent $selectedExe))) {
            throw 'Prepared Intel configuration must match its model/profile, image selection and selected app-local runtime.'
        }
        if ($selectedBackend -eq 'sycl' -and $IncludeUI) {
            . (Join-Path $sourceRoot 'cmake\install-intel-ui-runtimes.ps1')
            $intelConfigurations.Add([pscustomobject]@{Path=$configPath;Candidate=$candidateConfig})
            $sourceManifest = if ($stage.Manifest.ImportedFromManifestSha256) { $stage.Manifest.ImportedFromManifestSha256 } else { $stage.ManifestSha256 }
            $runtimeCache = @{}
            $runtimeCache[($sourceManifest.ToLowerInvariant()+':'+$exeEvidence[0].Sha256.ToLowerInvariant())] = [pscustomobject]@{Exe=$selectedExe;DllDirectories=@($dllDirs)}
            Prepare-TinyStrataIntelUiRuntimes -SourceRoot $sourceRoot -WorkRoot $workRoot -Python $python -CatalogPath $catalogPath `
                -CacheRoot $cacheRoot -SelectedModel $selectedFamily.Model -GuardToken $installationGuard.Token `
                -AotTarget $intelRuntimeSelection.AotTarget -Offline $intelOfflineStage -RuntimeCache $runtimeCache `
                -Configurations $intelConfigurations -Generations $intelGenerations -Vision $Vision
            Publish-TinyStrataIntelConfigurations -Configurations $intelConfigurations
        } elseif (Test-Path -LiteralPath $configPath -PathType Leaf) { [IO.File]::Replace($candidateConfig, $configPath, ($configPath + '.bak')) }
        else { [IO.File]::Move($candidateConfig, $configPath) }
        $preparationCommitted = $true
        $cfg = $prepared
        if ($updateSettings) { $rollbackPreparation = @{ Settings=$updateSettings; Source=$sourceChange; Python=$pythonTransaction } }
        } catch {
            $preparationError = $_
            if (-not $preparationError.Exception.Data['IntelConfigurationRollbackFailed']) {
                foreach ($unpublished in @($generation) + @($intelGenerations)) {
                    try { Remove-TinyStrataNativeGeneration -WorkRoot $workRoot -Directory $unpublished } catch { Write-Warning "Unpublished native files remain: $unpublished" }
                }
            } else { Write-Warning 'Configuration rollback needs repair; its runtime generations and rollback evidence were retained.' }
            try { Complete-TinyStrataPythonTransaction -Transaction $pythonTransaction -Rollback } catch { Write-Warning "Python rollback needs repair from $($pythonTransaction.PythonBackup): $_" }
            Restore-TinyStrataSource -Change $sourceChange
            throw $preparationError
        } finally {
            try {
            if ($preparationCommitted -and -not $rollbackPreparation) {
                try { Complete-TinyStrataPythonTransaction -Transaction $pythonTransaction } catch { Write-Warning "The old Python snapshot could not be removed: $($pythonTransaction.PythonBackup)" }
            }
            if ($candidateConfig) {
                foreach ($candidate in @($candidateConfig) + @($intelConfigurations | ForEach-Object { $_.Candidate })) {
                    foreach ($temporary in @($candidate, ($candidate + '.bak'), ($candidate + '.tmp'))) { if (Test-Path -LiteralPath $temporary -PathType Leaf) { [IO.File]::Delete($temporary) } }
                }
            }
            } finally {
                Exit-TinyStrataInstallationGuard -Guard $installationGuard
                $updateGuard = $null
            }
        }
        if ($DoNotStart) {
            if ($IncludeUI) { Initialize-TinyStrataOptionalUI -SourceRoot $sourceRoot -WorkRoot $workRoot -ApiPort $ApiPort -UiPort $UiPort -Family $selectedFamily.Name -ConfigureOnly @uiSelection }
            Write-Host "Installed. Config: $configPath"
            if ($selectedBackend -eq 'sycl') { Write-Host 'Run install.ps1 -Backend sycl again with this SourceDir/WorkDir to start the Intel API.' }
            else { Write-Host 'Run install.ps1 again to start the API.' }
            return
        }
        $stdout = Join-Path $runtimeRoot $(if ($selectedBackend -eq 'sycl') { 'api-sycl.stdout.log' } else { 'api.stdout.log' })
        $stderr = Join-Path $runtimeRoot $(if ($selectedBackend -eq 'sycl') { 'api-sycl.stderr.log' } else { 'api.stderr.log' })
        # Windows command-line quoting is confined to validated path arguments.
        $commandLine = '-B -m serve.server --engine tinystrata --config "{0}" --port {1}' -f $configPath, $ApiPort
        if ($ownedApi -and $ownedApi.Loaded -eq $false) { $commandLine += ' --lazy' }
        $apiSourceFingerprint = Get-TinyStrataApiSourceFingerprint -SourceRoot $sourceRoot
        $server = Start-Process -FilePath $python -ArgumentList $commandLine -WorkingDirectory $sourceRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        $server.Refresh()
        $state = [ordered]@{ pid = $server.Id; started = $server.StartTime.ToUniversalTime().ToString('o'); config = $configPath; source = $sourceRoot; port = $ApiPort; api_source_fingerprint = $apiSourceFingerprint }
        [IO.File]::WriteAllText($statePath, ($state | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
        Write-Host "Starting the API in the background (PID $($server.Id))..."
    } else {
        Write-Host "Reusing the existing TinyStrata API (PID $($server.Id))."
    }
    $deadline = [DateTime]::UtcNow.AddMinutes(3)
    $health = $null
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($server.HasExited) { throw "The API exited. See $(Join-Path $runtimeRoot 'api.stderr.log') and the engine log." }
        try {
            $health = Invoke-TinyStrataApi -BaseUrl $baseUrl -Path '/health'
            if ($health.status -eq 'ok' -and (Test-TinyStrataPortOwner -ApiPort $ApiPort -RootProcessId $server.Id)) { break }
            $health = $null
        } catch { $health = $null }
        Start-Sleep -Milliseconds 500
    }
    if (-not $health) { throw "API startup timed out. See logs in $runtimeRoot." }
    if ($selectedBackend -eq 'sycl' -and ($health.backend -ne 'sycl' -or $health.intel_profile -ne $IntelProfile -or
        $health.experimental -isnot [bool] -or ($IntelProfile -eq 'generic' -and -not $health.experimental) -or $health.model -ne $selectedFamily.Model)) { throw 'Selected port did not identify the selected Intel model/profile; it was left unchanged.' }
    if (-not (Test-TinyStrataInferenceReady -Health $health -Configuration $cfg) -and -not $DoNotDownload) {
        $headers = @{}
        # As in serve.server, only string values use commas as separators.
        $keys = $env:TINYSTRATA_API_KEY
        if (-not $keys -and $cfg) { $keys = $cfg.api_key }
        if ($keys -is [string]) { $keys = $keys.Split(',') }
        foreach ($candidateKey in $keys) {
            $key = ([string]$candidateKey).Trim()
            if ($key) { $headers.Authorization = 'Bearer ' + $key; break }
        }
        Write-Host ("Installing the pinned {0} model artifacts through the API..." -f $selectedFamily.Name)
        $null = Invoke-TinyStrataApi -BaseUrl $baseUrl -Path '/v1/model/download' -Method POST -Headers $headers -Python $python
        $deadline = [DateTime]::UtcNow.AddHours(4)
        $lastUpdate = [DateTime]::MinValue
        while ([DateTime]::UtcNow -lt $deadline) {
            if ($server.HasExited) { throw 'The API stopped during model installation.' }
            $job = Invoke-TinyStrataApi -BaseUrl $baseUrl -Path '/v1/model/download' -Headers $headers -Python $python
            if ($job.state -eq 'ready') { break }
            if ($job.state -in @('error', 'cancelled')) { throw "Model installation $($job.state): $($job.error). Rerun with -DownloadModel to retry/resume." }
            if (([DateTime]::UtcNow - $lastUpdate).TotalSeconds -ge 15) {
                Write-Host ("Model: {0} ({1:N2} / {2:N2} GB)" -f $job.state, ($job.bytes_downloaded / 1e9), ($job.total_bytes / 1e9))
                $lastUpdate = [DateTime]::UtcNow
            }
            Start-Sleep -Seconds 2
        }
        if ($job.state -ne 'ready') { throw 'Model installation timed out; the API remains available for retry.' }
        $health = Invoke-TinyStrataApi -BaseUrl $baseUrl -Path '/health'
        if (-not (Test-TinyStrataInferenceReady -Health $health -Configuration $cfg)) {
            throw 'The download finished but inference is not ready for the selected vision mode; inspect the API logs.'
        }
    }
    Write-Host "API:    $baseUrl/v1"
    Write-Host "Config: $configPath"
    Write-Host "Logs:   $runtimeRoot"
    if ($health.loaded) { Write-Host 'TinyStrata is ready for inference.' }
    elseif ($IncludeUI) { Write-Host 'API ready. Download a model from Models.' }
    else {
        Write-Host 'API ready. No model is loaded.'
        Write-Host "List models with GET $baseUrl/v1/models."
        Write-Host "Start a download with POST $baseUrl/v1/model/download and JSON {`"model`":`"<model-id>`"}."
    }
    if ($IncludeUI) { Initialize-TinyStrataOptionalUI -SourceRoot $sourceRoot -WorkRoot $workRoot -ApiPort $ApiPort -UiPort $UiPort -Family $selectedFamily.Name @uiSelection }
    } catch {
        $updateFailure = $_
        if (-not $ownedServices -and $_.Exception.Data.Contains('TinyStrataServices')) { $ownedServices = $_.Exception.Data['TinyStrataServices'] }
        if ($rollbackPreparation) {
            try {
                # Startup/UI failure is still part of the update. Quiesce only
                # newly owned listeners before restoring shared Python/source.
                if (-not $updateGuard) { $updateGuard = Enter-TinyStrataInstallationGuard -WorkRoot $workRoot }
                $null = Stop-TinyStrataOwnedServicesForUpdate -SourceRoot $sourceRoot -WorkRoot $workRoot
                Assert-TinyStrataInstallationIdle -SourceRoot $sourceRoot -WorkRoot $workRoot
                Restore-TinyStrataUpdateSettings -Snapshot $rollbackPreparation.Settings
                Complete-TinyStrataPythonTransaction -Transaction $rollbackPreparation.Python -Rollback
                Restore-TinyStrataSource -Change $rollbackPreparation.Source
                $rollbackPreparation = $null
            } catch {
                $rollbackIncomplete = $true
                Write-Warning ('Update rollback could not safely finish; previous source/Python backups and runtime generations were retained: ' + $_.Exception.Message)
            }
        }
        throw
    } finally {
        if ($rollbackPreparation -and -not $updateFailure) {
            try { Complete-TinyStrataPythonTransaction -Transaction $rollbackPreparation.Python }
            catch { Write-Warning ('The previous Python snapshot was retained: ' + $_.Exception.Message) }
        }
        if ($updateGuard) {
            if ($rollbackIncomplete) {
                $updateGuard.Stream.Dispose()
                Write-Warning 'The incomplete update marker was retained. Run the installer again to repair this installation before starting it.'
            } else { Exit-TinyStrataInstallationGuard -Guard $updateGuard }
        }
        if ($ownedServices -and -not $rollbackIncomplete) {
            try { Restore-TinyStrataOwnedServicesAfterUpdate -Snapshot $ownedServices -SourceRoot $sourceRoot -WorkRoot $workRoot -NoBrowser }
            catch {
                if ($updateFailure) { Write-Warning ("The update failed and its previous services could not be restored: " + $_.Exception.Message) }
                else { throw }
            }
        }
    }
}

if ($BuildHelpersOnly) { return }
$tinyStrataOldErrorAction = $ErrorActionPreference
$tinyStrataOldSecurityProtocol = [Net.ServicePointManager]::SecurityProtocol
try {
    $ErrorActionPreference = 'Stop'
    if (-not $SourceDir) {
        if ($PSScriptRoot -and (Test-TinyStrataSource -Directory $PSScriptRoot)) { $SourceDir = $PSScriptRoot }
        elseif (Test-TinyStrataSource -Directory (Get-Location).Path) { $SourceDir = (Get-Location).Path }
        else { $SourceDir = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'TinyStrata' }
    }
    if (-not $PSScriptRoot -and -not $SourceRevision -and -not $CheckOnly -and
        -not (Test-Path -LiteralPath (Join-Path $SourceDir '.git'))) {
        $pinned = @{}
        foreach ($name in $PSBoundParameters.Keys) { $pinned[$name] = $PSBoundParameters[$name] }
        $pinned.SourceDir = $SourceDir
        $pinned.SourceRevision = Get-TinyStrataMainRevision
        $response = Invoke-WebRequest -Uri ("https://raw.githubusercontent.com/kbc20f11/TinyStrata/$($pinned.SourceRevision)/install.ps1") -UseBasicParsing -TimeoutSec 60
        & ([ScriptBlock]::Create([string]$response.Content)) @pinned
        return
    }
    if ($WithUI) {
        if ($Backend -eq 'sycl' -and -not $PSBoundParameters.ContainsKey('UiPort')) { $UiPort = 3005 }
        $tinyStrataSettingsWork = if ($WorkDir) { $WorkDir } else { $SourceDir + '-work' }
        $tinyStrataSettingsPath = Join-Path $tinyStrataSettingsWork $(if ($Backend -eq 'sycl') { 'runtime\ui-sycl\settings.json' } else { 'runtime\ui\settings.json' })
        if (Test-Path -LiteralPath $tinyStrataSettingsPath -PathType Leaf) {
            try {
                $tinyStrataSavedSettings = Get-Content -LiteralPath $tinyStrataSettingsPath -Raw | ConvertFrom-Json
                if (-not $PSBoundParameters.ContainsKey('ModelFamily')) {
                    $tinyStrataSavedFamily = [string]$tinyStrataSavedSettings.model_family
                    $ModelFamily = if ($Backend -eq 'sycl') { (Get-TinyStrataModelFamily -Name $tinyStrataSavedFamily -Backend sycl).Name } else { (Get-TinyStrataModelFamily -Name $tinyStrataSavedFamily).Name }
                }
                if (-not $PSBoundParameters.ContainsKey('UiPort') -and $tinyStrataSavedSettings.port -ge 1 -and $tinyStrataSavedSettings.port -le 65535) {
                    $UiPort = [int]$tinyStrataSavedSettings.port
                }
            } catch { } # Invalid selections use the normal supported default.
        }
    }
    $tinyStrataIntelForward = @{}
    if ($Backend -eq 'sycl' -or ($IntelRuntimeDirectory -and $Backend -eq 'auto') -or $PSBoundParameters.ContainsKey('IntelProfile')) { $tinyStrataIntelForward = @{ IntelRuntimeDirectory=$IntelRuntimeDirectory; IntelProfile=$IntelProfile; IntelProfileExplicit=$PSBoundParameters.ContainsKey('IntelProfile') } }
    elseif ($IntelRuntimeDirectory) { throw '-IntelRuntimeDirectory requires an Intel backend selection.' }
    if ($SelectBackend) { $tinyStrataIntelForward.SelectBackend = $true }
    if ($PSBoundParameters.ContainsKey('Vision')) { $tinyStrataIntelForward.Vision = $Vision }
    $doNotDownload = -not $DownloadModel -or $WithUI -or $SkipModelDownload
    Invoke-TinyStrataInstaller -SourceDirectory $SourceDir -WorkingDirectory $WorkDir -ApiPort $Port -DoNotStart $NoStart.IsPresent -DoNotDownload $doNotDownload -InspectOnly $CheckOnly.IsPresent -BuildAgain $Rebuild.IsPresent -RefreshSource $Update.IsPresent -Family $ModelFamily -Backend $Backend -HipDirectory $HipDirectory -HipArchitectures $HipArchitectures -IncludeUI $WithUI.IsPresent -UiPort $UiPort -Revision $SourceRevision -FamilyExplicit $PSBoundParameters.ContainsKey('ModelFamily') -UiPortExplicit $PSBoundParameters.ContainsKey('UiPort') @tinyStrataIntelForward
} finally {
    $ErrorActionPreference = $tinyStrataOldErrorAction
    [Net.ServicePointManager]::SecurityProtocol = $tinyStrataOldSecurityProtocol
}
