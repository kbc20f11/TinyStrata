#Requires -Version 5.1
# Build the WebView2 host. The installed Python runtime and GPU engines are reused.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [switch]$Test
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
    throw 'Install Visual Studio or Build Tools with Desktop development with C++ and the Windows SDK.'
}
$vcvars = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat
if (-not $vcvars) { throw 'The MSVC x64 build tools are missing.' }

$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$obj = [IO.Directory]::CreateDirectory((Join-Path $output 'native-obj')).FullName
# Cache the SDK only in the build tree. Verify the archive on every build,
# including offline rebuilds, and use only its C++ headers and x64 static loader.
$version = '1.0.4370.26'
$sha256 = '1C0DACAC84B70109B3FD42F90C53A0BA942ABC3A87590D7A4E0CCD86E4A06CF4'
$name = "microsoft.web.webview2.$version.nupkg"
$package = Join-Path $obj $name
if (-not [IO.File]::Exists($package)) {
    $url = "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$version/$name"
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$package.part" -TimeoutSec 120
    [IO.File]::Move("$package.part", $package)
}
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$stream = [IO.File]::OpenRead($package)
$hasher = [Security.Cryptography.SHA256]::Create()
try {
    $hash = [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '')
    if ($hash -ne $sha256) { throw "WebView2 SDK SHA-256 mismatch. Remove '$package' and retry." }
    $stream.Position = 0
    $archive = [IO.Compression.ZipArchive]::new($stream)
    try {
        foreach ($entry in 'include/WebView2.h', 'include/WebView2EnvironmentOptions.h', 'x64/WebView2LoaderStatic.lib') {
            $file = $archive.GetEntry("build/native/$entry")
            [IO.Compression.ZipFileExtensions]::ExtractToFile($file, (Join-Path $obj $file.Name), $true)
        }
    } finally {
        $archive.Dispose()
    }
} finally {
    $hasher.Dispose()
    $stream.Dispose()
}

# Use a relative, ASCII icon name even when the checkout is in a Unicode path.
Copy-Item -LiteralPath (Join-Path $repository 'ui\web\terminal-logo.ico') -Destination (Join-Path $obj 'native.ico') -Force
Set-Content -LiteralPath (Join-Path $obj 'native.rc') -Value '1 ICON "native.ico"' -Encoding Ascii

# Keep the Visual Studio environment local to the build process.
$build = [Diagnostics.ProcessStartInfo]::new($env:ComSpec)
$build.UseShellExecute = $false
$build.WorkingDirectory = $obj
$build.EnvironmentVariables['NATIVE_VCVARS'] = $vcvars
$build.EnvironmentVariables['NATIVE_SRC'] = Join-Path $repository 'ui\native'
$build.Arguments = '/d /v:off /c call "%NATIVE_VCVARS%" && rc.exe /nologo native.rc && ' +
    'cl.exe /nologo /std:c++17 /utf-8 /W4 /O2 /MT /EHsc /DUNICODE /D_UNICODE /DNOMINMAX /I. ' +
    '"%NATIVE_SRC%\main.cpp" "%NATIVE_SRC%\worker.cpp" native.res /Fe:..\TinyStrataNative.exe ' +
    '/link /SUBSYSTEM:WINDOWS WebView2LoaderStatic.lib user32.lib gdi32.lib ole32.lib shell32.lib shlwapi.lib advapi32.lib dwmapi.lib dxgi.lib'
if ($Test) {
    $build.EnvironmentVariables['WORKER_TEST'] = Join-Path $repository 'tests\native-desktop-worker.cpp'
    $build.Arguments += ' && cl.exe /nologo /std:c++17 /utf-8 /W4 /MT /EHsc "%WORKER_TEST%" worker.obj' +
        ' /Fe:worker-test.exe && worker-test.exe'
}
$process = [Diagnostics.Process]::Start($build)
try {
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "WebView2 host build failed (exit code $($process.ExitCode))." }
} finally {
    $process.Dispose()
}
Write-Output (Join-Path $output 'TinyStrataNative.exe')
