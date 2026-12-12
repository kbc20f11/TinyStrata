#Requires -Version 5.1
# Build only the Win32 client. The installed Python runtime and GPU engines are reused.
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
    'cl.exe /nologo /std:c++17 /utf-8 /W4 /O2 /MT /EHsc /DUNICODE /D_UNICODE /DNOMINMAX ' +
    '"%NATIVE_SRC%\main.cpp" "%NATIVE_SRC%\worker.cpp" native.res /Fe:..\TinyStrataNative.exe ' +
    '/link /SUBSYSTEM:WINDOWS user32.lib gdi32.lib comctl32.lib dwmapi.lib advapi32.lib'
if ($Test) {
    $build.EnvironmentVariables['WORKER_TEST'] = Join-Path $repository 'tests\native-desktop-worker.cpp'
    $build.Arguments += ' && cl.exe /nologo /std:c++17 /utf-8 /W4 /MT /EHsc "%WORKER_TEST%" worker.obj' +
        ' /Fe:worker-test.exe && worker-test.exe'
}
$process = [Diagnostics.Process]::Start($build)
try {
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { throw "Win32 UI build failed (exit code $($process.ExitCode))." }
} finally {
    $process.Dispose()
}
Write-Output (Join-Path $output 'TinyStrataNative.exe')
