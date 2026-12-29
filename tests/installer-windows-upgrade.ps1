#Requires -Version 5.1
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Compiler)

$ErrorActionPreference = 'Stop'
$compilerPath = (Resolve-Path -LiteralPath $Compiler).Path
$source = Join-Path (Split-Path -Parent $PSScriptRoot) 'installer\installed-runtime.iss'
$parent = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).Path
$scratch = Join-Path $parent ('tinystrata-setup-upgrade-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($scratch)

function New-FixtureFile([string]$Path) {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Path))
    [IO.File]::WriteAllText($Path, '')
}

function New-FixtureRuntime([string]$Name, [string]$Backend, [bool]$Desktop = $false) {
    $root = Join-Path $scratch $Name
    New-FixtureFile (Join-Path $root 'python\python.exe')
    New-FixtureFile (Join-Path $root 'TinyStrata\run.py')
    if ($Desktop) {
        New-FixtureFile (Join-Path $root 'launch-ui.ps1')
        New-FixtureFile (Join-Path $root 'TinyStrata\portable_ui.py')
    } else {
        New-FixtureFile (Join-Path $root 'start-api.cmd')
    }
    if ($Backend -eq 'cuda') {
        New-FixtureFile (Join-Path $root 'TinyStrata-work\build\tinystrata-gemma4.exe')
    } else {
        New-FixtureFile (Join-Path $root 'TinyStrata\package-runtime.json')
        $portable = @{ hip = 'portable_hip.py'; sycl = 'portable_intel.py' }[$Backend]
        New-FixtureFile (Join-Path $root "TinyStrata\$portable")
        $backendDir = @{ hip = 'build-hip'; sycl = 'intel-stages' }[$Backend]
        [void][IO.Directory]::CreateDirectory((Join-Path $root "TinyStrata-work\$backendDir"))
    }
    return $root
}

try {
    $desktop = Join-Path $scratch 'desktop'
    $programs = Join-Path $scratch 'programs'
    $fresh = Join-Path $scratch 'fresh'
    $powershell = Join-Path ([Environment]::SystemDirectory) 'WindowsPowerShell\v1.0\powershell.exe'
    # Cross code pages even on a Japanese Windows runner.
    $ui = New-FixtureRuntime ('利用者の選択 ' + [char]0x05D0 + '\TinyStrata') cuda $true
    $cuda = New-FixtureRuntime 'previous CUDA folder' cuda
    $unrelated = New-FixtureRuntime 'another CUDA folder' cuda
    $hip = New-FixtureRuntime 'local\TinyStrata Radeon API Beta' hip
    $bundled = New-FixtureRuntime 'Host\runtime\bundled\tinystrata' cuda

    # WScript.Shell loses non-ANSI paths before Save. Use the installer's
    # IShellLinkW helper for the filename, target, directory and arguments.
    & {
        . (Join-Path (Split-Path -Parent $PSScriptRoot) 'install.ps1') -BuildHelpersOnly
        Initialize-TinyStrataShellLink
    }
    function New-FixtureLink([string]$Path, [string]$Target, [string]$Root, [string]$Arguments = '') {
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Path))
        [TinyStrata.WindowsShellLink]::Save($Path, $Target, $Arguments, $Root, '', '', 0)
    }

    $uiArgs = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + (Join-Path $ui 'launch-ui.ps1') + '"'
    New-FixtureLink (Join-Path $desktop 'TinyStrata.lnk') $powershell $ui $uiArgs
    $legacyGroup = Join-Path $programs 'TinyStrata CUDA API (Beta)'
    $obsolete = Join-Path $legacyGroup 'TinyStrata API（ベータ）を起動.lnk'
    $custom = Join-Path $legacyGroup 'TinyStrata API（試験用）を起動.lnk'
    $distinct = Join-Path $legacyGroup 'TinyStrata other (Beta).lnk'
    New-FixtureLink $obsolete (Join-Path $cuda 'start-api.cmd') $cuda
    New-FixtureLink $custom (Join-Path $cuda 'start-api.cmd') $cuda
    New-FixtureLink $distinct (Join-Path $unrelated 'start-api.cmd') $unrelated
    New-FixtureLink (Join-Path $desktop 'TinyStrata API.lnk') (Join-Path $bundled 'start-api.cmd') $bundled
    $oldEnglish = Join-Path $scratch 'english\Start TinyStrata API.lnk'
    $oldUnrelated = Join-Path $scratch 'english\Start TinyStrata CUDA API.lnk'
    $current = Join-Path $scratch 'english\TinyStrata APIを起動.lnk'
    New-FixtureLink $oldEnglish (Join-Path $cuda 'start-api.cmd') $cuda
    New-FixtureLink $oldUnrelated (Join-Path $unrelated 'start-api.cmd') $unrelated
    New-FixtureLink $current (Join-Path $cuda 'start-api.cmd') $cuda
    New-FixtureLink (Join-Path $scratch 'english\TinyStrata Chat.lnk') $powershell $ui $uiArgs
    New-FixtureLink (Join-Path $scratch 'japanese\TinyStrata チャット.lnk') $powershell $ui $uiArgs

    $native = New-FixtureRuntime ('WebView2 配布先 ' + [char]0x05D0) hip $true
    New-FixtureFile (Join-Path $native 'TinyStrataNative.exe')
    New-FixtureLink (Join-Path $scratch 'native\TinyStrata.lnk') (Join-Path $native 'TinyStrataNative.exe') $native
    # Duplicate links to one install are safe. Distinct installs in the same
    # folder, or a different default install alongside a shortcut, are not.
    New-FixtureLink (Join-Path $programs 'TinyStrata\TinyStrata.lnk') $powershell $ui $uiArgs
    New-FixtureLink (Join-Path $scratch 'ambiguous\TinyStrata.lnk') $powershell $ui $uiArgs
    $otherUi = New-FixtureRuntime 'another desktop' cuda $true
    New-FixtureLink (Join-Path $scratch 'ambiguous\TinyStrata チャット.lnk') $powershell $otherUi ($uiArgs.Replace($ui, $otherUi))
    $null = New-FixtureRuntime 'second\TinyStrata Desktop' cuda $true
    $intel = New-FixtureRuntime 'local\TinyStrata Desktop' sycl $true
    New-FixtureFile (Join-Path $intel 'TinyStrata-work\build\tinystrata-gemma4.exe')
    New-FixtureFile (Join-Path $intel 'TinyStrata-work\build-hip\tinystrata-gemma4.exe')
    New-FixtureLink (Join-Path $desktop 'TinyStrata APIを起動.lnk') (Join-Path $bundled 'start-api.cmd') $bundled
    $fixture = @'
[Setup]
AppName=TinyStrata installer path test
AppVersion=1
Uninstallable=no
PrivilegesRequired=lowest
DefaultDirName={tmp}
OutputBaseFilename=installed-runtime-test

[Code]
#include "__SOURCE__"

function LocateRuntime(const LocalData, DesktopFolder, Programs, PowerShell, Backend: String;
  Desktop: Boolean): String;
var
  UniqueInstall: Boolean;
begin
  Result := LocateRuntimeChecked(LocalData, DesktopFolder, Programs, PowerShell, Backend, Desktop, UniqueInstall);
end;

function Checked(const Data, Desktop, Programs, Shell, Backend: String; Ui: Boolean): String;
var
  Unique: Boolean;
begin
  Result := LocateRuntimeChecked(Data, Desktop, Programs, Shell, Backend, Ui, Unique);
  if Unique then
    Result := 'auto ' + Result;
end;

function InitializeSetup: Boolean;
var
  Root, Local, Desktop, Programs, Shell, Previous, Empty: String;
  Lines: TArrayOfString;
begin
  Root := AddBackslash(ExpandConstant('{param:FIXTURE|}'));
  Local := Root + 'local';
  Desktop := Root + 'desktop';
  Programs := Root + 'programs';
  Shell := ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe');
  Previous := Root + 'previous CUDA folder';
  Empty := Root + 'empty';
  SetArrayLength(Lines, 21);
  Lines[0] := LocateRuntime(Root + 'fresh', Root + 'empty', Root + 'empty', Shell, 'cuda', True);
  Lines[1] := LocateRuntime(Root + 'fresh', Root + 'empty', Root + 'empty', Shell, 'cuda', False);
  Lines[2] := LocateRuntime(Local, Desktop, Programs, Shell, 'cuda', True);
  Lines[3] := LocateRuntime(Local, Desktop, Programs, Shell, 'cuda', False);
  Lines[4] := LocateRuntime(Local, Desktop, Programs, Shell, 'hip', False);
  Lines[5] := LocateRuntime(Local, Desktop, Programs, Shell, 'sycl', False);
  Lines[6] := ShortcutInstallRoot(Desktop + '\TinyStrata API.lnk', Shell, 'cuda', False);
  Lines[13] := Checked(Local, Desktop, Programs, Shell, 'cuda', True);
  Lines[14] := Checked(Local, Desktop, Programs, Shell, 'cuda', False);
  Lines[15] := Checked(Local, Desktop, Programs, Shell, 'sycl', True);
  Lines[16] := Checked(Local, Root + 'native', Programs, Shell, 'hip', True);
  Lines[17] := Checked(Local, Root + 'ambiguous', Empty, Shell, 'cuda', True);
  Lines[18] := Checked(Root + 'second', Desktop, Programs, Shell, 'cuda', True);
  Lines[19] := Checked(Local, Root + 'english', Empty, Shell, 'cuda', False);
  Lines[20] := Checked(Local, Desktop, Empty, Shell, 'cuda', False);
  if LegacyApiLinks(Programs + '\TinyStrata CUDA API (Beta)', Previous, 'cuda', True) then
    Lines[7] := 'removed';
  Lines[8] := FindShortcutInstall(Root + 'english', Shell, 'cuda', True);
  Lines[9] := FindShortcutInstall(Root + 'japanese', Shell, 'cuda', True);
  if LegacyApiLinks(Root + 'english', Previous, 'cuda', False) and FileExists(Root + 'english\Start TinyStrata API.lnk') and
     LegacyApiLinks(Root + 'english', Previous, 'cuda', True) then
    Lines[10] := 'migrated';
  if CanWriteApiLink(Root + 'english\TinyStrata APIを起動.lnk', Previous, 'cuda') and
     not CanWriteApiLink(Root + 'english\TinyStrata APIを起動.lnk', Root + 'another CUDA folder', 'cuda') and
     CanWriteApiLink(Root + 'japanese\TinyStrata APIを起動.lnk', Previous, 'cuda') then
    Lines[11] := 'protected';
  Lines[12] := LocateRuntime(Local, Root + 'native', Programs, Shell, 'hip', True);
  SaveStringsToUTF8File(Root + 'result.txt', Lines, False);
  Result := False;
end;
'@
    $iss = Join-Path $scratch 'fixture.iss'
    [IO.File]::WriteAllText($iss, $fixture.Replace('__SOURCE__', $source), [Text.UTF8Encoding]::new($true))
    & $compilerPath /Qp "/O$scratch" $iss
    if ($LASTEXITCODE -ne 0) { throw 'Could not compile the installer path test.' }
    Start-Process -FilePath (Join-Path $scratch 'installed-runtime-test.exe') -ArgumentList @('/VERYSILENT', '/SUPPRESSMSGBOXES', "/FIXTURE=`"$scratch`"") -WindowStyle Hidden -Wait
    $actual = [IO.File]::ReadAllLines((Join-Path $scratch 'result.txt'))
    $expected = @((Join-Path $fresh 'TinyStrata Desktop'), (Join-Path $fresh 'TinyStrata CUDA API'),
                  $ui, $cuda, $hip, (Join-Path $scratch 'local\TinyStrata Intel API'), '', 'removed', $ui, $ui, 'migrated', 'protected', $native,
                  "auto $ui", "auto $cuda", "auto $intel", "auto $native", $ui, $ui, $unrelated, (Join-Path $scratch 'local\TinyStrata CUDA API'))
    if (($actual -join "`n") -cne ($expected -join "`n")) {
        throw "Installer location results differ. Expected [$($expected -join '; ')], got [$($actual -join '; ')]."
    }
    if ((Test-Path -LiteralPath $obsolete) -or -not (Test-Path -LiteralPath $distinct) -or
        -not (Test-Path -LiteralPath $custom)) {
        throw 'Legacy shortcut migration must preserve custom labels and unrelated links.'
    }
    if ((Test-Path -LiteralPath $oldEnglish) -or -not (Test-Path -LiteralPath $oldUnrelated) -or
        -not (Test-Path -LiteralPath $current)) {
        throw 'The migration must remove only the obsolete English link for this installation.'
    }
    Write-Output 'Installer upgrade location and shortcut checks passed.'
} finally {
    $resolved = (Resolve-Path -LiteralPath $scratch).Path
    if (($resolved -eq $scratch) -and ([IO.Path]::GetDirectoryName($resolved) -eq $parent) -and
        ([IO.Path]::GetFileName($resolved) -match '^tinystrata-setup-upgrade-[a-f0-9]{32}$')) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
