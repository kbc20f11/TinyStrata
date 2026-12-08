#ifdef DesktopUi
#define KitName "TinyStrata UI"
#else
#define KitName "TinyStrata API"
#endif
#ifndef SetupVersion
#define SetupVersion "2026.12.3.6"
#endif
#ifndef SetupFileVersion
#define SetupFileVersion "2026.12.3.6"
#endif
#ifndef RuntimeZip
#define RuntimeZip "TinyStrata-api-windows-x64-cuda-beta-ac8199f.zip"
#endif
#ifndef RuntimeUrl
#define RuntimeUrl "https://github.com/kbc20f11/TinyStrata/releases/download/windows-api-cuda-beta-20261203/" + RuntimeZip
#endif
#ifndef RuntimeSha256
#define RuntimeSha256 "138e4d3b62462d12002ed20747b5f5dfd55b221c8e15604a6bdc187e869d8fa0"
#endif
#ifndef RuntimeBytes
#define RuntimeBytes 691622199
#endif
#ifndef RuntimeUnpackedBytes
#define RuntimeUnpackedBytes 1020928751
#endif
#define HipSdkTemporaryBytes 3221225472

#ifndef HipRuntimeZip
#define HipRuntimeZip ""
#endif
#ifndef HipRuntimeUrl
#define HipRuntimeUrl ""
#endif
#ifndef HipRuntimeSha256
#define HipRuntimeSha256 ""
#endif
#ifndef HipRuntimeBytes
#define HipRuntimeBytes 0
#endif
#ifndef HipRuntimeUnpackedBytes
#define HipRuntimeUnpackedBytes 0
#endif

#ifndef IntelRuntimeZip
#define IntelRuntimeZip ""
#endif
#ifndef IntelRuntimeUrl
#define IntelRuntimeUrl ""
#endif
#ifndef IntelRuntimeSha256
#define IntelRuntimeSha256 ""
#endif
#ifndef IntelRuntimeBytes
#define IntelRuntimeBytes 0
#endif
#ifndef IntelRuntimeUnpackedBytes
#define IntelRuntimeUnpackedBytes 0
#endif

[Setup]
#ifdef DesktopUi
AppId={{D7B87E35-9B04-4904-9FB7-314E480E6470}
#else
AppId={{E3180469-CB5E-4207-8D15-275FAC780B94}
#endif
AppName={#KitName}
AppVersion={#SetupVersion}
AppVerName={#KitName}
AppPublisher=TinyStrata
AppPublisherURL=https://github.com/kbc20f11/TinyStrata
VersionInfoVersion={#SetupFileVersion}
DefaultDirName={code:GetDefaultRuntimeFolder}
DefaultGroupName={code:GetDefaultGroupName}
DisableWelcomePage=no
DisableDirPage=no
DisableProgramGroupPage=yes
AllowNoIcons=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible and not arm64
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Uninstallable=no
UsePreviousGroup=no
UsePreviousAppDir=no
CloseApplications=no
RestartApplications=no
OutputDir=output
#ifdef DesktopUi
OutputBaseFilename=TinyStrataUISetup
#else
OutputBaseFilename=TinyStrataSetup
#endif
SetupIconFile=..\ui\web\terminal-logo.ico
SetupLogging=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Messages]
#ifdef DesktopUi
english.WelcomeLabel1=TinyStrata UI
japanese.WelcomeLabel1=TinyStrata UI
english.WelcomeLabel2=Setup installs TinyStrata chat and the runtime for your GPU.%n%nAdd models from Model Management after installation.
japanese.WelcomeLabel2=TinyStrataのチャット画面と、お使いのGPUに合ったランタイムをインストールします。%n%n導入後にモデル管理からモデルを追加できます。
#else
english.WelcomeLabel1=TinyStrata API
japanese.WelcomeLabel1=TinyStrata API
english.WelcomeLabel2=Setup installs the runtime for your GPU.%n%nYou can add models later through your client.
japanese.WelcomeLabel2=お使いのGPUに合ったランタイムをインストールします。%n%nモデルは導入後にクライアントから追加できます。
#endif

[CustomMessages]
english.AvitoDestinationHint=Choose the installation folder. To update AVITO's bundled API, select AVITO's runtime\tinystrata folder.
japanese.AvitoDestinationHint=インストール先を選んでください。AVITO同梱版を更新する場合は、AVITOの runtime\tinystrata を指定します。
english.DetectedGpu=Detected GPU: %1
japanese.DetectedGpu=検出したGPU：%1
english.RuntimeBackend=Runtime: %1
japanese.RuntimeBackend=ランタイム：%1
english.AvitoFolderRequired=Select the AVITO runtime folder, such as AVITO\runtime\tinystrata.
japanese.AvitoFolderRequired=AVITO\runtime\tinystrata など、AVITOのランタイムフォルダーを選んでください。
english.AvitoCudaOnly=AVITO bundles the NVIDIA CUDA runtime. Choose a separate folder to install %1.
japanese.AvitoCudaOnly=AVITO同梱版はNVIDIA CUDA向けです。%1のインストールには別のフォルダーを指定してください。
english.DownloadSummary=Setup will download the required files.
japanese.DownloadSummary=インストール時に必要なファイルをダウンロードします。
english.DownloadSummarySize=Setup will download the required files (about %1 MB).
japanese.DownloadSummarySize=インストール時に必要なファイルをダウンロードします（約%1 MB）。
english.HipSdkDownload=Setup may also download the HIP runtime directly from AMD (about 1.3 GB).
japanese.HipSdkDownload=必要に応じてAMDからHIPランタイム（約1.3 GB）もダウンロードします。
english.LocalSummary=Installer package: %1
japanese.LocalSummary=使用するインストール用ファイル：%1
english.LocalRequired=This test setup requires %1. Extract the runtime ZIP from the Actions download and select that ZIP here.
japanese.LocalRequired=このテスト版では %1 が必要です。Actionsから取得したファイルを展開し、中にあるZIPを選んでください。
english.LocalRequiredSilent=Pass the installer package %1 with /ZIP to continue.
japanese.LocalRequiredSilent=続けるには /ZIP でインストール用ファイル %1 を指定してください。
english.UnsupportedGpu=Setup could not find a supported GPU. Check that the graphics driver is installed. Supported GPUs include NVIDIA CUDA, AMD Radeon RDNA 4, and Intel Arc B390.
japanese.UnsupportedGpu=対応するGPUが見つかりません。グラフィックスドライバーがインストールされているか確認してください。対応GPUはNVIDIA CUDA、AMD Radeon RDNA 4、Intel Arc B390です。
english.InvalidBackend=The /BACKEND option accepts cuda, hip, or sycl.
japanese.InvalidBackend=/BACKEND には cuda、hip、sycl のいずれかを指定してください。
english.PackageUnavailable=This installer has no %1 package. Get a setup and package for your GPU from TinyStrata Releases.
japanese.PackageUnavailable=このセットアップには%1のパッケージがありません。TinyStrataのリリースページから、お使いのGPUに合うセットアップとパッケージを入手してください。
english.IntelCatalogError=Setup could not verify the current Intel package. Check your internet connection or use the matching offline ZIP with /ZIP.
japanese.IntelCatalogError=現在のIntelパッケージを検証できませんでした。インターネット接続を確認するか、このセットアップに対応するZIPを /ZIP で指定してください。
english.DiskSpaceRequired=Free up at least %1 MB on the installation drive before continuing.
japanese.DiskSpaceRequired=インストール先のドライブに少なくとも %1 MB の空き容量を確保してください。
english.DiskSpaceSummary=The installed runtime needs about %1 MB of disk space.
japanese.DiskSpaceSummary=ランタイムのインストールに約 %1 MB の空き容量が必要です。
english.HipDiskSpaceSummary=Setup needs about %1 MB free for the runtime and temporary files.
japanese.HipDiskSpaceSummary=ランタイムと一時ファイルに約 %1 MB の空き容量が必要です。
english.ChooseLocalPackage=Select installer package…
japanese.ChooseLocalPackage=インストール用ファイルを選択…
english.ChangeLocalPackage=Choose a different file…
japanese.ChangeLocalPackage=ファイルを変更…
english.LocalTitle=Select the installer package
japanese.LocalTitle=インストール用ファイルを選択
english.LocalFilter=TinyStrata installer package
japanese.LocalFilter=TinyStrataのインストール用ファイル
#ifdef DesktopUi
english.DownloadTitle=Downloading TinyStrata
japanese.DownloadTitle=TinyStrataをダウンロード中
english.DownloadDescription=Downloading the chat and GPU packages from GitHub.
japanese.DownloadDescription=チャット画面とGPU用のファイルをGitHubから取得しています。
#else
english.DownloadTitle=Downloading the runtime
japanese.DownloadTitle=ランタイムをダウンロード中
english.DownloadDescription=Downloading the package for your GPU from GitHub.
japanese.DownloadDescription=お使いのGPU用のパッケージをGitHubから取得しています。
#endif
english.DownloadCancelled=The runtime download was cancelled.
japanese.DownloadCancelled=ランタイムのダウンロードをキャンセルしました。
english.DownloadError=The download failed. Check your internet connection and try again.
japanese.DownloadError=ダウンロードできませんでした。インターネット接続を確認して、もう一度お試しください。
english.PreparingTitle=Installing the runtime
japanese.PreparingTitle=ランタイムをインストール中
english.PreparingDescription=Verifying and unpacking the package, then checking API startup.
japanese.PreparingDescription=ZIPを検証・展開し、APIの起動を確認しています。
english.MissingZip=The selected file could not be found. Choose it again.
japanese.MissingZip=選んだファイルが見つかりません。ファイルを選び直してください。
english.BadZip=The file does not match this installer. Choose %1.
japanese.BadZip=選んだファイルはこのセットアップと一致しません。%1 を選んでください。
english.InstallError=The runtime could not be installed.
japanese.InstallError=ランタイムをインストールできませんでした。
#ifdef DesktopUi
english.RuntimeBusy=Close TinyStrata from the Start menu, then try the update again.
japanese.RuntimeBusy=スタートメニューからTinyStrataを終了して、更新をやり直してください。
#else
english.RuntimeBusy=Close TinyStrata and AVITO before updating this folder.
japanese.RuntimeBusy=このフォルダを使用中のTinyStrataまたはAVITOを終了してから、更新してください。
#endif
english.StartName=Start TinyStrata API
japanese.StartName=TinyStrata APIを起動
english.StartBackendName=Start TinyStrata %1 API
japanese.StartBackendName=TinyStrata %1 APIを起動
english.DesktopTask=Create a desktop shortcut
japanese.DesktopTask=デスクトップにショートカットを作る
#ifdef DesktopUi
english.UiDestinationRequired=Choose a folder for the TinyStrata desktop app.
japanese.UiDestinationRequired=TinyStrataデスクトップ版のインストール先を選んでください。
english.StopUi=Stop TinyStrata
japanese.StopUi=TinyStrataを終了
#endif

[Files]
Source: "install-runtime.ps1"; Flags: dontcopy
#ifdef IntelOnlineCatalog
Source: "resolve-intel-runtime.ps1"; Flags: dontcopy
#endif
#ifdef DesktopUi
Source: "launch-ui.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\ui\web\terminal-logo.ico"; DestDir: "{app}"; DestName: "tinystrata-ui.ico"; Flags: ignoreversion
#else
Source: "start-api.cmd"; DestDir: "{app}"; Flags: ignoreversion; Check: IsStandaloneInstall
Source: "..\ui\web\terminal-logo.ico"; DestDir: "{app}"; DestName: "tinystrata-api.ico"; Flags: ignoreversion; Check: IsStandaloneInstall
#endif

[Tasks]
#ifdef DesktopUi
Name: "desktopicon"; Description: "{cm:DesktopTask}"
#else
Name: "desktopicon"; Description: "{cm:DesktopTask}"; Flags: unchecked; Check: IsStandaloneInstall
#endif

[Icons]
#ifdef DesktopUi
Name: "{group}\{code:GetUiStartName}"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "{code:UiShortcutArgs}"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-ui.ico"; Flags: runminimized; Check: CanWriteUiStartLink
Name: "{userdesktop}\{code:GetUiDesktopName}"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "{code:UiShortcutArgs}"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-ui.ico"; Flags: runminimized; Tasks: desktopicon; Check: CanWriteUiDesktopLink
Name: "{group}\{cm:StopUi}"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "{code:UiShortcutArgs|stop}"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-ui.ico"; Flags: runminimized; Check: CanWriteUiStopLink
#else
Name: "{group}\{code:GetStartName}"; Filename: "{app}\start-api.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-api.ico"; Check: IsStandaloneInstall
Name: "{userdesktop}\{code:GetStartName}"; Filename: "{app}\start-api.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-api.ico"; Check: CanWriteApiDesktopLink
#endif

[Code]
var
  LocalPackageLinks: TNewLinkLabel;
  DownloadPage: TDownloadWizardPage;
  InstallProgress: TOutputMarqueeProgressWizardPage;
  SelectedZip, GpuName: String;
  Backend, BackendName, BackendError, PackageZip, PackageUrl, PackageSha256: String;
  PackageBytes, PackageUnpackedBytes: Int64;
  BackendConfigured: Boolean;
  ReadyDir, ReadyTasks, ReadySpace, ReadyNewLine: String;

#include "installed-runtime.iss"

function AdapterPriority(const PciId: String): Integer;
begin
  Result := 0;
  if Pos('PCI\VEN_10DE&', PciId) = 1 then
    Result := 3
  { Navi 48 (gfx1201) and Navi 44 (gfx1200) use the same HIP package. }
  else if (Pos('PCI\VEN_1002&DEV_7550&', PciId) = 1) or
          (Pos('PCI\VEN_1002&DEV_7551&', PciId) = 1) or
          (Pos('PCI\VEN_1002&DEV_7590&', PciId) = 1) then
    Result := 2
  else if Pos('PCI\VEN_8086&DEV_B082&', PciId) = 1 then
    Result := 1;
end;

function DetectBackend: String;
var
  Locator, Service, Adapters, Adapter: Variant;
  Index, Priority, BestPriority: Integer;
  PciId, Name: String;
begin
  Result := '';
  BestPriority := 0;
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Adapters := Service.ExecQuery('SELECT Name, PNPDeviceID FROM Win32_VideoController WHERE PNPDeviceID IS NOT NULL');
    for Index := 0 to Adapters.Count - 1 do begin
      Adapter := Adapters.ItemIndex(Index);
      PciId := Adapter.PNPDeviceID;
      Name := Adapter.Name;
      Priority := AdapterPriority(UpperCase(PciId) + '&');
      if (GpuName = '') or (Priority > BestPriority) then
        GpuName := Name;
      if Priority > BestPriority then
        BestPriority := Priority;
    end;
  except
    Log('Could not query the display adapter: ' + GetExceptionMessage);
  end;
  case BestPriority of
    3: Result := 'cuda';
    2: Result := 'hip';
    1: Result := 'sycl';
  end;
end;

procedure ConfigureBackend;
var
  RequestedBackend: String;
begin
  if BackendConfigured then
    Exit;
  BackendConfigured := True;
  Backend := DetectBackend;
  RequestedBackend := LowerCase(Trim(ExpandConstant('{param:BACKEND|}')));
  if RequestedBackend <> '' then
    Backend := RequestedBackend;

  if Backend = 'cuda' then begin
    BackendName := 'NVIDIA CUDA';
    PackageZip := '{#RuntimeZip}';
    PackageUrl := '{#RuntimeUrl}';
    PackageSha256 := '{#RuntimeSha256}';
    PackageBytes := {#RuntimeBytes};
    PackageUnpackedBytes := {#RuntimeUnpackedBytes};
  end else if Backend = 'hip' then begin
    BackendName := 'AMD HIP';
    PackageZip := '{#HipRuntimeZip}';
    PackageUrl := '{#HipRuntimeUrl}';
    PackageSha256 := '{#HipRuntimeSha256}';
    PackageBytes := {#HipRuntimeBytes};
    PackageUnpackedBytes := {#HipRuntimeUnpackedBytes};
  end else if Backend = 'sycl' then begin
    BackendName := 'Intel SYCL';
    PackageZip := '{#IntelRuntimeZip}';
    PackageUrl := '{#IntelRuntimeUrl}';
    PackageSha256 := '{#IntelRuntimeSha256}';
    PackageBytes := {#IntelRuntimeBytes};
    PackageUnpackedBytes := {#IntelRuntimeUnpackedBytes};
  end else if RequestedBackend <> '' then
    BackendError := CustomMessage('InvalidBackend')
  else
    BackendError := CustomMessage('UnsupportedGpu');

  if (BackendError = '') and ((PackageZip = '') or (Length(PackageSha256) <> 64)) then
    BackendError := FmtMessage(CustomMessage('PackageUnavailable'), [BackendName]);
  Log('Selected runtime: ' + Backend + ' (display adapter: ' + GpuName + ')');
end;

function GetDefaultRuntimeFolder(Param: String): String;
begin
  ConfigureBackend;
  { Uninstallable=no leaves no Inno installation directory in the registry. }
  Result := LocateRuntime(ExpandConstant('{localappdata}'), ExpandConstant('{userdesktop}'),
    ExpandConstant('{userprograms}'), ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Backend,
#ifdef DesktopUi
    True);
#else
    False);
#endif
end;

function GetDefaultGroupName(Param: String): String;
begin
#ifdef DesktopUi
  Result := 'TinyStrata';
#else
  ConfigureBackend;
  Result := ApiGroupName(Backend);
#endif
end;

#ifdef DesktopUi
function UiShortcutArgs(Mode: String): String;
begin
  Result := UiLauncherArgs(ExpandConstant('{app}'), Mode);
end;

function IsOwnedUiShortcut(const Path, Mode: String): Boolean;
var
  Shell, Link: Variant;
begin
  Result := False;
  if not FileExists(Path) then
    Exit;
  try
    Shell := CreateOleObject('WScript.Shell');
    Link := Shell.CreateShortcut(Path);
    Result := (CompareText(Link.TargetPath, ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe')) = 0) and
      (CompareText(Link.Arguments, UiShortcutArgs(Mode)) = 0);
  except
    Log('Could not verify shortcut ownership: ' + Path);
  end;
end;

function CanWriteUiLink(const BasePath, Mode: String): Boolean;
begin
  Result := (not FileExists(BasePath + '.lnk') and not DirExists(BasePath + '.lnk')) or
    IsOwnedUiShortcut(BasePath + '.lnk', Mode);
end;

function GetUiLinkName(const Folder: String): String;
begin
  Result := 'TinyStrata';
  if not CanWriteUiLink(AddBackslash(Folder) + Result, '') then
    Result := 'TinyStrata Chat';
end;

function GetUiDesktopName(Param: String): String;
begin
  Result := GetUiLinkName(ExpandConstant('{userdesktop}'));
end;

function GetUiStartName(Param: String): String;
begin
  Result := GetUiLinkName(ExpandConstant('{group}'));
end;

function CanWriteUiDesktopLink: Boolean;
begin
  Result := CanWriteUiLink(ExpandConstant('{userdesktop}\{code:GetUiDesktopName}'), '');
end;

function CanWriteUiStartLink: Boolean;
begin
  Result := CanWriteUiLink(ExpandConstant('{group}\{code:GetUiStartName}'), '');
end;

function CanWriteUiStopLink: Boolean;
begin
  Result := CanWriteUiLink(ExpandConstant('{group}\{cm:StopUi}'), 'stop');
end;

procedure RemoveOwnedUiShortcut(const Path, Mode: String);
begin
  if IsOwnedUiShortcut(Path, Mode) then
    DeleteFile(Path);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  PreviousGroup: String;
begin
  if CurStep <> ssPostInstall then
    Exit;
  PreviousGroup := ExpandConstant('{userprograms}\TinyStrata UI (Beta)');
  { Only remove old links after their replacements exist. }
  if IsOwnedUiShortcut(ExpandConstant('{userdesktop}\{code:GetUiDesktopName}.lnk'), '') then
    RemoveOwnedUiShortcut(ExpandConstant('{userdesktop}\TinyStrata UI (Beta).lnk'), '');
  if IsOwnedUiShortcut(ExpandConstant('{userdesktop}\TinyStrata.lnk'), '') then
    RemoveOwnedUiShortcut(ExpandConstant('{userdesktop}\TinyStrata Chat.lnk'), '');
  if IsOwnedUiShortcut(ExpandConstant('{group}\{code:GetUiStartName}.lnk'), '') then begin
    RemoveOwnedUiShortcut(ExpandConstant('{group}\TinyStrata UI (Beta).lnk'), '');
    RemoveOwnedUiShortcut(PreviousGroup + '\TinyStrata UI (Beta).lnk', '');
  end;
  if IsOwnedUiShortcut(ExpandConstant('{group}\TinyStrata.lnk'), '') then
    RemoveOwnedUiShortcut(ExpandConstant('{group}\TinyStrata Chat.lnk'), '');
  if IsOwnedUiShortcut(ExpandConstant('{group}\{cm:StopUi}.lnk'), 'stop') then begin
    RemoveOwnedUiShortcut(ExpandConstant('{group}\Stop TinyStrata UI.lnk'), 'stop');
    RemoveOwnedUiShortcut(ExpandConstant('{group}\TinyStrata UIを終了.lnk'), 'stop');
    RemoveOwnedUiShortcut(PreviousGroup + '\Stop TinyStrata UI.lnk', 'stop');
    RemoveOwnedUiShortcut(PreviousGroup + '\TinyStrata UIを終了.lnk', 'stop');
  end;
  RemoveDir(PreviousGroup);
end;
#endif

#ifndef DesktopUi
function GetStartName(Param: String): String;
begin
  if Backend = 'hip' then
    Result := FmtMessage(CustomMessage('StartBackendName'), ['Radeon'])
  else if Backend = 'sycl' then
    Result := FmtMessage(CustomMessage('StartBackendName'), ['Intel'])
  else
    Result := CustomMessage('StartName');
end;
#endif

function IsStandaloneInstall: Boolean;
var
  Target: String;
begin
  Target := RemoveBackslashUnlessRoot(WizardDirValue);
  Result := (ExpandConstant('{param:AVITO|0}') <> '1') and not IsBundledRuntimePath(Target);
end;

#ifndef DesktopUi
function CanWriteApiDesktopLink: Boolean;
begin
  Result := IsStandaloneInstall and (WizardIsTaskSelected('desktopicon') or
    LegacyApiLinks(ExpandConstant('{userdesktop}'), RemoveBackslashUnlessRoot(WizardDirValue), Backend, False));
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Root, Group, Desktop, LegacyGroup: String;
begin
  if (CurStep <> ssPostInstall) or not IsStandaloneInstall then
    Exit;
  Root := RemoveBackslashUnlessRoot(ExpandConstant('{app}'));
  Group := ExpandConstant('{group}');
  Desktop := ExpandConstant('{userdesktop}');
  if CompareText(ShortcutInstallRoot(AddBackslash(Group) + GetStartName('') + '.lnk', '', Backend, False), Root) = 0 then begin
    LegacyGroup := ExpandConstant('{userprograms}\') + ApiGroupName(Backend) + ' (Beta)';
    LegacyApiLinks(Group, Root, Backend, True);
    LegacyApiLinks(LegacyGroup, Root, Backend, True);
    RemoveDir(LegacyGroup);
    if ApiGroupName(Backend) <> 'TinyStrata API' then begin
      LegacyGroup := ExpandConstant('{userprograms}\TinyStrata API (Beta)');
      LegacyApiLinks(LegacyGroup, Root, Backend, True);
      RemoveDir(LegacyGroup);
    end;
  end;
  if CompareText(ShortcutInstallRoot(AddBackslash(Desktop) + GetStartName('') + '.lnk', '', Backend, False), Root) = 0 then
    LegacyApiLinks(Desktop, Root, Backend, True);
end;
#endif

function ReadySummary: String;
var
  PackageSummary: String;
  DownloadBytes: Int64;
begin
  DownloadBytes := PackageBytes;
#ifdef DesktopUi
  DownloadBytes := DownloadBytes + {#UiPackageBytes};
#endif
  Result := ReadyDir + ReadyNewLine + ReadyNewLine;
  if BackendError <> '' then
    PackageSummary := BackendError
  else if SelectedZip <> '' then
    PackageSummary := FmtMessage(CustomMessage('LocalSummary'), [ExtractFileName(SelectedZip)])
  else if PackageUrl = '' then
    PackageSummary := FmtMessage(CustomMessage('LocalRequired'), [PackageZip])
  else if DownloadBytes > 0 then
    PackageSummary := FmtMessage(CustomMessage('DownloadSummarySize'), [IntToStr((DownloadBytes + 500000) div 1000000)])
  else
    PackageSummary := CustomMessage('DownloadSummary');
  Result := Result + ReadySpace + PackageSummary;
  if (Backend = 'hip') and (BackendError = '') then
    Result := Result + ReadyNewLine + ReadySpace + CustomMessage('HipSdkDownload');
  if GpuName <> '' then
    Result := Result + ReadyNewLine + ReadySpace + FmtMessage(CustomMessage('DetectedGpu'), [GpuName]);
  if BackendName <> '' then
    Result := Result + ReadyNewLine + ReadySpace + FmtMessage(CustomMessage('RuntimeBackend'), [BackendName]);
  if ReadyTasks <> '' then
    Result := Result + ReadyNewLine + ReadyNewLine + ReadyTasks;
end;

procedure UpdateLocalPackageLinks;
var
  Caption: String;
begin
  if SelectedZip <> '' then
    Caption := CustomMessage('ChangeLocalPackage')
  else
    Caption := CustomMessage('ChooseLocalPackage');
  LocalPackageLinks.Caption := '<a id="choose">' + Caption + '</a>';
  LocalPackageLinks.AdjustHeight;
end;

procedure UpdateReadyAction;
begin
  if not WizardSilent then
    WizardForm.NextButton.Enabled := (BackendError = '') and
      ((SelectedZip <> '') or (PackageUrl <> ''));
end;

procedure LocalPackageLinkClick(Sender: TObject; const Link: String; LinkType: TSysLinkType);
var
  FileName: String;
begin
  FileName := SelectedZip;
  if not GetOpenFileName(CustomMessage('LocalTitle'), FileName, '',
    CustomMessage('LocalFilter') + ' (*.zip)|*.zip', 'zip') then
    Exit;
  SelectedZip := FileName;
  WizardForm.ReadyMemo.Lines.Text := ReadySummary;
  UpdateLocalPackageLinks;
  UpdateReadyAction;
end;

#ifdef IntelOnlineCatalog
function ResolveOnlineIntelPackage: Boolean;
var
  Helper, StatusPath, Params: String;
  StatusLines: TArrayOfString;
  ExitCode: Integer;
  Bytes, UnpackedBytes: Int64;
begin
  Result := False;
  try
    ExtractTemporaryFile('resolve-intel-runtime.ps1');
    Helper := ExpandConstant('{tmp}\resolve-intel-runtime.ps1');
    StatusPath := ExpandConstant('{tmp}\intel-catalog-status.txt');
    DeleteFile(StatusPath);
    Params := '-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File ' + AddQuotes(Helper) +
      ' -StatusFile ' + AddQuotes(StatusPath);
    if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
      ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, ExitCode) then begin
      Log('Could not start the Intel catalog resolver: ' + SysErrorMessage(ExitCode));
      Exit;
    end;
    if ExitCode <> 0 then begin
      Log('The Intel catalog resolver exited with code ' + IntToStr(ExitCode));
      Exit;
    end;
    if not LoadStringsFromFile(StatusPath, StatusLines) or (GetArrayLength(StatusLines) <> 5) then begin
      Log('The Intel catalog resolver did not return a package descriptor.');
      Exit;
    end;
    Bytes := StrToInt64Def(StatusLines[3], 0);
    UnpackedBytes := StrToInt64Def(StatusLines[4], 0);
    if (StatusLines[0] = '') or (StatusLines[1] = '') or (Length(StatusLines[2]) <> 64) or
      (Bytes <= 0) or (UnpackedBytes <= 0) then begin
      Log('The Intel catalog resolver returned an incomplete package descriptor.');
      Exit;
    end;
    PackageZip := StatusLines[0];
    PackageUrl := StatusLines[1];
    PackageSha256 := StatusLines[2];
    PackageBytes := Bytes;
    PackageUnpackedBytes := UnpackedBytes;
    Log('Selected approved Intel package: ' + PackageZip);
    Result := True;
  except
    Log('Could not read the approved Intel package: ' + GetExceptionMessage);
  end;
end;
#endif

procedure InitializeWizard;
var
  NeededBytes: Int64;
  SpaceMessage: String;
begin
  ConfigureBackend;
  SelectedZip := ExpandConstant('{param:ZIP|}');
#ifdef IntelOnlineCatalog
  if (Backend = 'sycl') and (BackendError = '') and (SelectedZip = '') then begin
    if not ResolveOnlineIntelPackage then
      BackendError := CustomMessage('IntelCatalogError');
  end;
#endif
#ifndef DesktopUi
  if Backend = 'cuda' then
    WizardForm.SelectDirBrowseLabel.Caption := CustomMessage('AvitoDestinationHint');
#endif
  NeededBytes := PackageUnpackedBytes;
#ifdef DesktopUi
  NeededBytes := NeededBytes + {#UiPackageUnpackedBytes};
#endif
  SpaceMessage := 'DiskSpaceSummary';
  if (Backend = 'hip') and (BackendError = '') then begin
    NeededBytes := NeededBytes + {#HipSdkTemporaryBytes};
    SpaceMessage := 'HipDiskSpaceSummary';
  end;
  if NeededBytes > 0 then
    WizardForm.DiskSpaceLabel.Caption := FmtMessage(CustomMessage(SpaceMessage), [IntToStr((NeededBytes + 999999) div 1000000)]);
  if (BackendError = '') and (PackageUrl = '') and not WizardSilent then begin
    LocalPackageLinks := TNewLinkLabel.Create(WizardForm);
    LocalPackageLinks.Parent := WizardForm.ReadyMemo.Parent;
    LocalPackageLinks.AutoSize := False;
    LocalPackageLinks.Left := WizardForm.ReadyMemo.Left;
    LocalPackageLinks.Width := WizardForm.ReadyMemo.Width;
    WizardForm.ReadyMemo.Height := WizardForm.ReadyMemo.Height - ScaleY(26);
    LocalPackageLinks.Top := WizardForm.ReadyMemo.Top + WizardForm.ReadyMemo.Height + ScaleY(8);
    LocalPackageLinks.Anchors := [akLeft, akRight, akBottom];
    LocalPackageLinks.OnLinkClick := @LocalPackageLinkClick;
    UpdateLocalPackageLinks;
  end;
  DownloadPage := CreateDownloadPage(CustomMessage('DownloadTitle'),
    CustomMessage('DownloadDescription'), nil);
  DownloadPage.ShowBaseNameInsteadOfUrl := True;
  InstallProgress := CreateOutputMarqueeProgressPage(CustomMessage('PreparingTitle'),
    CustomMessage('PreparingDescription'));
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  ReadyDir := MemoDirInfo;
  ReadyTasks := MemoTasksInfo;
  ReadySpace := Space;
  ReadyNewLine := NewLine;
  Result := ReadySummary;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpReady then
    UpdateReadyAction;
end;

function CheckLocalPackage(const Archive: String): String;
begin
  Result := CustomMessage('MissingZip');
  if not FileExists(Archive) then
    Exit;
  try
    if CompareText(GetSHA256OfFile(Archive), PackageSha256) <> 0 then
      Result := FmtMessage(CustomMessage('BadZip'), [PackageZip])
    else
      Result := '';
  except
    Log(GetExceptionMessage);
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Error: String;
begin
  Result := True;
  if (CurPageID <> wpReady) or WizardSilent then
    Exit;
  Error := BackendError;
  if Error = '' then begin
    if SelectedZip <> '' then
      Error := CheckLocalPackage(ExpandFileName(SelectedZip))
    else if PackageUrl = '' then
      Error := FmtMessage(CustomMessage('LocalRequired'), [PackageZip]);
  end;
  if Error <> '' then begin
    MsgBox(Error, mbError, MB_OK);
    Result := False;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Archive, Helper, StatusPath, Params, Target, InstallDrive: String;
#ifdef DesktopUi
  UiArchive: String;
#endif
  DownloadRequired: Boolean;
  NeededBytes, FreeBytes, TotalBytes: Int64;
  StatusLines: TArrayOfString;
  ExitCode: Integer;
begin
  NeedsRestart := False;
  Result := BackendError;
  if Result <> '' then
    Exit;
  Target := RemoveBackslashUnlessRoot(WizardDirValue);
#ifdef DesktopUi
  if not IsStandaloneInstall or FileExists(AddBackslash(Target) + 'AVITO.exe') then begin
    Result := CustomMessage('UiDestinationRequired');
    Exit;
  end;
#else
  if (Backend <> 'cuda') and not IsStandaloneInstall then begin
    Result := FmtMessage(CustomMessage('AvitoCudaOnly'), [BackendName]);
    Exit;
  end;
  if ((ExpandConstant('{param:AVITO|0}') = '1') and
      (CompareText(Target, GetDefaultRuntimeFolder('')) = 0)) or
      FileExists(AddBackslash(Target) + 'AVITO.exe') then begin
    Result := CustomMessage('AvitoFolderRequired');
    Exit;
  end;
#endif
  if (SelectedZip = '') and (PackageUrl = '') then begin
    if WizardSilent then
      Result := FmtMessage(CustomMessage('LocalRequiredSilent'), [PackageZip])
    else
      Result := FmtMessage(CustomMessage('LocalRequired'), [PackageZip]);
    Exit;
  end;
  InstallDrive := ExtractFileDrive(Target);
  NeededBytes := PackageUnpackedBytes;
#ifdef DesktopUi
  NeededBytes := NeededBytes + {#UiPackageUnpackedBytes};
  if CompareText(InstallDrive, ExtractFileDrive(ExpandConstant('{tmp}'))) = 0 then
    NeededBytes := NeededBytes + {#UiPackageBytes};
#endif
  if Backend = 'hip' then
    NeededBytes := NeededBytes + {#HipSdkTemporaryBytes};
  if (SelectedZip = '') and
      (CompareText(InstallDrive, ExtractFileDrive(ExpandConstant('{tmp}'))) = 0) then
    NeededBytes := NeededBytes + PackageBytes;
  if (NeededBytes > 0) and GetSpaceOnDisk64(AddBackslash(InstallDrive), FreeBytes, TotalBytes) and
      (FreeBytes < NeededBytes) then begin
    Result := FmtMessage(CustomMessage('DiskSpaceRequired'), [IntToStr((NeededBytes + 999999) div 1000000)]);
    Exit;
  end;
  DownloadRequired := SelectedZip = '';
  DownloadPage.Clear;
  if SelectedZip <> '' then begin
    Archive := ExpandFileName(SelectedZip);
    if not FileExists(Archive) then begin
      Result := CustomMessage('MissingZip');
      Exit;
    end;
  end else begin
    Archive := ExpandConstant('{tmp}\') + PackageZip;
    DownloadPage.Add(PackageUrl, PackageZip, PackageSha256);
  end;
#ifdef DesktopUi
  UiArchive := ExpandConstant('{tmp}\') + '{#UiPackageZip}';
  DownloadPage.Add('{#UiPackageUrl}', '{#UiPackageZip}', '{#UiPackageSha256}');
  DownloadRequired := True;
#endif
  if DownloadRequired then begin
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
      except
        Log(GetExceptionMessage);
        if DownloadPage.AbortedByUser then
          Result := CustomMessage('DownloadCancelled')
        else
          Result := CustomMessage('DownloadError');
        Exit;
      end;
    finally
      DownloadPage.Hide;
    end;
  end;

  InstallProgress.SetText(CustomMessage('PreparingDescription'), Target);
  InstallProgress.Show;
  try
    InstallProgress.Animate;
    if (SelectedZip <> '') and WizardSilent then begin
      Result := CheckLocalPackage(Archive);
      if Result <> '' then
        Exit;
    end;
    ExtractTemporaryFile('install-runtime.ps1');
    Helper := ExpandConstant('{tmp}\install-runtime.ps1');
    StatusPath := ExpandConstant('{tmp}\runtime-install-status.txt');
    DeleteFile(StatusPath);
    Params := '-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File ' + AddQuotes(Helper) +
      ' -Archive ' + AddQuotes(Archive) + ' -InstallRoot ' + AddQuotes(Target) +
      ' -Backend ' + Backend + ' -ExpectedSha256 ' + PackageSha256 + ' -StatusFile ' + AddQuotes(StatusPath);
#ifdef DesktopUi
    Params := Params + ' -UiArchive ' + AddQuotes(UiArchive) + ' -UiSha256 {#UiPackageSha256}';
#endif
    if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
      ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, ExitCode) then begin
      Result := CustomMessage('InstallError') + #13#10 + SysErrorMessage(ExitCode);
    end else if ExitCode <> 0 then begin
      Result := CustomMessage('InstallError');
      if LoadStringsFromFile(StatusPath, StatusLines) and (GetArrayLength(StatusLines) > 0) then begin
        if Pos('TinyStrata or AVITO is using this folder', StatusLines[0]) > 0 then
          Result := CustomMessage('RuntimeBusy')
        else
          Result := Result + #13#10 + StatusLines[0];
      end;
    end;
    if Result <> '' then
      Log(Result);
  finally
    InstallProgress.Hide;
  end;
end;
