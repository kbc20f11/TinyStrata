#ifdef DesktopUi
#define KitName "TinyStrata UI"
#else
#define KitName "TinyStrata API"
#endif
#ifndef SetupVersion
#define SetupVersion "1.0.0.0"
#endif
#ifndef SetupFileVersion
#define SetupFileVersion "1.0.0.0"
#endif
#ifndef RuntimeZip
#define RuntimeZip ""
#endif
#ifndef RuntimeUrl
#define RuntimeUrl ""
#endif
#ifndef RuntimeSha256
#define RuntimeSha256 ""
#endif
#ifndef RuntimeBytes
#define RuntimeBytes 0
#endif
#ifndef RuntimeUnpackedBytes
#define RuntimeUnpackedBytes 0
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
ShowLanguageDialog=no
DisableWelcomePage=no
DisableStartupPrompt=yes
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
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Messages]
#ifdef DesktopUi
japanese.WelcomeLabel1=TinyStrata UI
japanese.WelcomeLabel2=TinyStrataのチャット画面と、お使いのGPUに合ったランタイムをインストールします。%n%n導入後にモデル管理からモデルを追加できます。
#else
japanese.WelcomeLabel1=TinyStrata API
japanese.WelcomeLabel2=お使いのGPUに合ったランタイムをインストールします。%n%nモデルは導入後にクライアントから追加できます。
#endif

[CustomMessages]
japanese.DetectedGpu=検出したGPU：%1
japanese.RuntimeBackend=ランタイム：%1
japanese.BundleFolderRequired=同梱ランタイムのフォルダーを指定してください。
japanese.BundleCudaOnly=同梱版はNVIDIA CUDA向けです。%1のインストールには別のフォルダーを指定してください。
japanese.DownloadSummary=インストール時に必要なファイルをダウンロードします。
japanese.DownloadSummarySize=インストール時に必要なファイルをダウンロードします（約%1 MB）。
japanese.HipSdkDownload=必要に応じてAMDからHIPランタイム（約1.3 GB）もダウンロードします。
japanese.LocalSummary=使用するインストール用ファイル：%1
japanese.LocalRequired=このテスト版では %1 が必要です。Actionsから取得したファイルを展開し、中にあるZIPを選んでください。
japanese.LocalRequiredSilent=続けるには /ZIP でインストール用ファイル %1 を指定してください。
#ifdef CudaIntelOnly
japanese.UnsupportedGpu=対応するGPUが見つかりません。この版はNVIDIA CUDAとIntel Arc B390に対応しています。Radeonをお使いの場合は正式版をご利用ください。
japanese.InvalidBackend=/BACKEND には cuda または sycl を指定してください。
japanese.RadeonUnavailable=この版はRadeonに対応していません。インストール済みのTinyStrataは変更されません。Radeonでは正式版をご利用ください。
#else
japanese.UnsupportedGpu=対応するGPUが見つかりません。グラフィックスドライバーがインストールされているか確認してください。対応GPUはNVIDIA CUDA、AMD Radeon RDNA 4、Intel Arc B390です。
japanese.InvalidBackend=/BACKEND には cuda、hip、sycl のいずれかを指定してください。
#endif
japanese.PackageUnavailable=このセットアップには%1のパッケージがありません。TinyStrataのリリースページから、お使いのGPUに合うセットアップとパッケージを入手してください。
japanese.DiskSpaceRequired=インストール先のドライブに少なくとも %1 MB の空き容量を確保してください。
japanese.DiskSpaceSummary=ランタイムのインストールに約 %1 MB の空き容量が必要です。
japanese.HipDiskSpaceSummary=ランタイムと一時ファイルに約 %1 MB の空き容量が必要です。
japanese.ChooseLocalPackage=インストール用ファイルを選択…
japanese.ChangeLocalPackage=ファイルを変更…
japanese.LocalTitle=インストール用ファイルを選択
japanese.LocalFilter=TinyStrataのインストール用ファイル
#ifdef DesktopUi
japanese.DownloadTitle=TinyStrataをダウンロード中
japanese.DownloadDescription=チャット画面とGPU用のファイルをGitHubから取得しています。
#else
japanese.DownloadTitle=ランタイムをダウンロード中
japanese.DownloadDescription=お使いのGPU用のパッケージをGitHubから取得しています。
#endif
japanese.DownloadCancelled=ランタイムのダウンロードをキャンセルしました。
japanese.DownloadError=ダウンロードできませんでした。インターネット接続を確認して、もう一度お試しください。
japanese.PreparingTitle=ランタイムをインストール中
japanese.InstallDestination=インストール先
japanese.PreparingDescription=ZIPを検証・展開し、APIの起動を確認しています。
japanese.UpdatingTitle={#KitName} を更新しています
japanese.UpdatingDescription=モデル、設定、チャット履歴はそのまま引き継ぎます。
japanese.UpdateExpand=更新ファイルを確認して展開しています
japanese.UpdateRuntime=GPU用のファイルを準備しています
japanese.UpdateProbe=新しいバージョンの起動を確認しています
#ifdef DesktopUi
japanese.UpdateWait=TinyStrataのウィンドウを閉じると、自動で更新を続けます。
#else
japanese.UpdateWait=このフォルダーのAPIを終了すると、自動で更新を続けます。
#endif
japanese.UpdateStop=更新を中止
japanese.UpdateCancelled=更新を中止しました。現在のバージョンを引き続き使用できます。
japanese.UpdateSwitch=新しいバージョンに切り替えています
japanese.UpdateRestart=TinyStrataを再起動しています
japanese.UpdateInvalid=更新ファイルまたはインストール先を確認できません。アプリから更新をやり直してください。
japanese.MissingZip=選んだファイルが見つかりません。ファイルを選び直してください。
japanese.BadZip=選んだファイルはこのセットアップと一致しません。%1 を選んでください。
japanese.InstallError=ランタイムをインストールできませんでした。詳細はセットアップのログを確認してください。%n%1
japanese.UseUiSetup=チャット版の更新には TinyStrataUISetup.exe を使用してください。
japanese.SeparateFolder=インストール先に別のアプリ、異なるGPU用のランタイム、または別の種類のTinyStrataがあります。空のフォルダーを選んでください。
japanese.RepairRequired=更新を完了できませんでした。元のセットアップをもう一度実行して修復してください。詳細はログを確認してください。%n%1
#ifdef DesktopUi
japanese.RuntimeBusy=TinyStrataのウィンドウを閉じてから、もう一度更新してください。
#else
japanese.RuntimeBusy=このフォルダを使用中のアプリを終了してから、更新してください。
#endif
japanese.StartName=TinyStrata APIを起動
japanese.StartBackendName=TinyStrata %1 APIを起動
japanese.DesktopTask=デスクトップにショートカットを作る
#ifdef DesktopUi
japanese.UiDestinationRequired=TinyStrataデスクトップ版のインストール先を選んでください。
japanese.StopUi=TinyStrataを終了
#endif

[Files]
Source: "install-runtime.ps1"; Flags: dontcopy
#ifdef DesktopUi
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
Name: "{group}\{code:GetUiStartName}"; Filename: "{app}\TinyStrataNative.exe"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-ui.ico"; Check: CanWriteUiStartLink
Name: "{userdesktop}\{code:GetUiDesktopName}"; Filename: "{app}\TinyStrataNative.exe"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-ui.ico"; Tasks: desktopicon; Check: CanWriteUiDesktopLink
#else
Name: "{group}\{code:GetStartName}"; Filename: "{app}\start-api.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-api.ico"; Check: CanWriteApiStartLink
Name: "{userdesktop}\{code:GetStartName}"; Filename: "{app}\start-api.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-api.ico"; Check: CanWriteApiDesktopLink
#endif

#ifdef DesktopUi
[Run]
Filename: "{app}\TinyStrataNative.exe"; WorkingDir: "{app}"; Flags: nowait; Check: RestartAfterUpdate
#endif

[Code]
var
  LocalPackageLinks: TNewLinkLabel;
  DownloadPage: TDownloadWizardPage;
  InstallProgress: TOutputMarqueeProgressWizardPage;
  UpdateProgress: TOutputProgressWizardPage;
  StopUpdate: TNewButton;
  QuickUpdate, UpdateStarted, KeepDesktopIcon, AppUpdate: Boolean;
  UpdateTarget, CancelFile: String;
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
#ifdef CudaIntelOnly
      { Keep Radeon for the rejection message, but prefer either supported adapter. }
      if Priority = 2 then begin
        Result := 'hip';
        Priority := 0;
      end;
#endif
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
#ifdef CudaIntelOnly
  if (Backend = 'hip') or (RequestedBackend = 'hip') then begin
    BackendError := CustomMessage('RadeonUnavailable');
    Exit;
  end;
#endif
  if RequestedBackend <> '' then
    Backend := RequestedBackend;

  if Backend = 'cuda' then begin
    BackendName := 'NVIDIA CUDA';
    PackageZip := '{#RuntimeZip}';
    PackageUrl := '{#RuntimeUrl}';
    PackageSha256 := '{#RuntimeSha256}';
    PackageBytes := {#RuntimeBytes};
    PackageUnpackedBytes := {#RuntimeUnpackedBytes};
#ifndef CudaIntelOnly
  end else if Backend = 'hip' then begin
    BackendName := 'AMD HIP';
    PackageZip := '{#HipRuntimeZip}';
    PackageUrl := '{#HipRuntimeUrl}';
    PackageSha256 := '{#HipRuntimeSha256}';
    PackageBytes := {#HipRuntimeBytes};
    PackageUnpackedBytes := {#HipRuntimeUnpackedBytes};
#endif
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

#ifdef CudaIntelOnly
function InitializeSetup: Boolean;
begin
  ConfigureBackend;
  Result := BackendError = '';
  if not Result then begin
    Log(BackendError);
    SuppressibleMsgBox(BackendError, mbError, MB_OK, IDOK);
  end;
end;
#endif

function DetectRuntimeFolder(var UniqueInstall: Boolean): String;
begin
  ConfigureBackend;
  { Uninstallable=no leaves no Inno installation directory in the registry. }
  Result := LocateRuntimeChecked(ExpandConstant('{localappdata}'), ExpandConstant('{userdesktop}'),
    ExpandConstant('{userprograms}'), ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Backend,
#ifdef DesktopUi
    True, UniqueInstall);
#else
    False, UniqueInstall);
#endif
end;

function GetDefaultRuntimeFolder(Param: String): String;
var
  UniqueInstall: Boolean;
begin
  Result := DetectRuntimeFolder(UniqueInstall);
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
    if (Mode = '') and not Result then
      Result := (CompareText(Link.TargetPath, ExpandConstant('{app}\TinyStrataNative.exe')) = 0) and
        (Link.Arguments = '');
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
    Result := 'TinyStrata チャット';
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
  Result := (not QuickUpdate or KeepDesktopIcon) and
    CanWriteUiLink(ExpandConstant('{userdesktop}\{code:GetUiDesktopName}'), '');
end;

function CanWriteUiStartLink: Boolean;
begin
  Result := CanWriteUiLink(ExpandConstant('{group}\{code:GetUiStartName}'), '');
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
  if IsOwnedUiShortcut(ExpandConstant('{userdesktop}\{code:GetUiDesktopName}.lnk'), '') then begin
    RemoveOwnedUiShortcut(ExpandConstant('{userdesktop}\TinyStrata UI (Beta).lnk'), '');
    RemoveOwnedUiShortcut(ExpandConstant('{userdesktop}\TinyStrata Chat.lnk'), '');
    if GetUiDesktopName('') = 'TinyStrata' then
      RemoveOwnedUiShortcut(ExpandConstant('{userdesktop}\TinyStrata チャット.lnk'), '');
  end;
  if IsOwnedUiShortcut(ExpandConstant('{group}\{code:GetUiStartName}.lnk'), '') then begin
    RemoveOwnedUiShortcut(ExpandConstant('{group}\TinyStrata UI (Beta).lnk'), '');
    RemoveOwnedUiShortcut(PreviousGroup + '\TinyStrata UI (Beta).lnk', '');
    RemoveOwnedUiShortcut(ExpandConstant('{group}\TinyStrata Chat.lnk'), '');
    if GetUiStartName('') = 'TinyStrata' then
      RemoveOwnedUiShortcut(ExpandConstant('{group}\TinyStrata チャット.lnk'), '');
  end;
  if IsOwnedUiShortcut(ExpandConstant('{group}\{code:GetUiStartName}.lnk'), '') then begin
    RemoveOwnedUiShortcut(ExpandConstant('{group}\{cm:StopUi}.lnk'), 'stop');
    RemoveOwnedUiShortcut(ExpandConstant('{group}\Stop TinyStrata.lnk'), 'stop');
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

function IsHostAppFolder(const Root: String): Boolean;
begin
  Result := DirExists(AddBackslash(Root) + 'runtime\tinystrata') or
    DirExists(AddBackslash(Root) + 'runtime\bundled\tinystrata');
end;

function IsStandaloneInstall: Boolean;
var
  Target: String;
begin
  Target := RemoveBackslashUnlessRoot(WizardDirValue);
  Result := (ExpandConstant('{param:BUNDLED|0}') <> '1') and not IsBundledRuntimePath(Target);
end;

#ifndef DesktopUi
function CanWriteApiStartLink: Boolean;
begin
  Result := IsStandaloneInstall and CanWriteApiLink(ExpandConstant('{group}\{code:GetStartName}.lnk'),
    RemoveBackslashUnlessRoot(WizardDirValue), Backend);
end;

function CanWriteApiDesktopLink: Boolean;
var
  Root: String;
begin
  Root := RemoveBackslashUnlessRoot(WizardDirValue);
  Result := IsStandaloneInstall and CanWriteApiLink(ExpandConstant('{userdesktop}\{code:GetStartName}.lnk'), Root, Backend)
    and (WizardIsTaskSelected('desktopicon') or LegacyApiLinks(ExpandConstant('{userdesktop}'), Root, Backend, False));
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


procedure StopUpdateClick(Sender: TObject);
begin
  if SaveStringToFile(CancelFile, 'cancel', False) then
    StopUpdate.Enabled := False;
end;

#ifdef DesktopUi
function RestartAfterUpdate: Boolean;
begin
  Result := AppUpdate and QuickUpdate;
end;

function OpenReadyEvent(Access: DWORD; Inherit: Boolean; Name: String): THandle;
  external 'OpenEventW@kernel32.dll stdcall';
function SignalReadyEvent(EventHandle: THandle): Boolean;
  external 'SetEvent@kernel32.dll stdcall';
function CloseReadyEvent(EventHandle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function NotifyReady: Boolean;
var
  Name, Prefix: String;
  I: Integer;
  EventHandle: THandle;
begin
  Result := False;
  Name := ExpandConstant('{param:READYEVENT|}');
  Prefix := 'Local\TinyStrataUpdate-';
  if (Pos(Prefix, Name) <> 1) or (Length(Name) > 60) then Exit;
  for I := Length(Prefix) + 1 to Length(Name) do
    if Pos(Name[I], '0123456789-') = 0 then Exit;
  EventHandle := OpenReadyEvent($0002, False, Name);
  if EventHandle = 0 then Exit;
  Result := SignalReadyEvent(EventHandle);
  CloseReadyEvent(EventHandle);
end;
#endif

procedure ConfigureUpdate;
var
  UniqueInstall: Boolean;
begin
  { The host pins its own installation and the cache for this exact release. }
#ifdef DesktopUi
  AppUpdate := ExpandConstant('{param:APPUPDATE|0}') = '1';
#endif
  if WizardSilent or (BackendError <> '') or (PackageUrl = '') or (SelectedZip <> '') or
     (ExpandConstant('{param:LOADINF|}') <> '') or
     (ExpandConstant('{param:BUNDLED|0}') <> '0') or (ExpandConstant('{param:TASKS|}') <> '') or
     (ExpandConstant('{param:MERGETASKS|}') <> '') then
    Exit;
  if AppUpdate then begin
    UpdateTarget := RemoveBackslashUnlessRoot(WizardDirValue);
    if (ExpandConstant('{param:DIR|}') = '') or not IsStandaloneInstall or
       (CompareText(ExpandConstant('{srcexe}'), AddBackslash(UpdateTarget) +
         'TinyStrata-work\runtime\ui\updates\v{#SetupVersion}\TinyStrataUISetup.exe') <> 0) then
      Exit;
    UniqueInstall := IsInstalledRuntime(UpdateTarget, Backend, True);
  end else begin
    if ExpandConstant('{param:DIR|}') <> '' then Exit;
    UpdateTarget := DetectRuntimeFolder(UniqueInstall);
  end;
  if not UniqueInstall or IsHostAppFolder(UpdateTarget) or
     (CompareText(RemoveBackslashUnlessRoot(WizardDirValue), UpdateTarget) <> 0) then
    Exit;
  QuickUpdate := True;
  Log('Updating existing installation: ' + UpdateTarget);
#ifdef DesktopUi
  { Do not restore a desktop shortcut the user removed. }
  KeepDesktopIcon := CompareText(FindShortcutInstall(ExpandConstant('{userdesktop}'),
    ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Backend, True), UpdateTarget) = 0;
#endif
  CancelFile := ExpandConstant('{tmp}\cancel-update');
  UpdateProgress := CreateOutputProgressPage(CustomMessage('UpdatingTitle'), CustomMessage('UpdatingDescription'));
  StopUpdate := TNewButton.Create(UpdateProgress);
  StopUpdate.Parent := UpdateProgress.Surface;
  StopUpdate.Caption := CustomMessage('UpdateStop');
  StopUpdate.Top := UpdateProgress.ProgressBar.Top + UpdateProgress.ProgressBar.Height + ScaleY(20);
  StopUpdate.Width := ScaleX(110);
  StopUpdate.Height := WizardForm.CancelButton.Height;
  StopUpdate.Visible := False;
  StopUpdate.OnClick := @StopUpdateClick;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := QuickUpdate and ((PageID = wpWelcome) or (PageID = wpSelectDir) or
    (PageID = wpSelectTasks) or (PageID = wpFinished));
end;

function EnableWindow(Wnd: HWND; Enable: Boolean): Boolean;
  external 'EnableWindow@user32.dll stdcall';

procedure UpdateStep(const Name: String; Step: Integer);
begin
  { ExecAndLogOutput disables the parent window. Allow cancellation only
    while waiting for the old process, never during the actual switch. }
  if Name = 'UpdateWait' then
    EnableWindow(WizardForm.Handle, True)
  else if StopUpdate.Visible then
    EnableWindow(WizardForm.Handle, False);
  StopUpdate.Visible := Name = 'UpdateWait';
  UpdateProgress.SetText(CustomMessage(Name), '');
  UpdateProgress.SetProgress(Step, 5);
  Log('Update stage: ' + Name);
end;

procedure OnSetupOutput(const S: String; const Error, FirstLine: Boolean);
begin
  if not QuickUpdate or Error then
    Exit;
  if S = 'update:runtime' then UpdateStep('UpdateRuntime', 2)
  else if S = 'update:probe' then UpdateStep('UpdateProbe', 3)
  else if S = 'update:wait' then begin
#ifdef DesktopUi
    if AppUpdate and NotifyReady then
      UpdateStep('UpdateRestart', 4)
    else
#endif
      UpdateStep('UpdateWait', 4);
  end
  else if S = 'update:switch' then UpdateStep('UpdateSwitch', 4)
  else if S = 'update:done' then UpdateProgress.SetProgress(5, 5);
end;

procedure InitializeWizard;
var
  NeededBytes: Int64;
  SpaceMessage: String;
begin
  ConfigureBackend;
  SelectedZip := ExpandConstant('{param:ZIP|}');
  ConfigureUpdate;
  if AppUpdate and not QuickUpdate then
    RaiseException(CustomMessage('UpdateInvalid'));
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
  if QuickUpdate then
    DownloadPage := CreateDownloadPage(CustomMessage('UpdatingTitle'), CustomMessage('DownloadDescription'), nil)
  else
    DownloadPage := CreateDownloadPage(CustomMessage('DownloadTitle'), CustomMessage('DownloadDescription'), nil);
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
  if QuickUpdate and (CurPageID = wpReady) and not UpdateStarted then begin
    { Inno always visits Ready when all preceding pages are skipped. Advance
      after the window is shown, once only, so errors cannot trigger a retry. }
    UpdateStarted := True;
    WizardForm.PageNameLabel.Caption := CustomMessage('UpdatingTitle');
    WizardForm.PageDescriptionLabel.Caption := CustomMessage('UpdatingDescription');
    WizardForm.ReadyLabel.Visible := False;
    WizardForm.ReadyMemo.Visible := False;
    WizardForm.NextButton.Caption := '更新';
    PostMessage(WizardForm.NextButton.Handle, $00F5, 0, 0);
  end else if CurPageID = wpReady then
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
  ExitCode, Line: Integer;
begin
  NeedsRestart := False;
  Result := BackendError;
  if Result <> '' then
    Exit;
  Target := RemoveBackslashUnlessRoot(WizardDirValue);
  if QuickUpdate and (CompareText(Target, UpdateTarget) <> 0) then begin
    Result := CustomMessage('SeparateFolder');
    Exit;
  end;
#ifdef DesktopUi
  if not IsStandaloneInstall or IsHostAppFolder(Target) then begin
    Result := CustomMessage('UiDestinationRequired');
    Exit;
  end;
#else
  if (Backend <> 'cuda') and not IsStandaloneInstall then begin
    Result := FmtMessage(CustomMessage('BundleCudaOnly'), [BackendName]);
    Exit;
  end;
  if ((ExpandConstant('{param:BUNDLED|0}') = '1') and
      (CompareText(Target, GetDefaultRuntimeFolder('')) = 0)) or
      IsHostAppFolder(Target) then begin
    Result := CustomMessage('BundleFolderRequired');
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
  if AppUpdate then
    SelectedZip := AddBackslash(ExtractFileDir(ExpandConstant('{srcexe}'))) + PackageZip;
  NeededBytes := PackageUnpackedBytes;
#ifdef DesktopUi
  NeededBytes := NeededBytes + {#UiPackageUnpackedBytes};
  if not AppUpdate and (CompareText(InstallDrive, ExtractFileDrive(ExpandConstant('{tmp}'))) = 0) then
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
  if AppUpdate then begin
    UiArchive := AddBackslash(ExtractFileDir(Archive)) + '{#UiPackageZip}';
    if not FileExists(UiArchive) then begin
      Result := CustomMessage('MissingZip');
      Exit;
    end;
  end else begin
    UiArchive := ExpandConstant('{tmp}\') + '{#UiPackageZip}';
    DownloadPage.Add('{#UiPackageUrl}', '{#UiPackageZip}', '{#UiPackageSha256}');
    DownloadRequired := True;
  end;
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

  if QuickUpdate then begin
    UpdateProgress.Show;
    UpdateStep('UpdateExpand', 1);
  end else begin
    InstallProgress.SetText(CustomMessage('InstallDestination'), Target);
    InstallProgress.Show;
    InstallProgress.Animate;
  end;
  try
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
    if AppUpdate then
      Params := Params + ' -UpdateSetup ' + AddQuotes(ExpandConstant('{srcexe}'));
#endif
    if QuickUpdate then
      Params := Params + ' -UpdateCancelFile ' + AddQuotes(CancelFile);
    if not ExecAndLogOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
      ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, ExitCode, @OnSetupOutput) then begin
      Log(SysErrorMessage(ExitCode));
      Result := FmtMessage(CustomMessage('InstallError'), [ExpandConstant('{log}')]);
    end else if ExitCode <> 0 then begin
      Result := FmtMessage(CustomMessage('InstallError'), [ExpandConstant('{log}')]);
      if LoadStringsFromFile(StatusPath, StatusLines) and (GetArrayLength(StatusLines) > 0) then begin
        { Keep the helper's diagnostic details in the setup log. }
        for Line := 0 to GetArrayLength(StatusLines) - 1 do
          Log(StatusLines[Line]);
        if StatusLines[0] = 'Update cancelled.' then
          Result := CustomMessage('UpdateCancelled')
        else if Pos('An application is using this folder', StatusLines[0]) = 1 then
          Result := CustomMessage('RuntimeBusy')
        else if Pos('Update this desktop installation', StatusLines[0]) = 1 then
          Result := CustomMessage('UseUiSetup')
        else if (Pos('Choose a separate', StatusLines[0]) = 1) or (Pos('Choose an empty folder', StatusLines[0]) = 1) then
          Result := CustomMessage('SeparateFolder')
        else if (Pos('repair', StatusLines[0]) > 0) or (Pos('update marker', StatusLines[0]) > 0) then
          Result := FmtMessage(CustomMessage('RepairRequired'), [ExpandConstant('{log}')]);
      end;
    end;
    if Result <> '' then
      Log(Result);
  finally
    if QuickUpdate then
      UpdateProgress.Hide
    else
      InstallProgress.Hide;
  end;
end;
