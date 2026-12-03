#define KitName "TinyStrata CUDA API (Beta)"
#define RuntimeVersion "2026.12.3-beta.1"
#define RuntimeZip "TinyStrata-api-windows-x64-cuda-beta-ac8199f.zip"
#define RuntimeUrl "https://github.com/kbc20f11/TinyStrata/releases/download/windows-api-cuda-beta-20261203/" + RuntimeZip
#define RuntimeSha256 "138e4d3b62462d12002ed20747b5f5dfd55b221c8e15604a6bdc187e869d8fa0"
#define RuntimeUnpackedBytes 1020928751
#define DefaultRuntimeFolder "{localappdata}\TinyStrata CUDA API Beta"

[Setup]
AppId={{E3180469-CB5E-4207-8D15-275FAC780B94}
AppName={#KitName}
AppVersion={#RuntimeVersion}
AppVerName={#KitName}
AppPublisher=TinyStrata
AppPublisherURL=https://github.com/kbc20f11/TinyStrata
VersionInfoVersion=2026.12.3.1
DefaultDirName={#DefaultRuntimeFolder}
DefaultGroupName={#KitName}
DisableWelcomePage=no
DisableDirPage=no
DisableProgramGroupPage=yes
AllowNoIcons=yes
ExtraDiskSpaceRequired={#RuntimeUnpackedBytes}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible and not arm64
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Uninstallable=no
UsePreviousAppDir=no
CloseApplications=no
RestartApplications=no
OutputDir=output
OutputBaseFilename=TinyStrataSetup
SetupIconFile=..\ui\web\terminal-logo.ico
SetupLogging=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"

[Messages]
english.WelcomeLabel1=TinyStrata API (Beta)
japanese.WelcomeLabel1=TinyStrata API（ベータ）
english.WelcomeLabel2=For Windows x64 with NVIDIA CUDA.%n%nModels can be added later through your client.
japanese.WelcomeLabel2=Windows x64・NVIDIA CUDA向けです。%n%nモデルは導入後にクライアントから追加できます。

[CustomMessages]
english.DestinationHint=Choose the installation folder. To update AVITO's bundled API, select AVITO's runtime\tinystrata folder.
japanese.DestinationHint=インストール先を選んでください。AVITO同梱版を更新する場合は、AVITOの runtime\tinystrata を指定します。
english.SourceTitle=Runtime package
japanese.SourceTitle=ランタイムの取得
english.SourceDescription=Choose where to obtain the CUDA API package.
japanese.SourceDescription=CUDA APIパッケージの取得方法を選んでください。
english.PackageSummary=NVIDIA CUDA · Ampere (8.6), Ada (8.9), Blackwell (12.0)
japanese.PackageSummary=NVIDIA CUDA · Ampere（8.6）、Ada（8.9）、Blackwell（12.0）
english.DetectedGpu=Detected GPU: %1
japanese.DetectedGpu=検出したGPU：%1
english.AvitoFolderRequired=Select the AVITO runtime folder, such as AVITO\runtime\tinystrata.
japanese.AvitoFolderRequired=AVITO\runtime\tinystrata など、AVITOのランタイムフォルダーを選んでください。
english.OnlineChoice=Download from GitHub (692 MB)
japanese.OnlineChoice=GitHubからダウンロード（692 MB）
english.LocalChoice=Use a ZIP on this PC
japanese.LocalChoice=このPCにあるZIPを使う
english.LocalTitle=Select the downloaded ZIP
japanese.LocalTitle=ダウンロード済みのZIPを選択
english.LocalDescription=Choose the ZIP for this beta release.
japanese.LocalDescription=このベータ版のZIPファイルを選んでください。
english.LocalPrompt=ZIP file
japanese.LocalPrompt=ZIPファイル
english.LocalFilter=ZIP archives
japanese.LocalFilter=ZIPアーカイブ
english.SelectedSource=Runtime package
japanese.SelectedSource=ランタイムの取得元
english.DownloadTitle=Downloading the runtime
japanese.DownloadTitle=ランタイムをダウンロード中
english.DownloadDescription=Downloading the 692 MB CUDA package from GitHub.
japanese.DownloadDescription=GitHubから692 MBのCUDAパッケージを取得しています。
english.DownloadCancelled=The runtime download was cancelled.
japanese.DownloadCancelled=ランタイムのダウンロードをキャンセルしました。
english.DownloadError=Could not download the runtime. Retry or select the beta ZIP saved on this PC.
japanese.DownloadError=ランタイムをダウンロードできませんでした。再試行するか、このPCに保存したベータ版ZIPを選んでください。
english.PreparingTitle=Installing the runtime
japanese.PreparingTitle=ランタイムをインストール中
english.PreparingDescription=Verifying and unpacking the package, then checking API startup.
japanese.PreparingDescription=ZIPを検証・展開し、APIの起動を確認しています。
english.MissingZip=Select the beta ZIP file to continue.
japanese.MissingZip=ベータ版のZIPファイルを選んでください。
english.BadZip=The ZIP does not match this beta release. Select the original ZIP for this release.
japanese.BadZip=ZIPがこのベータ版と一致しません。このリリースの元のZIPを選んでください。
english.InstallError=The runtime could not be installed.
japanese.InstallError=ランタイムをインストールできませんでした。
english.RuntimeBusy=Close TinyStrata and AVITO before updating this folder.
japanese.RuntimeBusy=このフォルダを使用中のTinyStrataまたはAVITOを終了してから、更新してください。
english.StartName=Start TinyStrata API (Beta)
japanese.StartName=TinyStrata API（ベータ）を起動
english.DesktopTask=Create a desktop shortcut
japanese.DesktopTask=デスクトップにショートカットを作る

[Files]
Source: "install-runtime.ps1"; Flags: dontcopy
Source: "start-api.cmd"; DestDir: "{app}"; Flags: ignoreversion; Check: IsStandaloneInstall
Source: "..\ui\web\terminal-logo.ico"; DestDir: "{app}"; DestName: "tinystrata-api.ico"; Flags: ignoreversion; Check: IsStandaloneInstall

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopTask}"; Flags: unchecked; Check: IsStandaloneInstall

[Icons]
Name: "{group}\{cm:StartName}"; Filename: "{app}\start-api.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-api.ico"; Check: IsStandaloneInstall
Name: "{userdesktop}\{cm:StartName}"; Filename: "{app}\start-api.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\tinystrata-api.ico"; Tasks: desktopicon; Check: IsStandaloneInstall

[Code]
var
  SourcePage: TInputOptionWizardPage;
  ZipPage: TInputFileWizardPage;
  DownloadPage: TDownloadWizardPage;
  InstallProgress: TOutputMarqueeProgressWizardPage;
  CommandZip: String;

function DetectNvidiaGpu: String;
var
  Locator, Service, Adapters, Adapter: Variant;
begin
  Result := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Adapters := Service.ExecQuery('SELECT Name FROM Win32_VideoController WHERE PNPDeviceID LIKE ''%VEN_10DE%''');
    if Adapters.Count > 0 then begin
      Adapter := Adapters.ItemIndex(0);
      Result := Adapter.Name;
    end;
  except
    Log('Could not query the display adapter: ' + GetExceptionMessage);
  end;
end;

function EndsWithPath(const Path, Suffix: String): Boolean;
begin
  Result := (Length(Path) >= Length(Suffix)) and
    (CompareText(Copy(Path, Length(Path) - Length(Suffix) + 1, Length(Suffix)), Suffix) = 0);
end;

function IsStandaloneInstall: Boolean;
var
  Target: String;
begin
  Target := RemoveBackslashUnlessRoot(WizardDirValue);
  Result := (ExpandConstant('{param:AVITO|0}') <> '1') and
    not EndsWithPath(Target, '\runtime\tinystrata') and
    not EndsWithPath(Target, '\runtime\bundled\tinystrata');
end;

procedure InitializeWizard;
var
  Gpu, Summary: String;
begin
  CommandZip := ExpandConstant('{param:ZIP|}');
  WizardForm.SelectDirBrowseLabel.Caption := CustomMessage('DestinationHint');
  Summary := CustomMessage('PackageSummary');
  Gpu := DetectNvidiaGpu;
  if Gpu <> '' then
    Summary := Summary + #13#10 + FmtMessage(CustomMessage('DetectedGpu'), [Gpu]);
  SourcePage := CreateInputOptionPage(wpSelectDir, CustomMessage('SourceTitle'),
    CustomMessage('SourceDescription'), Summary, True, False);
  SourcePage.Add(CustomMessage('OnlineChoice'));
  SourcePage.Add(CustomMessage('LocalChoice'));
  SourcePage.SelectedValueIndex := 0;

  ZipPage := CreateInputFilePage(SourcePage.ID, CustomMessage('LocalTitle'),
    CustomMessage('LocalDescription'), '');
  ZipPage.Add(CustomMessage('LocalPrompt'), CustomMessage('LocalFilter') + ' (*.zip)|*.zip', 'zip');

  DownloadPage := CreateDownloadPage(CustomMessage('DownloadTitle'),
    CustomMessage('DownloadDescription'), nil);
  DownloadPage.ShowBaseNameInsteadOfUrl := True;
  InstallProgress := CreateOutputMarqueeProgressPage(CustomMessage('PreparingTitle'),
    CustomMessage('PreparingDescription'));
end;

function UsesLocalZip: Boolean;
begin
  Result := (CommandZip <> '') or (SourcePage.SelectedValueIndex = 1);
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := ((PageID = SourcePage.ID) and (CommandZip <> '')) or
    ((PageID = ZipPage.ID) and ((CommandZip <> '') or not UsesLocalZip));
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
var
  Source: String;
begin
  if CommandZip <> '' then
    Source := CommandZip
  else if UsesLocalZip then
    Source := ZipPage.Values[0]
  else
    Source := CustomMessage('OnlineChoice');
  Result := MemoDirInfo + NewLine + NewLine + CustomMessage('SelectedSource') + NewLine + Space + Source;
  if MemoTasksInfo <> '' then
    Result := Result + NewLine + NewLine + MemoTasksInfo;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Archive, Helper, StatusPath, Params, Target: String;
  StatusLines: TArrayOfString;
  ExitCode: Integer;
begin
  NeedsRestart := False;
  Result := '';
  Target := RemoveBackslashUnlessRoot(WizardDirValue);
  if ((ExpandConstant('{param:AVITO|0}') = '1') and
      (CompareText(Target, ExpandConstant('{#DefaultRuntimeFolder}')) = 0)) or
      FileExists(AddBackslash(Target) + 'AVITO.exe') then begin
    Result := CustomMessage('AvitoFolderRequired');
    Exit;
  end;
  if UsesLocalZip then begin
    if CommandZip <> '' then
      Archive := ExpandFileName(CommandZip)
    else
      Archive := ZipPage.Values[0];
    if not FileExists(Archive) then begin
      Result := CustomMessage('MissingZip');
      Exit;
    end;
  end else begin
    Archive := ExpandConstant('{tmp}\{#RuntimeZip}');
    DownloadPage.Clear;
    DownloadPage.Add('{#RuntimeUrl}', '{#RuntimeZip}', '{#RuntimeSha256}');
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
    if UsesLocalZip and (CompareText(GetSHA256OfFile(Archive), '{#RuntimeSha256}') <> 0) then begin
      Result := CustomMessage('BadZip');
      Exit;
    end;
    ExtractTemporaryFile('install-runtime.ps1');
    Helper := ExpandConstant('{tmp}\install-runtime.ps1');
    StatusPath := ExpandConstant('{tmp}\runtime-install-status.txt');
    DeleteFile(StatusPath);
    Params := '-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File ' + AddQuotes(Helper) +
      ' -Archive ' + AddQuotes(Archive) + ' -InstallRoot ' + AddQuotes(Target) +
      ' -ExpectedSha256 {#RuntimeSha256} -StatusFile ' + AddQuotes(StatusPath);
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
