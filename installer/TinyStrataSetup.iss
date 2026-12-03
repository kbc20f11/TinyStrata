#define KitName "TinyStrata CUDA API (Beta)"
#define SetupVersion "2026.12.3-beta.2"
#define RuntimeZip "TinyStrata-api-windows-x64-cuda-beta-ac8199f.zip"
#define RuntimeUrl "https://github.com/kbc20f11/TinyStrata/releases/download/windows-api-cuda-beta-20261203/" + RuntimeZip
#define RuntimeSha256 "138e4d3b62462d12002ed20747b5f5dfd55b221c8e15604a6bdc187e869d8fa0"
#define RuntimeUnpackedBytes 1020928751
#define DefaultRuntimeFolder "{localappdata}\TinyStrata CUDA API Beta"

[Setup]
AppId={{E3180469-CB5E-4207-8D15-275FAC780B94}
AppName={#KitName}
AppVersion={#SetupVersion}
AppVerName={#KitName}
AppPublisher=TinyStrata
AppPublisherURL=https://github.com/kbc20f11/TinyStrata
VersionInfoVersion=2026.12.3.2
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
english.DetectedGpu=Detected GPU: %1
japanese.DetectedGpu=検出したGPU：%1
english.AvitoFolderRequired=Select the AVITO runtime folder, such as AVITO\runtime\tinystrata.
japanese.AvitoFolderRequired=AVITO\runtime\tinystrata など、AVITOのランタイムフォルダーを選んでください。
english.DownloadSummary=Setup will download the required files (about 692 MB).
japanese.DownloadSummary=インストール時に必要なファイルをダウンロードします（約692 MB）。
english.LocalSummary=Installer package: %1
japanese.LocalSummary=使用するインストール用ファイル：%1
english.UseDownloadedPackage=Use an installer package I already downloaded…
japanese.UseDownloadedPackage=すでにダウンロードしたインストール用ファイルを使う…
english.ChangeLocalPackage=Choose a different file…
japanese.ChangeLocalPackage=ファイルを変更…
english.UseDownload=Switch back to downloading
japanese.UseDownload=ダウンロードに戻す
english.LocalTitle=Select the installer package for this beta
japanese.LocalTitle=このベータ版のインストール用ファイルを選択
english.LocalFilter=TinyStrata installer package
japanese.LocalFilter=TinyStrataのインストール用ファイル
english.DownloadTitle=Downloading the runtime
japanese.DownloadTitle=ランタイムをダウンロード中
english.DownloadDescription=Downloading the 692 MB CUDA package from GitHub.
japanese.DownloadDescription=GitHubから692 MBのCUDAパッケージを取得しています。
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
english.BadZip=The file does not match this beta. Choose the package downloaded from the release page.
japanese.BadZip=選んだファイルはこのベータ版と一致しません。配布ページから取得したインストール用ファイルを選んでください。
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
  LocalPackageLinks: TNewLinkLabel;
  DownloadPage: TDownloadWizardPage;
  InstallProgress: TOutputMarqueeProgressWizardPage;
  SelectedZip, GpuName: String;
  ReadyDir, ReadyTasks, ReadySpace, ReadyNewLine: String;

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

function ReadySummary: String;
begin
  Result := ReadyDir + ReadyNewLine + ReadyNewLine;
  if SelectedZip <> '' then
    Result := Result + ReadySpace + FmtMessage(CustomMessage('LocalSummary'), [ExtractFileName(SelectedZip)])
  else
    Result := Result + ReadySpace + CustomMessage('DownloadSummary');
  if GpuName <> '' then
    Result := Result + ReadyNewLine + ReadySpace + FmtMessage(CustomMessage('DetectedGpu'), [GpuName]);
  if ReadyTasks <> '' then
    Result := Result + ReadyNewLine + ReadyNewLine + ReadyTasks;
end;

procedure UpdateLocalPackageLinks;
begin
  if SelectedZip = '' then
    LocalPackageLinks.Caption := '<a id="choose">' + CustomMessage('UseDownloadedPackage') + '</a>'
  else
    LocalPackageLinks.Caption := '<a id="choose">' + CustomMessage('ChangeLocalPackage') +
      '</a>    <a id="online">' + CustomMessage('UseDownload') + '</a>';
  LocalPackageLinks.AdjustHeight;
end;

procedure LocalPackageLinkClick(Sender: TObject; const Link: String; LinkType: TSysLinkType);
var
  FileName: String;
begin
  if Link = 'online' then
    SelectedZip := ''
  else begin
    FileName := SelectedZip;
    if not GetOpenFileName(CustomMessage('LocalTitle'), FileName, '',
      CustomMessage('LocalFilter') + ' (*.zip)|*.zip', 'zip') then
      Exit;
    SelectedZip := FileName;
  end;
  WizardForm.ReadyMemo.Lines.Text := ReadySummary;
  UpdateLocalPackageLinks;
end;

procedure InitializeWizard;
begin
  SelectedZip := ExpandConstant('{param:ZIP|}');
  GpuName := DetectNvidiaGpu;
  WizardForm.SelectDirBrowseLabel.Caption := CustomMessage('DestinationHint');
  if (SelectedZip = '') and not WizardSilent then begin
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
  if SelectedZip <> '' then begin
    Archive := ExpandFileName(SelectedZip);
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
    if (SelectedZip <> '') and (CompareText(GetSHA256OfFile(Archive), '{#RuntimeSha256}') <> 0) then begin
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
