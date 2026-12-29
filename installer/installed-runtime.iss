type
  TRuntimeMatches = record
    First: String;
    Ambiguous: Boolean;
  end;

  { Only the read methods are used. Preserve the Windows COM vtable order. }
  IShellLinkW = interface(IUnknown)
    '{000214F9-0000-0000-C000-000000000046}'
    function GetPath(Buffer: String; Size: Integer; FindData: THandle; Flags: DWORD): HResult;
    procedure UnusedGetIDList;
    procedure UnusedSetIDList;
    procedure UnusedGetDescription;
    procedure UnusedSetDescription;
    function GetWorkingDirectory(Buffer: String; Size: Integer): HResult;
    procedure UnusedSetWorkingDirectory;
    function GetArguments(Buffer: String; Size: Integer): HResult;
  end;

  IPersistFile = interface(IUnknown)
    '{0000010B-0000-0000-C000-000000000046}'
    procedure UnusedGetClassID;
    procedure UnusedIsDirty;
    function Load(FileName: String; Mode: DWORD): HResult;
  end;

const
  LinkCapacity = 32768;

function LinkStringLength(Buffer: String): Integer;
  external 'lstrlenW@kernel32.dll stdcall';

{ Pascal Script Pos uses the ANSI code page. Distinct Japanese labels can
  become identical when checking which old shortcut may be deleted. }
function FindLinkText(Name, Text: String): THandle;
  external 'StrStrW@shlwapi.dll stdcall';

{ WScript.Shell converts shortcut names and contents to the system code page.
  Read the Unicode fields directly, without resolving or running the target. }
procedure ReadShortcut(const Path: String; var Target, WorkingDir, Arguments: String);
var
  Obj: IUnknown;
  Link: IShellLinkW;
  FileLink: IPersistFile;
begin
  Obj := CreateComObject(StringToGuid('{00021401-0000-0000-C000-000000000046}'));
  FileLink := IPersistFile(Obj);
  OleCheck(FileLink.Load(Path, 0));
  Link := IShellLinkW(Obj);
  SetLength(Target, LinkCapacity);
  SetLength(WorkingDir, LinkCapacity);
  SetLength(Arguments, LinkCapacity);
  OleCheck(Link.GetPath(Target, LinkCapacity, 0, 0));
  OleCheck(Link.GetWorkingDirectory(WorkingDir, LinkCapacity));
  OleCheck(Link.GetArguments(Arguments, LinkCapacity));
  SetLength(Target, LinkStringLength(Target));
  SetLength(WorkingDir, LinkStringLength(WorkingDir));
  SetLength(Arguments, LinkStringLength(Arguments));
end;

function ApiGroupName(const Backend: String): String;
begin
  if Backend = 'hip' then
    Result := 'TinyStrata Radeon API'
  else if Backend = 'sycl' then
    Result := 'TinyStrata Intel API'
  else if Backend = 'cuda' then
    Result := 'TinyStrata CUDA API'
  else
    Result := 'TinyStrata API';
end;

function UiLauncherArgs(const Root, Mode: String): String;
begin
  Result := '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' +
    AddBackslash(Root) + 'launch-ui.ps1"';
  if Mode = 'stop' then
    Result := Result + ' -Stop';
end;

function EndsWithPath(const Path, Suffix: String): Boolean;
begin
  Result := (Length(Path) >= Length(Suffix)) and
    (CompareText(Copy(Path, Length(Path) - Length(Suffix) + 1, Length(Suffix)), Suffix) = 0);
end;

function IsBundledRuntimePath(const Root: String): Boolean;
begin
  Result := EndsWithPath(Root, '\runtime\tinystrata') or
    EndsWithPath(Root, '\runtime\bundled\tinystrata');
end;

function IsInstalledRuntime(const Root, Backend: String; Desktop: Boolean): Boolean;
var
  Base, Work: String;
  HasManifest: Boolean;
begin
  Result := False;
  if (Root = '') or IsBundledRuntimePath(Root) then
    Exit;
  Base := AddBackslash(Root);
  if not FileExists(Base + 'python\python.exe') or not FileExists(Base + 'TinyStrata\run.py') then
    Exit;
  if Desktop then begin
    if not FileExists(Base + 'TinyStrata\portable_ui.py') or
       not (FileExists(Base + 'TinyStrataNative.exe') or FileExists(Base + 'launch-ui.ps1')) then
      Exit;
  end else if not FileExists(Base + 'start-api.cmd') or FileExists(Base + 'TinyStrata\portable_ui.py') then
    Exit;
  Work := Base + 'TinyStrata-work\';
  { Other GPU build directories can survive a hardware change. }
  HasManifest := FileExists(Base + 'TinyStrata\package-runtime.json');
  if Backend = 'cuda' then
    Result := not HasManifest and FileExists(Work + 'build\tinystrata-gemma4.exe')
  else if Backend = 'hip' then
    Result := HasManifest and DirExists(Work + 'build-hip') and FileExists(Base + 'TinyStrata\portable_hip.py')
  else if Backend = 'sycl' then
    Result := HasManifest and DirExists(Work + 'intel-stages') and FileExists(Base + 'TinyStrata\portable_intel.py');
end;

function ShortcutInstallRoot(const Path, PowerShell, Backend: String; Desktop: Boolean): String;
var
  Root, Target, WorkingDir, Arguments: String;
begin
  Result := '';
  if not FileExists(Path) then
    Exit;
  try
    ReadShortcut(Path, Target, WorkingDir, Arguments);
    WorkingDir := RemoveBackslashUnlessRoot(WorkingDir);
    if Desktop then begin
      Root := WorkingDir;
      if not (((CompareText(Target, PowerShell) = 0) and (CompareText(Arguments, UiLauncherArgs(Root, '')) = 0)) or
              ((CompareText(Target, AddBackslash(Root) + 'TinyStrataNative.exe') = 0) and (Arguments = ''))) then
        Exit;
    end else begin
      Root := ExtractFileDir(Target);
      if (CompareText(Target, AddBackslash(Root) + 'start-api.cmd') <> 0) or
         (CompareText(Root, WorkingDir) <> 0) or (Arguments <> '') then
        Exit;
    end;
    if IsInstalledRuntime(Root, Backend, Desktop) then
      Result := Root;
  except
    Log('Could not verify installed launcher: ' + Path);
  end;
end;

{ Keep the original suggestion order, but only skip setup for a unique root. }
procedure AddRuntimeMatch(var Matches: TRuntimeMatches; const Root: String);
begin
  if Root = '' then
    Exit;
  if Matches.First = '' then
    Matches.First := Root
  else if CompareText(Matches.First, Root) <> 0 then
    Matches.Ambiguous := True;
end;

procedure ScanApiShortcuts(var Matches: TRuntimeMatches; const Folder, Name, Backend: String);
var
  Base: String;
begin
  Base := AddBackslash(Folder);
  AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + Name + 'を起動.lnk', '', Backend, False));
  AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + 'Start ' + Name + '.lnk', '', Backend, False));
  AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + 'Start ' + Name + ' (Beta).lnk', '', Backend, False));
  AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + Name + '（ベータ）を起動.lnk', '', Backend, False));
end;

procedure ScanShortcuts(var Matches: TRuntimeMatches; const Folder, PowerShell, Backend: String; Desktop: Boolean);
var
  Base: String;
begin
  if Desktop then begin
    Base := AddBackslash(Folder);
    AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + 'TinyStrata.lnk', PowerShell, Backend, True));
    AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + 'TinyStrata チャット.lnk', PowerShell, Backend, True));
    AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + 'TinyStrata Chat.lnk', PowerShell, Backend, True));
    AddRuntimeMatch(Matches, ShortcutInstallRoot(Base + 'TinyStrata UI (Beta).lnk', PowerShell, Backend, True));
  end else begin
    ScanApiShortcuts(Matches, Folder, ApiGroupName(Backend), Backend);
    if ApiGroupName(Backend) <> 'TinyStrata API' then
      ScanApiShortcuts(Matches, Folder, 'TinyStrata API', Backend);
  end;
end;

function FindShortcutInstall(const Folder, PowerShell, Backend: String; Desktop: Boolean): String;
var
  Matches: TRuntimeMatches;
begin
  ScanShortcuts(Matches, Folder, PowerShell, Backend, Desktop);
  Result := Matches.First;
end;

procedure ScanInstallFolder(var Matches: TRuntimeMatches; const Root, Backend: String; Desktop: Boolean);
begin
  if IsInstalledRuntime(Root, Backend, Desktop) then
    AddRuntimeMatch(Matches, Root);
end;

function LocateRuntimeChecked(const LocalData, DesktopFolder, Programs, PowerShell, Backend: String;
  Desktop: Boolean; var UniqueInstall: Boolean): String;
var
  Base, Group, Fresh: String;
  Matches: TRuntimeMatches;
begin
  Base := AddBackslash(LocalData);
  if Desktop then begin
    Group := 'TinyStrata';
    Fresh := Base + 'TinyStrata Desktop';
    AddRuntimeMatch(Matches, ShortcutInstallRoot(AddBackslash(DesktopFolder) + 'TinyStrata.lnk', PowerShell, Backend, True));
  end else begin
    Group := ApiGroupName(Backend);
    Fresh := Base + Group;
  end;

  ScanShortcuts(Matches, AddBackslash(Programs) + Group, PowerShell, Backend, Desktop);
  ScanShortcuts(Matches, DesktopFolder, PowerShell, Backend, Desktop);
  if Desktop then
    ScanShortcuts(Matches, AddBackslash(Programs) + 'TinyStrata UI (Beta)', PowerShell, Backend, True)
  else begin
    ScanShortcuts(Matches, AddBackslash(Programs) + Group + ' (Beta)', PowerShell, Backend, False);
    if Group <> 'TinyStrata API' then
      ScanShortcuts(Matches, AddBackslash(Programs) + 'TinyStrata API (Beta)', PowerShell, Backend, False);
  end;
  ScanInstallFolder(Matches, Fresh, Backend, Desktop);
  if Desktop then begin
    ScanInstallFolder(Matches, Base + 'TinyStrata UI Beta', Backend, True);
    ScanInstallFolder(Matches, Base + 'TinyStrata\TinyStrata', Backend, True);
  end else begin
    ScanInstallFolder(Matches, Fresh + ' Beta', Backend, False);
    ScanInstallFolder(Matches, Base + 'TinyStrata API Beta', Backend, False);
  end;
  Result := Matches.First;
  UniqueInstall := (Result <> '') and not Matches.Ambiguous;
  if Result = '' then
    Result := Fresh;
end;

function CanWriteApiLink(const Path, Root, Backend: String): Boolean;
begin
  Result := (not FileExists(Path) and not DirExists(Path)) or
    (CompareText(ShortcutInstallRoot(Path, '', Backend, False), Root) = 0);
end;

function LegacyApiLinks(const Folder, Root, Backend: String; Remove: Boolean): Boolean;
var
  Find: TFindRec;
  Path: String;
begin
  Result := False;
  if FindFirst(AddBackslash(Folder) + '*TinyStrata*.lnk', Find) then begin
    try
      repeat
        if (FindLinkText(LowerCase(Find.Name), '(beta)') <> 0) or (FindLinkText(Find.Name, '（ベータ）') <> 0) or
           (CompareText(Find.Name, 'Start TinyStrata API.lnk') = 0) or
           (CompareText(Find.Name, 'Start ' + ApiGroupName(Backend) + '.lnk') = 0) then begin
          Path := AddBackslash(Folder) + Find.Name;
          if CompareText(ShortcutInstallRoot(Path, '', Backend, False), Root) = 0 then begin
            Result := True;
            if Remove then
              DeleteFile(Path);
          end;
        end;
      until not FindNext(Find);
    finally
      FindClose(Find);
    end;
  end;
end;
