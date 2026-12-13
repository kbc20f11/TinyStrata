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
  if Backend = 'cuda' then
    Result := FileExists(Work + 'build\tinystrata-gemma4.exe')
  else if Backend = 'hip' then
    Result := DirExists(Work + 'build-hip') and FileExists(Base + 'TinyStrata\package-runtime.json')
  else if Backend = 'sycl' then
    Result := DirExists(Work + 'intel-stages') and FileExists(Base + 'TinyStrata\package-runtime.json');
end;

function ShortcutInstallRoot(const Path, PowerShell, Backend: String; Desktop: Boolean): String;
var
  Shell, Link: Variant;
  Root, Target, WorkingDir, Arguments: String;
begin
  Result := '';
  if not FileExists(Path) then
    Exit;
  try
    Shell := CreateOleObject('WScript.Shell');
    Link := Shell.CreateShortcut(Path);
    Target := Link.TargetPath;
    WorkingDir := RemoveBackslashUnlessRoot(Link.WorkingDirectory);
    Arguments := Link.Arguments;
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

function FindApiShortcut(const Folder, Name, Backend: String): String;
var
  Base: String;
begin
  Base := AddBackslash(Folder);
  Result := ShortcutInstallRoot(Base + Name + 'を起動.lnk', '', Backend, False);
  if Result = '' then
    Result := ShortcutInstallRoot(Base + 'Start ' + Name + '.lnk', '', Backend, False);
  if Result = '' then
    Result := ShortcutInstallRoot(Base + 'Start ' + Name + ' (Beta).lnk', '', Backend, False);
  if Result = '' then
    Result := ShortcutInstallRoot(Base + Name + '（ベータ）を起動.lnk', '', Backend, False);
end;

function FindShortcutInstall(const Folder, PowerShell, Backend: String; Desktop: Boolean): String;
var
  Base: String;
begin
  if Desktop then begin
    Base := AddBackslash(Folder);
    Result := ShortcutInstallRoot(Base + 'TinyStrata.lnk', PowerShell, Backend, True);
    if Result = '' then
      Result := ShortcutInstallRoot(Base + 'TinyStrata チャット.lnk', PowerShell, Backend, True);
    if Result = '' then
      Result := ShortcutInstallRoot(Base + 'TinyStrata Chat.lnk', PowerShell, Backend, True);
    if Result = '' then
      Result := ShortcutInstallRoot(Base + 'TinyStrata UI (Beta).lnk', PowerShell, Backend, True);
  end else begin
    Result := FindApiShortcut(Folder, ApiGroupName(Backend), Backend);
    if (Result = '') and (ApiGroupName(Backend) <> 'TinyStrata API') then
      Result := FindApiShortcut(Folder, 'TinyStrata API', Backend);
  end;
end;

function LocateRuntime(const LocalData, DesktopFolder, Programs, PowerShell, Backend: String;
  Desktop: Boolean): String;
var
  Base, Group, Fresh, Existing: String;
begin
  Base := AddBackslash(LocalData);
  if Desktop then begin
    Group := 'TinyStrata';
    Fresh := Base + 'TinyStrata Desktop';
    Existing := ShortcutInstallRoot(AddBackslash(DesktopFolder) + 'TinyStrata.lnk', PowerShell, Backend, True);
  end else begin
    Group := ApiGroupName(Backend);
    Fresh := Base + Group;
    Existing := '';
  end;

  if Existing = '' then
    Existing := FindShortcutInstall(AddBackslash(Programs) + Group, PowerShell, Backend, Desktop);
  if Existing = '' then
    Existing := FindShortcutInstall(DesktopFolder, PowerShell, Backend, Desktop);
  if Existing = '' then begin
    if Desktop then
      Existing := FindShortcutInstall(AddBackslash(Programs) + 'TinyStrata UI (Beta)', PowerShell, Backend, True)
    else begin
      Existing := FindShortcutInstall(AddBackslash(Programs) + Group + ' (Beta)', PowerShell, Backend, False);
      if (Existing = '') and (Group <> 'TinyStrata API') then
        Existing := FindShortcutInstall(AddBackslash(Programs) + 'TinyStrata API (Beta)', PowerShell, Backend, False);
    end;
  end;

  if (Existing = '') and IsInstalledRuntime(Fresh, Backend, Desktop) then
    Existing := Fresh;
  if Existing = '' then begin
    if Desktop then begin
      if IsInstalledRuntime(Base + 'TinyStrata UI Beta', Backend, True) then
        Existing := Base + 'TinyStrata UI Beta'
      else if IsInstalledRuntime(Base + 'TinyStrata\TinyStrata', Backend, True) then
        Existing := Base + 'TinyStrata\TinyStrata';
    end else begin
      if IsInstalledRuntime(Fresh + ' Beta', Backend, False) then
        Existing := Fresh + ' Beta'
      else if IsInstalledRuntime(Base + 'TinyStrata API Beta', Backend, False) then
        Existing := Base + 'TinyStrata API Beta';
    end;
  end;
  if Existing <> '' then
    Result := Existing
  else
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
        if (Pos('(beta)', LowerCase(Find.Name)) > 0) or (Pos('（ベータ）', Find.Name) > 0) or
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
