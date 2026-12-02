; Установщик ML IDE (Inno Setup 6). Сборка:  iscc installer\ML-IDE.iss   (после build_exe.bat -> dist\ML IDE\)
#define MyAppName "ML IDE"
#define MyAppVersion "0.8.1"
#define MyAppExe "ML IDE.exe"

[Setup]
AppId={{6F1B7C2E-3D54-4B0A-9C1E-5A0D7E2B8F31}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
OutputDir=..\dist
OutputBaseFilename=ML-IDE-{#MyAppVersion}-setup
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\{#MyAppExe}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile=..\LICENSE
CloseApplications=no
RestartApplications=no
Uninstallable=not IsPortableUpdate
CreateUninstallRegKey=not IsPortableUpdate

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
russian.AppLang=ru
english.AppLang=en
russian.UpdateTargetError=Папка обновления должна содержать существующую программу ML IDE.
english.UpdateTargetError=The update folder must contain an existing ML IDE application.
russian.UpdatePortableError=Для обновления портативной версии укажите её папку с файлом portable.flag и запустите установщик в режиме текущего пользователя.
english.UpdatePortableError=To update the portable edition, select its folder containing portable.flag and run Setup in current-user mode.
russian.UpdateProcessError=Не удалось дождаться завершения ML IDE. Закройте приложение и повторите обновление.
english.UpdateProcessError=Setup could not wait for ML IDE to close. Close the application and retry the update.
russian.UpdateExecutableBusy=Не удалось открыть файлы ML IDE для обновления. Закройте все экземпляры из этой папки и проверьте права на запись.
english.UpdateExecutableBusy=Setup could not open the ML IDE files for updating. Close every instance from this folder and check your write permissions.

[Registry]
; язык интерфейса приложения по умолчанию = язык установщика (дальше меняется в меню Вид -> Язык)
Root: HKCU; Subkey: "Software\MLIDE\MLIDE"; ValueType: string; ValueName: "lang"; ValueData: "{cm:AppLang}"; Flags: createvalueifdoesntexist uninsdeletekey; Check: not IsPortableUpdate

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked; Check: not IsPortableUpdate

[Files]
Source: "..\dist\ML IDE\*"; DestDir: "{app}"; Excludes: "\portable.flag,\data,\data\*"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Check: not IsPortableUpdate
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Tasks: desktopicon; Check: not IsPortableUpdate

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent; Check: not IsAppUpdate
Filename: "{app}\{#MyAppExe}"; Flags: nowait runasoriginaluser; Check: ShouldRestartAfterUpdate

[Code]
const
  ProcessSynchronize = $00100000;
  WaitObject0 = 0;
  ErrorInvalidParameter = 87;
  UpdateWaitMilliseconds = 30000;
  GenericWrite = $40000000;
  FileShareAll = $00000007;
  OpenExisting = 3;

function OpenProcess(DesiredAccess: LongWord; InheritHandle: Boolean;
  ProcessId: LongWord): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(Handle: THandle; Milliseconds: LongWord): LongWord;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';
function CreateFileW(FileName: String; DesiredAccess, ShareMode: LongWord;
  SecurityAttributes: LongWord; CreationDisposition, Flags: LongWord;
  TemplateFile: THandle): THandle;
  external 'CreateFileW@kernel32.dll stdcall';

function IsAppUpdate: Boolean;
begin
  Result := ExpandConstant('{param:MLIDE_UPDATE|0}') = '1';
end;

function IsPortableUpdate: Boolean;
begin
  Result := ExpandConstant('{param:MLIDE_PORTABLE_UPDATE|0}') = '1';
end;

function ShouldRestartAfterUpdate: Boolean;
begin
  Result := IsAppUpdate and (ExpandConstant('{param:MLIDE_RESTART|1}') <> '0');
end;

function WaitForMLIDE: Boolean;
var
  ProcessIdText: String;
  ProcessId: Integer;
  ProcessHandle: THandle;
begin
  ProcessIdText := ExpandConstant('{param:MLIDE_PID|}');
  Result := ProcessIdText = '';
  if Result then
    Exit;

  ProcessId := StrToIntDef(ProcessIdText, 0);
  if ProcessId <= 0 then
    Exit;

  ProcessHandle := OpenProcess(ProcessSynchronize, False, ProcessId);
  if ProcessHandle = 0 then
  begin
    { A process that already exited no longer has a PID to open. }
    Result := DLLGetLastError = ErrorInvalidParameter;
    Exit;
  end;
  try
    Result := WaitForSingleObject(ProcessHandle, UpdateWaitMilliseconds) = WaitObject0;
  finally
    CloseHandle(ProcessHandle);
  end;
end;

function CanReplaceExecutable(FileName: String): Boolean;
var
  FileHandle: THandle;
begin
  FileHandle := CreateFileW(FileName, GenericWrite, FileShareAll, 0, OpenExisting, 0, 0);
  Result := FileHandle <> THandle(-1);
  if Result then
    CloseHandle(FileHandle);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  AppDir, AppExe: String;
  HasPortableFlag: Boolean;
begin
  Result := '';
  AppDir := AddBackslash(ExpandConstant('{app}'));
  AppExe := AppDir + '{#MyAppExe}';
  if not (IsAppUpdate or IsPortableUpdate) then
  begin
    if FileExists(AppExe) and not CanReplaceExecutable(AppExe) then
      Result := CustomMessage('UpdateExecutableBusy');
    Exit;
  end;

  if IsPortableUpdate and (not IsAppUpdate or IsAdminInstallMode) then
  begin
    Result := CustomMessage('UpdatePortableError');
    Exit;
  end;

  if (ExpandConstant('{param:DIR|}') = '') or
     not FileExists(AppExe) then
  begin
    Result := CustomMessage('UpdateTargetError');
    Exit;
  end;

  HasPortableFlag := FileExists(AppDir + 'portable.flag');
  if IsPortableUpdate <> HasPortableFlag then
  begin
    Result := CustomMessage('UpdatePortableError');
    Exit;
  end;

  if not WaitForMLIDE then
    Result := CustomMessage('UpdateProcessError')
  else if not CanReplaceExecutable(AppExe) then
    Result := CustomMessage('UpdateExecutableBusy');
end;
