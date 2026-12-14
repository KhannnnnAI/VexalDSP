; Inno Setup 6 Installer Script for VexalDSP Realtime Stem Engine (< 80 MB Target)
; Build first with:
;   dotnet publish desktop_app\VexalDSP.Studio\VexalDSP.Studio.csproj -c Release -r win-x64 --self-contained true -p:PublishReadyToRun=true -p:PublishTrimmed=false -o dist\publish_win_x64
; Then compile installer:
;   ISCC.exe scripts\package_installer.iss

#define MyAppName "VexalDSP Studio"
#define MyAppVersion "3.2.0"
#define MyAppPublisher "VexalDSP"
#define MyAppExeName "VexalDSP.exe"

[Setup]
AppId={{7E8B42D1-9C2F-4E6A-B10A-5F3C88E219A0}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
OutputDir=..\dist
OutputBaseFilename=VexalDSP_RealtimeStems_Setup_{#MyAppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\publish_win_x64\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
