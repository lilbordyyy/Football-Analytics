#ifndef AppVersion
  #define AppVersion "1.0.2"
#endif

[Setup]
AppId={{A7E4C9B1-5D3F-4B2A-9E8C-1F6D2A3B4C5E}}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
AppName=Football-Analytics
AppVersion={#AppVersion}
AppVerName=Football-Analytics v{#AppVersion}
AppPublisher=lilbordyyy
AppPublisherURL=https://github.com/lilbordyyy/Football-Analytics
AppSupportURL=https://github.com/lilbordyyy/Football-Analytics/issues
AppUpdatesURL=https://github.com/lilbordyyy/Football-Analytics/releases
DefaultDirName={localappdata}\Programs\Football-Analytics
DefaultGroupName=Football-Analytics
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=Football-Analytics-v{#AppVersion}-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Football-Analytics

[Files]
Source: "..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\uv.lock"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.python-version"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\src\*"; DestDir: "{app}\src"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "__pycache__,*.pyc"
Source: "..\tests\fixtures\sample_match_events.json"; DestDir: "{app}\tests\fixtures"; Flags: ignoreversion
Source: "..\notebooks\01_match_eda.ipynb"; DestDir: "{app}\notebooks"; Flags: ignoreversion
Source: "launch.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion

[Icons]
Name: "{group}\Football-Analytics Terminal"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -NoExit -ExecutionPolicy Bypass -File ""{app}\installer\launch.ps1"""; WorkingDir: "{app}"; Comment: "Open Football-Analytics CLI (fma)"
Name: "{group}\Uninstall Football-Analytics"; Filename: "{uninstallexe}"

[Run]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -NoExit -ExecutionPolicy Bypass -File ""{app}\installer\launch.ps1"""; WorkingDir: "{app}"; Description: "Launch Football-Analytics Terminal (sets up uv environment on first run)"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.pytest_cache"
Type: filesandordirs; Name: "{app}\.ruff_cache"
Type: filesandordirs; Name: "{app}\src\football_match_analytics\__pycache__"
Type: dirifempty; Name: "{app}"
