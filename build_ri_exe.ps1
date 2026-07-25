param(
    [string]$PythonExe = "D:\anaconda\envs\ri\python.exe"
)

$ErrorActionPreference = "Stop"

$generateIconArgs = @(
    "make_ri_icon.py"
)

& $PythonExe @generateIconArgs

$args = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--onefile",
    "--windowed",
    "--name", "RI_Predictor",
    "--icon", "ri_icon.ico",
    "--hidden-import", "ri_predictor",
    "--add-data", "SSNP_model;SSNP_model",
    "--add-data", "SNP_model;SNP_model",
    "--add-data", "SP_model;SP_model",
    "--add-data", "ri_icon.png;.",
    "--add-data", "ri_icon.ico;.",
    "ri_gui.py"
)

& $PythonExe @args
