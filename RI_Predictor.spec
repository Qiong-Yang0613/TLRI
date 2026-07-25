# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['ri_gui.py'],
    pathex=[],
    binaries=[],
    datas=[('SSNP_model', 'SSNP_model'), ('SNP_model', 'SNP_model'), ('SP_model', 'SP_model'), ('ri_icon.png', '.'), ('ri_icon.ico', '.')],
    hiddenimports=['ri_predictor'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='RI_Predictor',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['ri_icon.ico'],
)
