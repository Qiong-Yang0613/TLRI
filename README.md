# RI Predictor

RI Predictor 是一个基于图神经网络（GNN）的保留指数（Retention Index, RI）预测桌面应用。

## 功能

- 选择输入 CSV 文件和输出 CSV 文件路径
- 支持 SSNP / SNP / SP 三种模型目录配置
- 预测前预览输入数据
- 预测结果表格展示
- 运行时日志记录
- 将预测结果追加到原 CSV 并保存

## 目录结构

```
.
├── ri_gui.py              # 主程序（GUI 入口）
├── ri_predictor.py        # 预测核心逻辑
├── hybrid_SNP_SNP_...py   # 模型训练脚本
├── SNP_model/             # SNP 模型权重
├── SP_model/              # SP 模型权重
├── SSNP_model/            # SSNP 模型权重
├── requirements.txt       # Python 依赖
├── RI_Predictor.spec      # PyInstaller 打包配置
├── build_ri_exe.ps1       # 一键打包脚本（PowerShell）
├── make_ri_icon.py        # 生成图标脚本
├── ri_icon.ico            # 应用图标
└── ri_icon.png            # 应用图标
```

## 环境安装

```bash
# 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# 安装依赖
pip install -r requirements.txt
```

## 运行源码

```bash
python ri_gui.py
```

## 打包成可执行文件

在 Windows PowerShell 中运行：

```powershell
.\build_ri_exe.ps1
```

打包完成后，单文件可执行文件位于：

```
dist\RI_Predictor.exe
```

## 发布说明

- **源代码**：上传到 GitHub 仓库。
- **可执行文件**：`dist\RI_Predictor.exe` 体积较大（约 3 GB），建议通过 GitHub Releases 发布，而不是直接提交到 Git 仓库。

## 使用说明

1. 打开 `RI_Predictor.exe`。
2. 选择包含 SMILES 列的输入 CSV 文件。
3. 选择输出 CSV 文件保存路径。
4. 选择对应的模型目录（默认自动识别）。
5. 点击预测按钮，等待结果生成。

## 依赖

- Python 3.10+
- PyTorch
- PyTorch Geometric
- RDKit
- pandas / numpy
- scikit-learn
- matplotlib
