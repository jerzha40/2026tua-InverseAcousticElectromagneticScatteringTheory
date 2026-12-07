# Scattering Lab — 二维时谐声软障碍散射 (BIE/CFIE)

**课程**：波散射理论与计算 · 第六讲图形界面设计与基本操作

无需 MATLAB。使用 **Python + NumPy/SciPy** 数值后端、**PySide6 + Matplotlib** Windows 桌面前端。

> 课程原说明明确要求 MATLAB App Designer。若需交这份替代实现，请先征得授课老师同意。自定义边界文件 `.py` 会执行 Python 代码，只载入可信文件。

## 1. 最快运行（你的 Windows 11 / Python 3.11）

在项目根目录打开 PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File .\run_windows.ps1
```

或手动：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scattering_lab
```

第一次安装 PySide6、SciPy 等需要网络。**运行 PyInstaller 产物的老师电脑不需要 Python、MATLAB 或网络。**

详见 [COURSE_GUIDE.md](COURSE_GUIDE.md)（讲义要求逐项对应与口试）以及 [TEACHING_NOTES.md](TEACHING_NOTES.md)（从积分方程到 Python 代码）。

## 2. 功能与操作

1. 输入 `k`（波数）、入射角 `α`（角度）、边界节点 `N`（偶数）、绘图分辨率。
2. 选择**圆形**、**椭圆**或本地 `boundary(t)`（参考 `examples/obstacle.py`），可先预览边界。只支持光滑、简单、闭合、无自交障碍边界。
3. 按「开始计算」，后台线程组装 CFIE 矩阵、求解密度并计算波场；显示耗时与线性方程相对残差。
4. 在下拉框切换 `Re/Im/Abs` 的**散射场、总场或入射场**，不会重新计算。入射场保留整个平面上的解析波形，仅用虚线标示障碍物。边界节点数 N 决定 BIE 矩阵规模；每轴波场采样点数 M 决定 M×M 个场评价位置，不改变 BIE 矩阵。
5. 通过「导入观测点」读取 MAT 或 CSV；**导入后再次点击开始计算**，得到观测点的复数波场。
6. 保存 `.mat`（带复数散射场 `u_scattered`、总场 `u_total`、坐标与方法标记）或 `.png`。
7. 点击「高级参数」可调整入射幅值、相位和 CFIE 耦合参数 `η`（默认 `η=k`）。

### 观测点格式

- MAT: `points` 为 M×2 实数数组，每行为 `(x, y)`；也支持分开的 `x`, `y` 同长向量，或单独 `x`（默认为 `y=0`）。
- CSV: M×2 两列 `x,y`；允许首行 `x,y` 表头。
- 生成示例数据：`python examples/create_points.py`。
- 内部障碍物点的输出标为复数 `NaN`，因为散射场只定义在外部；接近边界的外场评价可能因普通层势求积产生明显误差，建议观测点远离边界至少一到两个网格步长。

MAT 字段：`points(M,2)`, `x(M,1)`, `y(M,1)`, `u(M,1)=u_scattered`, `u_scattered(M,1)`, `u_total(M,1)`, `field_type`, `method`, `k`, `angle_deg`。

## 3. 生成给老师的 Windows 应用

**必须在 Windows 上构建 Windows EXE**。PowerShell 执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

脚本创建虚拟环境、安装依赖、运行核心测试，然后 PyInstaller 使用 `--onefile --windowed` 构建：

```text
dist\onefile\ScatteringLab\
  ScatteringLab.exe       (包含 NumPy / SciPy / Qt / Matplotlib 等运行依赖)
  examples\obstacle.py
  examples\sample_points.mat
  examples\sample_points.csv
  source\...            (Python 源码、测试及依赖清单)
```

**EXE 可以单独运行，无需 `_internal/`。课程提交时应将 EXE、示例及源码一起压缩。** 新版独立输出到 `dist\onefile\ScatteringLab`，不覆盖之前的 onedir 目录。One-file 程序启动时会自动将运行依赖解包到系统临时目录，正常退出后清理，因此首次启动和每次重启可能比 onedir 慢，不保证完全不写系统盘。不要从压缩包内直接运行；建议解压到较短的路径（如 `D:\SL`）。请在 Windows x64 上实际验证启动、计算、MAT/CSV 导入、MAT/PNG 导出、自定义边界和重新启动。

讲义要求 `姓名+学号+方法.rar`，可使用 WinRAR 压缩整个 `dist\onefile\ScatteringLab`；装了 WinRAR 后也可执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\make_submission_windows.ps1 -StudentLabel '姓名+学号+BIE'
```

备注：GitHub 自动生成的 Source code ZIP 不包含构建好的 EXE；应下载 Release 中另行上传的 Windows 程序压缩包。课堂是否接受非 MATLAB GUI 请事先确认。

## 4. 数学方法（为口试准备）

给定障碍 `D`、外法向 `n`、入射角 `α` 和波数 `k>0`：

\[
(\Delta+k^2)u^s=0\quad\text{in }\mathbb R^2\setminus\overline D,
\quad u^s=-u^{inc}\text{ on }\partial D,
\quad u^{inc}=A e^{i(k(x\cos\alpha+y\sin\alpha)+\phi)}.
\]

散射场还满足 Sommerfeld 辐射条件。采用出射基本解

\[
G_k(x,y)=\frac{i}{4}H_0^{(1)}(k|x-y|),
\quad
S\psi(x)=\int_{\partial D}G_k(x,y)\psi(y)\,ds_y,
\quad
D\psi(x)=\int_{\partial D}\partial_{n_y}G_k(x,y)\psi(y)\,ds_y.
\]

定义组合场表示 `u^s=(D-iηS)ψ`, `η>0`，由外侧 Dirichlet 跳跃关系得

\[
(\tfrac12 I+K-i\eta S)\psi=-u^{inc}|_{\partial D}.
\]

`scattering_lab/core/geometry.py`：均匀采样光滑周期参数曲线、用 FFT 求切向和曲率相关导数。

`scattering_lab/core/bie.py`：构造 S/K 离散矩阵、求解 `N×N` 复线性方程。对于单层对数奇异项采用 Kress 周期求积；双层核采用其对角极限。**双层核其余弱对数正则性没有做完整的高阶 Kress 校正，因此此实现不是对一般障碍的谱精度保证。**

`scattered_at()`：使用求解出的密度计算外部观测点散射场。`incident()` 叠加入射波得到总场。

`scattering_lab/core/dataio.py`：从 MAT/CSV 读取观测点，保留复数写入 MAT。

`scattering_lab/gui/main.py`：Qt 布局、控件参数、QThread 计算回调、画图、数据显示、文件对话框。数学代码和 UI 分离，便于以后换 Flutter。

## 5. 验证

运行：

```powershell
.\.venv\Scripts\python.exe -m pip install 'pytest>=8,<10'
.\.venv\Scripts\python.exe -m pytest -q
```

测试包含 Kress 对数权重、圆形障碍与 Bessel/Hankel 解析级数散射解对比、加密收敛、边界方向/自交排查、零幅值及 MAT 复数保存与读取。Windows 构建时另做 Qt 无界面 smoke test。

**限制**：适用于光滑二维单个障碍，尚未对尖角、多连通障碍、极高波数、大量近边界观测点或非光滑用户函数作严格测试。线性残差小只说明离散系统求解正确，不能取代与解析解及网格加密的误差检验。对于波数较大，需要提高 N（建议每个边界波长至少约 12 个离散点，再做收敛性对照）。

详细学习笔记：`TEACHING_NOTES.md`。

## 6. 项目结构

```text
scattering_lab/
  core/{geometry.py,bie.py,dataio.py}
  gui/main.py
  __main__.py
examples/{obstacle.py,create_points.py}
tests/test_core.py
run_windows.ps1
build_windows.ps1
make_submission_windows.ps1
requirements.txt
```
