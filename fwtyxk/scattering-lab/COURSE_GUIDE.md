# 和 yxk 老师第六讲对应的操作/口试说明

> 课程原作业要求 MATLAB App Designer；本项目使用 Python + PySide6 **实现同等交互功能**，并不能自动保证老师接受非 MATLAB 版本。交付前应确认评分要求。数学计算由 `core/` 完成，Qt 窗口只传参数和展示结果。

## 一、逐项对照第六讲

| 讲义要求 | Python + PySide6 位置 | 验收方法 |
|---|---|---|
| 顶部写明“时谐声软障碍散射问题的××方法” | `gui/main.py: MainWindow._init_ui` | 启动看大标题为“边界积分方程方法” |
| 输入波数和入射角（标单位） | `self.k`, `self.angle` | 把角度设为 35°，计算场发生方向变化 |
| 输入所选方法的参数 | `self.n`, `SettingsDialog.eta` | 选 N=64 或 128，比较误差与速度 |
| 用户选择本地函数定义障碍体 | `examples/obstacle.py`, `load_boundary_function()` | 选择 .py 文件，点“预览障碍物边界” |
| 绘出障碍边界和波场、标注物理量 | `redraw()`, `quantity` | 切换散射/总场，实部/虚部/模，图形立即更新 |
| 计时 | `ComputeWorker`, `perf_counter()` | 观察求解耗时与总耗时 |
| 就绪、计算中、完成、导入数据状态 | `status_label`, Qt Signal | 观察状态变化 |
| 导入观测点坐标 | `dataio.load_points` | 导入 `examples/sample_points.mat`，再按开始计算 |
| MAT 导出包含复数波场 | `dataio.save_results` | SciPy loadmat 检查 `u_scattered`, `u_total` |
| 保存图像 | `export_png()` | 切换显示物理量后保存 PNG |
| 参数子窗口与确定/取消 | `SettingsDialog` | 取消不改变主窗口的 amplitude/phase/eta |
| 从软件到老师电脑运行 | `build_windows.ps1` | 在 Windows 构建并验证整个 dist/onefile/ScatteringLab 文件夹 |

**接口不同处**：老师示例的 `Obsurface.m` 是 MATLAB 函数，本项目的 Python 版使用 `boundary(t) -> (x,y)`，对应源码在 `examples/obstacle.py`。不要直接尝试运行 `.m` 文件。用户自己选择的 Python 函数会执行代码，必须只选择可信文件。

## 二、课前先掌握数学骨架

1. 外部散射：`(Δ+k²)uˢ=0`，`uˢ=-uᶦⁿᶜ` 在声软障碍边界，外部满足 Sommerfeld 辐射条件。
2. 二维出射基本解：`Gₖ(x,y)=i/4 H₀⁽¹⁾(k|x-y|)`。
3. 单/双层势：`Sφ=∫Gφ ds`, `Dφ=∫∂ₙᵧG φ ds`。
4. 选用 `uˢ=(D-iηS)φ`（`η>0`），在外侧取 Dirichlet 迹：`(½I+K-iηS)φ=-uᶦⁿᶜ`。
5. 周期参数化 `γ(t)`、节点 `tⱼ=2πj/N`，积分测度 `ds=|γ'(t)|dt`。
6. 单层核的 `log` 奇异项采用 Kress 周期求积；双层核对角值取极限；最终得到复矩阵 `Aφ=b`。
7. 密度 `φ` 仅定义在边界节点；观测点散射场需要再次做层势求积，最后再加上入射场成为总场。

注意：这份实现不是适用于任意几何的黑箱。仅针对**二维、单个、光滑、简单闭合**障碍。界面输出的离散线性残差不等于连续 PDE 的误差；应使用圆形解析解、不同 N 比较做数值验证。近边界普通求积仍可能失准。

## 三、第一次打开代码，按照这个顺序看

1. `core/geometry.py` 中 `circle`, `ellipse`, `sample_boundary`：几何、切向导数、法向量、弧长 Jacobian。
2. `core/bie.py` 中 `incident`, `assemble_operators`, `solve`：由公式到 `S_N`, `K_N`, `A_N`, `φ_N`。
3. `core/bie.py` 中 `scattered_at`：用密度求观测点散射场。
4. `core/dataio.py` 中 `load_points`, `save_results`：MAT/CSV 数据契约。
5. `gui/main.py` 中 `ComputeParams`, `ComputeWorker`, `start_compute`, `on_compute_done`, `redraw`：按钮触发后台任务，信号返回主窗口。

## 四、建议当面讲解的 4 个演示

- **演示 A**：单位圆，`k=2.3`、`α=35°`，`N=32` 与 `N=128` 对比误差；运行 `python -m examples.verify_circle`。
- **演示 B**：切换散射场与总场、实部与模，解释**切换不需要再次求解**。
- **演示 C**：导入观测点 `sample_points.mat`、点击计算、导出 MAT，使用 `loadmat` 确认复数值没有丢失。
- **演示 D**：从文件选择自定义平滑障碍物 `obstacle.py`，预览边界，再计算。

## 五、口试常问的三道题

**Q1：为什么要用 CFIE？** 单独使用层势可能在特定内部特征频率下有非唯一性，`D-iηS` 的适当组合用于构造在外部 Dirichlet 散射问题上可靠的积分方程。

**Q2：为什么矩阵乘 `speed`？** 因为曲线的弧长微元 `ds=|γ'(t)|dt`，我们在参数 `t` 上积分，必须乘速度 `|γ'(tⱼ)|`，否则离散的积分测度错误。

**Q3：为什么不是直接在二维每个像素上求 PDE？** BIE 把未知量限制在一维边界。最终波场图上的像素是用边界密度评价出来的，不是 PDE 的网格未知量。
