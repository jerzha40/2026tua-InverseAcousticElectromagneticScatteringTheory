# 我们的第一节：从数学方程到 Python 边界积分求解器

这份笔记和程序一起提供。先学懂 **BIE/CFIE**，再去读 PySide6 的 GUI 回调，不要反过来。

## 第 1 步：弄清楚到底在求什么

给定二维的**声软**（Dirichlet）障碍物 `D`，要求外部散射场 `u_s`：

\[
(\Delta+k^2)u_s=0,\qquad
u_s|_{\partial D}=-u_{inc}|_{\partial D},\qquad
u_{inc}(x)=A e^{i(kd\cdot x+\varphi)}.
\]

`d=(cos α,sin α)` 是平面波方向。还要附加无穷远 Sommerfeld 出射条件。画图时 `u_s` 是散射场，而 `u_total=u_inc+u_s` 是总场，后者在声软障碍边界为 0。

先去读：`scattering_lab/core/bie.py` 中的 `incident()`。

## 第 2 步：为什么用 BIE 而不是网格上的 PDE？

我们知道 Helmholtz 出射基本解：

\[
G_k(x,y)=\frac{i}{4}H_0^{(1)}(k|x-y|).
\]

构造单层、双层势：

\[
(S\mu)(x)=\int_{\partial D}G_k(x,y)\mu(y)\,ds_y,
\quad
(D\mu)(x)=\int_{\partial D}\frac{\partial G_k(x,y)}{\partial n_y}\mu(y)\,ds_y.
\]

这里 `μ` 是**边界上的未知密度**。我们不再把整个二维区域每个网格点都作为未知量，而是只在障碍物的**一维边界**上求密度。

为了在内部特征频率附近也更稳健，使用**组合场 (CFIE)**：

\[
u_s=(D-i\eta S)\mu,\quad \eta>0.
\]

对光滑边界取外侧 Dirichlet 迹（双层势在边界有跳跃）：

\[
\boxed{(\tfrac12 I+K-i\eta S)\mu=-u_{inc}|_{\partial D}.}
\]

`K` 是双层势的边界主值算子。**上式就是我们代码要离散求解的方程。**

## 第 3 步：把边界化为有限个点

假设边界为光滑、简单、闭合的周期参数曲线：

\[
\gamma(t)=(x(t),y(t)),\ t\in[0,2\pi),\quad
 t_j=\frac{2\pi j}{N},\quad h=\frac{2\pi}{N}.
\]

其弧长微元 `ds=|γ'(t)|dt`。这就是为什么离散边界积分时要乘 `speed = abs(dz)`。对于逆时针参数化：

\[
n(t)=\frac{(y'(t),-x'(t))}{|\gamma'(t)|}
\]

是指向障碍外部的法向。`geometry.py` 用 FFT 对光滑周期参数化作微分，得到 `dz`, `ddz`, `normal`, `speed`。

**练习**：验证单位圆 `γ(t)=(cos t,sin t)` 的 `speed=1`、`n(t)=γ(t)`。

## 第 4 步：构造复数矩阵

将边界方程在 `γ(t_i)` 处取值，得到

\[
\underbrace{(\tfrac12 I+K_N-i\eta S_N)}_{N\times N\text{ complex matrix}}
\underbrace{\boldsymbol\mu}_{N\times1}
=
\underbrace{-\boldsymbol u_{inc}}_{N\times1}.
\]

在 `bie.py` 中：

```python
S, K = assemble_operators(boundary, k)
operator = 0.5*np.eye(len(boundary.z)) + K - 1j*eta*S
rhs = -incident(boundary.z, k, angle_deg, amplitude=amplitude, phase=phase)
density = np.linalg.solve(operator, rhs)
```

这是整个数值求解器的心脏。

## 第 5 步：二维的奇异积分为什么不能直接用梯形法？

当 `x→y`，基本解含有 `log|x-y|` 奇异项，直接把 `G(x_i,x_i)` 设成某个数字是不正确的。对光滑周期参数化，可以分裂成

\[
G_k(\gamma(t),\gamma(s))
=-\frac{J_0(kr)}{4\pi}\log\left(4\sin^2\frac{t-s}{2}\right)
+G_{reg}(t,s),\quad r=|\gamma(t)-\gamma(s)|.
\]

将对数部分用**Kress 周期求积权重** `R_{i-j}` 处理，其余部分采用普通周期梯形求积：

\[
(S_N)_{ij}=|\gamma'(t_j)|\left[-\frac{J_0(kr_{ij})}{4\pi}R_{i-j}
+h G_{reg}(t_i,t_j)\right].
\]

对数项的对角点 `J_0(0)=1`，正则余项对角极限为

\[
G_{reg}(t,t)=\frac{i}{4}-\frac{\log(k|\gamma'(t)|/2)+\gamma_E}{2\pi}.
\]

双层边界核具有有限对角极限；按代码中的参数化符号约定，带上弧长 Jacobian 后的极限为

\[
|\gamma'(t)|K(\gamma(t),\gamma(t))
=-\frac{x'(t)y''(t)-y'(t)x''(t)}{4\pi |\gamma'(t)|^2}.
\]

程序对于该对角值显式赋值。**注意**：目前的双层核非对角部分只用梯形规则，没有做完整高阶弱奇异校正；这是教学实现，误差需要用解析解和加密 N 检查。

练习：阅读 `kress_log_weights(n)`，特别检查所有 `R_j` 的和为何近似 0：

\[
\int_0^{2\pi}\log(4\sin^2(t/2))dt=0.
\]

## 第 6 步：求解密度后怎样求波场？

`scattered_at()` 中对每个外部观测点 `x` 计算

\[
 u_s(x)\approx\sum_{j=0}^{N-1}
 h|\gamma'(t_j)|\left[\partial_{n_j}G_k(x,\gamma_j)
 -i\eta G_k(x,\gamma_j)\right]\mu_j.
\]

再加上 `u_inc(x)` 得到总场。绘图网格中的障碍物内部被标为 `NaN`，因为问题只在外部定义。不要认为图中的像素就是未知量：未知量只有 N 个密度值。

## 第 7 步：真正做一次数值验证

运行：

```powershell
.\.venv\Scripts\python.exe examples\verify_circle.py
```

对于单位圆，可以独立写出解析级数：

\[
 u_s(r,\theta)=-A e^{i\varphi}
 \sum_{n\in\mathbb Z}i^n\frac{J_n(k)}{H_n^{(1)}(k)}
 H_n^{(1)}(kr)e^{in(\theta-\alpha)}.
\]

文件 `verify_circle.py` 在 4 个外部点计算此式，与数值 CFIE 解比较，观察 `N=32,48,64,96,128` 的误差如何变化。单纯的线性残差小，不等于 PDE 近似误差就小。

## 第 8 步：从 backend 到 frontend

界面代码在 `scattering_lab/gui/main.py`。这些是需要口试时能解释的关键对象：

| GUI 部件 / 过程 | 对应概念 |
|---|---|
| `k`, `angle`, `n` 控件 | 读取求解参数，与 MATLAB `EditField.Value` 对应 |
| `start_compute()` | 按钮触发回调，创建计算线程 |
| `ComputeWorker.run()` | 获取几何、组装矩阵、求解并计算场 |
| `on_compute_done()` | 将求解后的数组保存在主窗口，刷新状态和耗时 |
| `redraw()` | 切换显示 Re/Im/Abs，不重新求解 |
| `SettingsDialog` | 模拟第六讲参数子窗口的确认/取消逻辑 |
| `import_points()` | 选择 MAT/CSV 和读取观测点 |
| `export_mat()` | 保存复数 `u_scattered`, `u_total` 等字段 |

计算工作在 `QThread` 上执行，避免长时间计算让主窗口完全无响应；计算完成后通过 Qt 信号将结果发送到主线程。**前端只关心绘图、按钮、状态；后端只关心数学和数组。**

## 口试自检题

1. 为什么两维 Helmholtz 出射基本解使用第一类 Hankel 函数？
2. 声软边界条件为什么是 `u_s=-u_inc`？
3. CFIE 中的 `1/2 I` 是怎么来的？
4. 为什么选择 `η>0`，而不是单独用 S？
5. 单层矩阵对角点的对数奇异性如何求积？
6. `speed` 和法向 `normal` 从哪里来？
7. 密度向量 `μ` 与实际测得的场 `u_s` 有什么不同？
8. 什么是离散矩阵残差？为什么它不能取代真实误差？
9. 点击按钮后，参数怎样从前端送到求解器，再送回绘图组件？
10. 为什么 MAT 文件可以保留复数值，而 PNG 不行？

建议先亲手推导第 1–4 步，再对照 `bie.py` 的矩阵组装和 `verify_circle.py`；完成后再研究第六讲 GUI 的信号、回调、文件输入输出。这样你可以真正解释每个核心函数的作用。
