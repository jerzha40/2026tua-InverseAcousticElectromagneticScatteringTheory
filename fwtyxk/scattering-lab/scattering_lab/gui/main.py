"""PySide6 desktop GUI for the 2D sound-soft BIE assignment."""
from __future__ import annotations

import sys
import traceback
from dataclasses import dataclass
from time import perf_counter
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QFormLayout, QGroupBox, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QSpinBox, QLineEdit, QTabWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QSplitter, QFileDialog, QMessageBox, QDialog, QDialogButtonBox,
    QScrollArea
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from scattering_lab.core.geometry import circle, ellipse, sample_boundary, load_boundary_function
from scattering_lab.core.bie import solve, scattered_at, incident, grid_points
from scattering_lab.core.dataio import load_points, save_results


@dataclass(frozen=True)
class ComputeParams:
    k: float
    angle_deg: float
    n: int
    grid_n: int
    geometry_name: str
    boundary_file: str
    observation_points: np.ndarray | None
    amplitude: float
    phase: float
    eta: float | None


class ComputeWorker(QObject):
    done = Signal(object)
    error = Signal(str)
    status = Signal(str)

    def __init__(self, p: ComputeParams):
        super().__init__()
        self.p = p

    @Slot()
    def run(self):
        try:
            tic = perf_counter()
            p = self.p
            self.status.emit('准备障碍物边界…')
            if p.geometry_name == '圆形':
                func = circle
            elif p.geometry_name == '椭圆':
                func = ellipse
            else:
                func = load_boundary_function(p.boundary_file)
            boundary = sample_boundary(func, p.n)
            self.status.emit('组装 BIE 矩阵并求解…')
            solution = solve(boundary, p.k, p.angle_deg, p.eta,
                             amplitude=p.amplitude, phase=p.phase)
            self.status.emit('计算二维散射波场…')
            X, Y, grid = grid_points(boundary, p.grid_n)
            us = scattered_at(solution, grid).reshape(X.shape)
            ut = us + incident(X+1j*Y, p.k, p.angle_deg,
                               amplitude=p.amplitude, phase=p.phase)
            if p.observation_points is not None:
                self.status.emit('计算导入观测点的复数波场…')
                points = p.observation_points
                obs_us = scattered_at(solution, points)
                obs_ut = obs_us + incident(points[:, 0]+1j*points[:, 1],
                                           p.k, p.angle_deg, amplitude=p.amplitude,
                                           phase=p.phase)
            else:
                points, obs_us, obs_ut = grid, us.ravel(), ut.ravel()
            self.done.emit({
                'solution': solution,
                'X': X, 'Y': Y, 'us': us, 'ut': ut,
                'points': points, 'obs_us': obs_us, 'obs_ut': obs_ut,
                'seconds': perf_counter()-tic,
                'imported': p.observation_points is not None,
                'params': p,
            })
        except Exception as exc:
            self.error.emit(f'{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}')


class SettingsDialog(QDialog):
    def __init__(self, amp, phase, eta, parent=None):
        super().__init__(parent)
        self.setWindowTitle('高级参数')
        self.setMinimumWidth(310)
        layout = QFormLayout(self)
        self.amp = QDoubleSpinBox()
        self.amp.setRange(0.0, 1000.)
        self.amp.setDecimals(3)
        self.amp.setValue(amp)
        self.phase = QDoubleSpinBox()
        self.phase.setRange(-1000, 1000)
        self.phase.setDecimals(3)
        self.phase.setSuffix(' rad')
        self.phase.setValue(phase)
        self.eta = QDoubleSpinBox()
        self.eta.setRange(0, 1000)
        self.eta.setDecimals(3)
        self.eta.setSpecialValueText('自动：η = k')
        self.eta.setValue(0 if eta is None else eta)
        layout.addRow('入射幅值 A', self.amp)
        layout.addRow('初始相位 φ', self.phase)
        layout.addRow('CFIE 参数 η', self.eta)
        msg = QLabel('设为 0 表示 η = k。求解外部声软 Dirichlet 问题。')
        msg.setWordWrap(True)
        layout.addRow(msg)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('时谐声软障碍散射问题的边界积分方程方法 · Scattering Lab')
        self.resize(1240, 800)
        self.boundary_file = ''
        self.observation_points = None
        self.result = None
        self.amplitude, self.phase, self.eta = 1.0, 0.0, None
        self.thread = None
        self.worker = None
        self._init_ui()
        self._draw_welcome()
        self.shape.currentIndexChanged.connect(self.preview_boundary)
        self.n.valueChanged.connect(self._inputs_changed)
        self.k.valueChanged.connect(self._inputs_changed)
        self.angle.valueChanged.connect(self._inputs_changed)
        self.grid_n.valueChanged.connect(self._inputs_changed)

    def _init_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        heading = QLabel('时谐声软障碍散射问题的边界积分方程方法')
        heading.setFont(QFont('Microsoft YaHei', 17, QFont.Bold))
        heading.setStyleSheet('color: #193958; padding: 5px 0 2px 0;')
        main_layout.addWidget(heading)
        sub = QLabel('二维 Helmholtz · 组合场积分方程 (CFIE) · Nyström / Kress 求积')
        sub.setStyleSheet('color: #64748b; padding-bottom: 5px;')
        main_layout.addWidget(sub)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter, 1)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(290)
        left_scroll.setMaximumWidth(360)
        panel = QWidget()
        panel_l = QVBoxLayout(panel)
        panel_l.setSpacing(12)
        left_scroll.setWidget(panel)
        splitter.addWidget(left_scroll)

        settings = QGroupBox('1 · 入射波与离散参数')
        form = QFormLayout(settings)
        self.k = QDoubleSpinBox()
        self.k.setRange(0.1, 25.0)
        self.k.setDecimals(2)
        self.k.setValue(3.0)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-360.0, 360.0)
        self.angle.setValue(0.0)
        self.angle.setSuffix(' °')
        self.n = QSpinBox()
        self.n.setRange(32, 512)
        self.n.setSingleStep(2)
        self.n.setValue(96)
        self.grid_n = QSpinBox()
        self.grid_n.setRange(61, 301)
        self.grid_n.setSingleStep(20)
        self.grid_n.setValue(121)
        form.addRow('波数 k', self.k)
        form.addRow('入射方向 α', self.angle)
        form.addRow('边界节点 N', self.n)
        form.addRow('每轴绘图点数', self.grid_n)
        advanced = QPushButton('高级参数：幅值 / 相位 / η')
        advanced.clicked.connect(self.open_settings)
        form.addRow(advanced)
        panel_l.addWidget(settings)

        obstacle = QGroupBox('2 · 障碍物边界')
        v = QVBoxLayout(obstacle)
        self.shape = QComboBox()
        self.shape.addItems(['圆形', '椭圆', '自定义 Python 函数'])
        v.addWidget(self.shape)
        preview_button = QPushButton('预览障碍物边界')
        preview_button.clicked.connect(self.preview_boundary)
        v.addWidget(preview_button)
        btn = QPushButton('选择本地 boundary(t) 函数…')
        btn.clicked.connect(self.select_boundary)
        v.addWidget(btn)
        self.file_label = QLineEdit('未选择（仅自定义模式需要）')
        self.file_label.setReadOnly(True)
        v.addWidget(self.file_label)
        tip = QLabel('自定义接口：boundary(t) → (x, y)，t 为 NumPy 数组。只选择可信的 .py 文件。')
        tip.setWordWrap(True)
        tip.setStyleSheet('color: #64748b; font-size: 11px;')
        v.addWidget(tip)
        panel_l.addWidget(obstacle)

        controls = QGroupBox('3 · 计算与显示')
        v = QVBoxLayout(controls)
        self.run_button = QPushButton('▶  开始计算')
        self.run_button.setObjectName('runButton')
        self.run_button.setMinimumHeight(40)
        self.run_button.clicked.connect(self.start_compute)
        v.addWidget(self.run_button)
        self.quantity = QComboBox()
        self.quantity.addItems(['散射场 · 实部', '散射场 · 虚部', '散射场 · 模',
                                '总场 · 实部', '总场 · 虚部', '总场 · 模'])
        self.quantity.currentIndexChanged.connect(self.redraw)
        v.addWidget(QLabel('显示的物理量'))
        v.addWidget(self.quantity)
        self.status_label = QLabel('状态：就绪')
        self.status_label.setWordWrap(True)
        self.time_label = QLabel('耗时：—')
        self.residual_label = QLabel('相对残差：—')
        for lbl in [self.status_label, self.time_label, self.residual_label]:
            v.addWidget(lbl)
        panel_l.addWidget(controls)

        files = QGroupBox('4 · 导入与导出')
        v = QVBoxLayout(files)
        b = QPushButton('导入观测点 (.mat / .csv)')
        b.clicked.connect(self.import_points)
        v.addWidget(b)
        self.points_label = QLabel('未导入：导出时使用绘图网格')
        self.points_label.setWordWrap(True)
        self.points_label.setStyleSheet('color: #64748b; font-size: 11px;')
        v.addWidget(self.points_label)
        self.export_mat_button = QPushButton('保存复数数值数据 (.mat)')
        self.export_mat_button.clicked.connect(self.export_mat)
        self.export_png_button = QPushButton('保存当前波场图 (.png)')
        self.export_png_button.clicked.connect(self.export_png)
        self.export_mat_button.setEnabled(False)
        self.export_png_button.setEnabled(False)
        v.addWidget(self.export_mat_button)
        v.addWidget(self.export_png_button)
        panel_l.addWidget(files)
        panel_l.addStretch(1)
        self.input_controls = [self.k, self.angle, self.n, self.grid_n, advanced,
                               self.shape, preview_button, btn, b]

        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)
        plot_page = QWidget()
        plot_layout = QVBoxLayout(plot_page)
        self.fig = Figure(figsize=(7, 6), dpi=100, tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        plot_layout.addWidget(self.canvas)
        self.tabs.addTab(plot_page, '波场图 / 障碍边界')
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['x', 'y', 'Re(uˢ)', 'Im(uˢ)', '|uˢ|'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.table, '观测点数据（前 150 行）')
        self.setStyleSheet('''
            QMainWindow, QWidget { background: #f7f9fc; color: #233447; }
            QGroupBox { font-weight: bold; border: 1px solid #d6dfeb;
                        border-radius: 8px; margin-top: 10px; padding: 12px 8px 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit, QTableWidget {
                background: white; border: 1px solid #ccd7e4; border-radius: 4px; padding: 5px;
            }
            QPushButton { background: #e8eff7; border: 1px solid #c8d6e5;
                          border-radius: 5px; padding: 8px; }
            QPushButton:hover { background: #d7e6f5; }
            QPushButton:disabled { color: #8a98a6; }
            QPushButton#runButton { background: #1866a4; color: white; font-weight: bold; }
            QPushButton#runButton:hover { background: #0e548c; }
        ''')

    def _draw_welcome(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        tt = np.linspace(0, 2*np.pi, 300)
        ax.fill(np.cos(tt), np.sin(tt), color='#243c52')
        ax.plot(np.cos(tt), np.sin(tt), color='#3976a8', lw=2)
        ax.set_title('Sound-soft scattering: click Run')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        ax.grid(alpha=0.15)
        self.canvas.draw_idle()

    def open_settings(self):
        d = SettingsDialog(self.amplitude, self.phase, self.eta, self)
        if d.exec() == QDialog.Accepted:
            self.amplitude = d.amp.value()
            self.phase = d.phase.value()
            self.eta = d.eta.value() or None
            self._inputs_changed()

    def _inputs_changed(self, *_):
        """Never export an old field after changing its input parameters."""
        self.result = None
        self.export_mat_button.setEnabled(False)
        self.export_png_button.setEnabled(False)
        self.status_label.setText('状态：参数已更改，请重新计算')

    def preview_boundary(self, *_):
        if self.thread is not None:
            return
        self._inputs_changed()
        try:
            name = self.shape.currentText()
            if name == '圆形':
                func = circle
            elif name == '椭圆':
                func = ellipse
            elif self.boundary_file:
                func = load_boundary_function(self.boundary_file)
            else:
                self._draw_welcome()
                return
            b = sample_boundary(func, self.n.value())
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            ax.fill(b.z.real, b.z.imag, color='#243345', alpha=.85)
            ax.plot(np.r_[b.z.real, b.z.real[0]],
                    np.r_[b.z.imag, b.z.imag[0]], color='#2e87bf', linewidth=2)
            ax.set_aspect('equal')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_title('Obstacle boundary (preview)')
            ax.grid(alpha=.2)
            self.canvas.draw_idle()
            self.status_label.setText('状态：边界预览完成，请点击开始计算')
        except Exception as exc:
            self.status_label.setText(f'状态：无法预览边界：{exc}')

    def select_boundary(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择边界函数', '', 'Python (*.py)')
        if not path:
            return
        try:
            func = load_boundary_function(path)
            sample_boundary(func, self.n.value())
        except Exception as e:
            QMessageBox.warning(self, '边界加载失败', str(e))
            return
        self.boundary_file = path
        self.file_label.setText(path)
        self.shape.setCurrentIndex(2)
        self.preview_boundary()

    def import_points(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择观测点', '',
                                              'Data (*.mat *.csv);;MAT (*.mat);;CSV (*.csv)')
        if not path:
            return
        try:
            self.observation_points = load_points(path)
        except Exception as e:
            QMessageBox.warning(self, '观测点格式错误', str(e))
            return
        self.points_label.setText(f'已导入 {len(self.observation_points)} 个点：{Path(path).name}')
        self.status_label.setText('状态：数据已上传，请点击开始计算更新观测点波场')
        self.result = None
        self.export_mat_button.setEnabled(False)
        self.export_png_button.setEnabled(False)
        self._draw_welcome()

    def start_compute(self):
        if self.thread is not None:
            return
        if self.shape.currentIndex() == 2 and not self.boundary_file:
            QMessageBox.warning(self, '缺少边界', '自定义模式下需要先选择 .py 函数文件。')
            return
        # Protect the UI from changing inputs while the worker is active.
        p = ComputeParams(k=self.k.value(), angle_deg=self.angle.value(),
                          n=self.n.value(), grid_n=self.grid_n.value(),
                          geometry_name=self.shape.currentText(),
                          boundary_file=self.boundary_file,
                          observation_points=self.observation_points,
                          amplitude=self.amplitude, phase=self.phase, eta=self.eta)
        if p.n % 2:
            QMessageBox.warning(self, 'N 必须为偶数', '请使用 32、64、96、128 等偶数。')
            return
        self.run_button.setEnabled(False)
        for control in self.input_controls:
            control.setEnabled(False)
        self.export_mat_button.setEnabled(False)
        self.export_png_button.setEnabled(False)
        self.status_label.setText('状态：计算中…')
        self.thread = QThread(self)
        self.worker = ComputeWorker(p)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.status.connect(lambda s: self.status_label.setText(f'状态：{s}'))
        self.worker.done.connect(self.on_compute_done)
        self.worker.error.connect(self.on_compute_error)
        self.worker.done.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._worker_finished)
        self.thread.start()

    @Slot()
    def _worker_finished(self):
        if self.thread:
            self.thread.deleteLater()
        self.thread = None
        self.worker = None
        self.run_button.setEnabled(True)
        for control in self.input_controls:
            control.setEnabled(True)

    @Slot(object)
    def on_compute_done(self, result):
        self.result = result
        self.status_label.setText('状态：计算完成')
        self.time_label.setText(
            f'耗时：求解 {result["solution"].solve_seconds:.3f} s；总计 {result["seconds"]:.3f} s')
        self.residual_label.setText(f'离散方程相对残差：{result["solution"].residual:.2e}')
        self.export_mat_button.setEnabled(True)
        self.export_png_button.setEnabled(True)
        self.redraw()
        self.refresh_table()

    @Slot(str)
    def on_compute_error(self, details):
        self.status_label.setText('状态：计算失败')
        QMessageBox.critical(self, '计算失败', details[:4000])

    @Slot()
    def redraw(self, *_):
        if self.result is None:
            return
        r = self.result
        display = self.quantity.currentIndex()
        val = r['us'] if display < 3 else r['ut']
        kind = display % 3
        arr = (np.real(val), np.imag(val), np.abs(val))[kind]
        # Matplotlib may lack Chinese glyphs on a teacher's Windows PC.
        # Keep Chinese in the Qt widgets; use portable math notation in plots.
        plot_labels = [
            'Re(scattered field)', 'Im(scattered field)', '|scattered field|',
            'Re(total field)', 'Im(total field)', '|total field|',
        ]
        label = plot_labels[display]
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='Observation points')
        ax.set_title(f'{label}   (k={r["params"].k:g}, $\\alpha$={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
, r'$\\mathrm{Im}(u^s)
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='观测点')
        ax.set_title(f'{label}   (k={r["params"].k:g}, α={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
, r'$|u^s|
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='观测点')
        ax.set_title(f'{label}   (k={r["params"].k:g}, α={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
,
            r'$\\mathrm{Re}(u^{tot})
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='观测点')
        ax.set_title(f'{label}   (k={r["params"].k:g}, α={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
, r'$\\mathrm{Im}(u^{tot})
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='观测点')
        ax.set_title(f'{label}   (k={r["params"].k:g}, α={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
, r'$|u^{tot}|
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='观测点')
        ax.set_title(f'{label}   (k={r["params"].k:g}, α={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
,
        ]
        label = plot_labels[display]
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        X, Y = r['X'], r['Y']
        masked = np.ma.masked_invalid(arr)
        cmap = 'viridis' if kind == 2 else 'RdBu_r'
        if kind != 2:
            bound = np.nanmax(np.abs(arr))
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           vmin=-bound, vmax=bound, interpolation='nearest')
        else:
            im = ax.imshow(masked, cmap=cmap, origin='lower',
                           extent=[X.min(), X.max(), Y.min(), Y.max()],
                           interpolation='nearest')
        self.fig.colorbar(im, ax=ax, shrink=0.82, label=label)
        z = r['solution'].boundary.z
        ax.fill(z.real, z.imag, color='#243345', zorder=5)
        ax.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]],
                color='white', linewidth=1.4, zorder=6)
        if r['imported'] and len(r['points']) <= 150:
            ax.scatter(r['points'][:, 0], r['points'][:, 1], s=6, c='#222222',
                       alpha=.65, zorder=7, label='观测点')
        ax.set_title(f'{label}   (k={r["params"].k:g}, α={r["params"].angle_deg:g}°)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        self.canvas.draw_idle()

    def refresh_table(self):
        if self.result is None:
            return
        p, us = self.result['points'], self.result['obs_us']
        count = min(len(p), 150)
        self.table.setRowCount(count)
        for i in range(count):
            values = [p[i, 0], p[i, 1], us[i].real, us[i].imag, abs(us[i])]
            for j, v in enumerate(values):
                item = QTableWidgetItem(f'{v:.6g}')
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, item)

    def export_mat(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '导出复数波场数据',
                                              'scattering_result.mat', 'MAT (*.mat)')
        if not path:
            return
        if not path.lower().endswith('.mat'):
            path += '.mat'
        try:
            r = self.result
            save_results(path, r['points'], r['obs_us'], r['obs_ut'],
                         k=r['params'].k, angle_deg=r['params'].angle_deg)
            self.status_label.setText(f'状态：已保存数据 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '导出失败', str(e))

    def export_png(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, '保存当前图像',
                                              'scattering_field.png', 'PNG (*.png)')
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=220, facecolor='white')
            self.status_label.setText(f'状态：已保存图像 {Path(path).name}')
        except Exception as e:
            QMessageBox.warning(self, '图片保存失败', str(e))

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, '计算尚未结束', '请先完成当前计算再关闭程序。')
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('Scattering Lab')
    app.setStyle('Fusion')
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
