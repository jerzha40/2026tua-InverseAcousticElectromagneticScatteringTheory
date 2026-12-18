"""Independent formula clips for the Blender VSE.

Render all scenes (from manimcode/):
    python -m manim -qh --fps 24 -t -a wave_formulas.py

Or replace -a with a scene name after the filename.
All arrows in the complex-wave examples represent (Re U, Im U, 0),
not physical particle velocities.
"""

from manim import *


def play_formulas(scene, *formulas):
    """Write the first formula, then morph the entire formula at each step."""
    equations = []
    for formula in formulas:
        eq = MathTex(formula).scale(1.25)
        if eq.width > config.frame_width - 1.5:
            eq.scale_to_fit_width(config.frame_width - 1.5)
        equations.append(eq)

    current = equations[0]
    scene.play(Write(current), run_time=2)
    scene.wait(1)

    for target in equations[1:]:
        scene.play(Transform(current, target), run_time=3, rate_func=smooth)
        scene.wait(2)


class PlaneWave(Scene):
    def construct(self):
        play_formulas(
            self,
            r"U(x,t)=e^{i(kx_1-\omega t)}",
            r"U(x,t)=\cos(kx_1-\omega t)+i\sin(kx_1-\omega t)",
            r"\mathbf{F}(x,t)=\begin{pmatrix}\cos(kx_1-\omega t)\\\sin(kx_1-\omega t)\\0\end{pmatrix}",
        )


class RotatingField(Scene):
    def construct(self):
        play_formulas(
            self,
            r"\mathbf{F}(x,0)=\begin{pmatrix}x_2\\-x_1\\0\end{pmatrix}",
            r"\mathbf{F}(x,t)=R(\pi t)\mathbf{F}(x,0)",
            r"\mathbf{F}(x,t)=\begin{pmatrix}x_2\cos(\pi t)+x_1\sin(\pi t)\\x_2\sin(\pi t)-x_1\cos(\pi t)\\0\end{pmatrix}",
        )


class ComplexRepresentation(Scene):
    def construct(self):
        play_formulas(
            self,
            r"U(x,t)=a(x,t)+ib(x,t)",
            r"U(x,t)=|U(x,t)|e^{i\theta(x,t)}",
            r"\mathbf{F}(x,t)=\begin{pmatrix}\operatorname{Re}U\\\operatorname{Im}U\\0\end{pmatrix}",
            r"\mathbf{F}(x,t)=|U(x,t)|\begin{pmatrix}\cos\theta(x,t)\\\sin\theta(x,t)\\0\end{pmatrix}",
        )


class OutgoingWave(Scene):
    def construct(self):
        play_formulas(
            self,
            r"\Phi(x,y)=\frac{i}{4}H_0^{(1)}(k|x-y|)",
            r"U(x,t)=e^{-i\omega t}\frac{i}{4}H_0^{(1)}(kr),\qquad r=|x-y|",
            r"U(x,t)\sim\frac{e^{i(kr-\omega t+\pi/4)}}{\sqrt{8\pi kr}},\qquad kr\to\infty",
        )


class SoundSoftScattering(Scene):
    def construct(self):
        play_formulas(
            self,
            r"u^{i}(x)=e^{ikx\cdot d},\qquad |d|=1",
            r"u=u^{i}+u^{s}",
            r"u|_{\partial D}=0\quad\Longrightarrow\quad u^{s}|_{\partial D}=-u^{i}|_{\partial D}",
            r"\begin{aligned}(\Delta+k^2)u^{s}&=0 &&\text{in }\mathbb{R}^2\setminus\overline D,\\u^{s}&=-u^{i} &&\text{on }\partial D,\\\sqrt r(\partial_r u^{s}-iku^{s})&\to0 &&\text{as }r=|x|\to\infty.\end{aligned}",
        )
