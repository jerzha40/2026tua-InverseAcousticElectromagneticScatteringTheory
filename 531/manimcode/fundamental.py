from manim import *


class Fundamental(Scene):
    def construct(self):

        eq1 = MathTex(r"(\Delta+k^2)\Phi(x,y)=-\delta_y(x)")

        eq2 = MathTex(r"\Phi(x,y)=\frac{i}{4}H_0^{(1)}(k|x-y|)")

        self.play(Write(eq1), run_time=2)
        self.wait(1)

        self.play(Transform(eq1, eq2), run_time=3, rate_func=smooth)

        self.wait(2)
