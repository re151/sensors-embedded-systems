import sympy
from sympy import symbols, Matrix, sin, cos, sqrt, atan2
x, y, theta, v, w, dt = symbols('x y theta v w dt')
mx, my = symbols('m_x m_y')
g = Matrix([
x - v / w * sin(theta) + v / w * sin(theta + w * dt),
y + v / w * cos(theta) - v / w * cos(theta + w * dt),
theta + w * dt,
])
Gt = g.jacobian(Matrix([x, y, theta]))
Vt = g.jacobian(Matrix([v, w]))
print('G =')
sympy.pprint(Gt)
print('V =')
sympy.pprint(Vt)

h = Matrix([
sqrt((mx - x)**2 + (my - y)**2),
atan2(my - y, mx - x) - theta,
])
Ht = h.jacobian(Matrix([x, y, theta]))
print('H =')
sympy.pprint(Ht)

# controllo numerico: stessi valori del report
print('G numerica =')
print(Gt.subs({x: 0, y: 0, theta: 0, v: 1.0, w: 0.5, dt: 1.0}).evalf(4))
print('V numerica =')
print(Vt.subs({x: 0, y: 0, theta: 0, v: 1.0, w: 0.5, dt: 1.0}).evalf(4))
print('H numerica =')
print(Ht.subs({x: -2.0, y: -0.5, theta: 0, mx: 0, my: 0}).evalf(4))

#DA METTERE IN LATEX NELLA RELAZIONE
#print('G in LaTeX:', sympy.latex(Gt))
#print('V in LaTeX:', sympy.latex(Vt))
#print('H in LaTeX:', sympy.latex(Ht))

#eval_g = sympy.lambdify((x, y, theta, v, w, dt), g, 'numpy')
#print(eval_g(0.0, 0.0, 0.0, 1.0, 0.5, 1.0))
#print(eval_g(0.0, 0.0, 0.0, 1.0, 0.0, 1.0))