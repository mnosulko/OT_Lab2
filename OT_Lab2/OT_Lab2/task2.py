import numpy as np
from task1 import grad
from task1 import f

def quasi_newton(x0):
    x = x0
    H = np.eye(2)

    values = []
    errors = []
    iteration = 0

    for i in range(10000):
        iteration += 1

        g = grad(x)
        d = -H @ g
        x_new = x + 0.01 * d

        s = x_new - x
        y = grad(x_new) - g

        if y @ s == 0:
            break

        rho = 1.0 / (y @ s)
        I = np.eye(2)

        H = (I - rho*np.outer(s, y)) @ H @ (I - rho*np.outer(y, s)) + rho*np.outer(s, s)

        values.append(f(x))
        errors.append(np.linalg.norm(s))

        if abs(f(x_new) - f(x)) < 1e-6:
            break

        x = x_new

    return x, values, errors, iteration

x, values, errors, it = quasi_newton(np.array([2, 4]))

print("=== Quasi-Newton Method ===")
print("Start point: [2, 4]")
print("Final point:", x)
print("Function value at minimum:", values[-1])
print("Iterations:", it)
print("Final error:", errors[-1])



x, values, errors, it = quasi_newton(np.array([-2, 10]))

print("\n=== Quasi-Newton Method ===")
print("Start point: [-2, 10]")
print("Final point:", x)
print("Function value at minimum:", values[-1])
print("Iterations:", it)
print("Final error:", errors[-1])