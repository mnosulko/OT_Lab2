import numpy as np

def f(x):
    return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2

def grad(x):
    return np.array([
        -2*(1 - x[0]) - 400*x[0]*(x[1] - x[0]**2),
        200*(x[1] - x[0]**2)
    ])

def hessian(x):
    return np.array([
        [2 - 400*(x[1] - 3*x[0]**2), -400*x[0]],
        [-400*x[0], 200]
    ])

def newton(x0):
    x = x0
    values = []
    errors = []

    for i in range(10000):
        g = grad(x)
        H = hessian(x)

        d = np.linalg.solve(H, -g)  # замість обернення

        x_new = x + d

        values.append(f(x))
        errors.append(np.linalg.norm(x_new - x))

        if abs(f(x_new) - f(x)) < 1e-6:
            break

        x = x_new

    return x, values, errors, i


x, values, errors, it = newton(np.array([2, 4]))

print("=== Newton Method ===")
print("Start point: [2, 4]")
print(f"Final point: {x}")
print(f"Function value at minimum: {values[-1]:.6f}")
print(f"Iterations: {it}")
print(f"Final error: {errors[-1]:.6f}")


x, values, errors, it = newton(np.array([-2, 10]))

print("\n=== Newton Method ===")
print("Start point: [-2, 10]")
print(f"Final point: {x}")
print(f"Function value at minimum: {values[-1]:.6f}")
print(f"Iterations: {it}")
print(f"Final error: {errors[-1]:.6f}")