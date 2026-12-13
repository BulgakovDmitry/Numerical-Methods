import matplotlib.pyplot as plt
import numpy as np

point = 1.0
steps = 2.0 / 2.0**np.arange(1, 22)


def differentiate(function, argument, step):
    first = (function(argument + step) - function(argument - step)) / (2 * step)
    second = (function(argument + 2 * step) - function(argument - 2 * step)) / (4 * step)
    third = (function(argument + 3 * step) - function(argument - 3 * step)) / (6 * step)
    return (
        (function(argument + step) - function(argument)) / step,
        (function(argument) - function(argument - step)) / step,
        first,
        4 / 3 * first - 1 / 3 * second,
        3 / 2 * first - 3 / 5 * second + 1 / 10 * third,
    )


functions = {
    r"\sin(x^2)": (lambda x: np.sin(x**2), lambda x: 2 * x * np.cos(x**2)),
    r"\cos(\sin x)": (lambda x: np.cos(np.sin(x)), lambda x: -np.sin(np.sin(x)) * np.cos(x)),
    r"e^{\sin(\cos x)}": (
        lambda x: np.exp(np.sin(np.cos(x))),
        lambda x: -np.exp(np.sin(np.cos(x))) * np.cos(np.cos(x)) * np.sin(x),
    ),
    r"\ln(x+3)": (lambda x: np.log(x + 3), lambda x: 1 / (x + 3)),
    r"\sqrt{x+3}": (lambda x: np.sqrt(x + 3), lambda x: 1 / (2 * np.sqrt(x + 3))),
}
method_names = ("Правая разность", "Левая разность", "Центральная разность", "4-й порядок", "6-й порядок")

for formula, (function, derivative) in functions.items():
    exact = derivative(point)
    print(f"\nf(x) = {formula}, f'({point:g}) = {exact:.10f}")
    plt.figure(figsize=(9, 6))
    for method_name, approximation in zip(method_names, differentiate(function, point, steps)):
        errors = abs(approximation - exact)
        best = np.argmin(errors)
        print(f"{method_name}: минимальная погрешность {errors[best]:.3e}, h = {steps[best]:.3e}")
        plt.loglog(steps, np.where(errors > 0, errors, np.nan), '.-', label=method_name)
    plt.title(rf"$f(x) = {formula}$, $x_0 = {point:g}$")
    plt.xlabel("Шаг h")
    plt.ylabel("Абсолютная погрешность")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

plt.show()
