import matplotlib.pyplot as plt
import numpy as np

years = np.arange(1910, 2001, 10)
population = np.array([
    92_228_496, 106_021_537, 123_202_624, 132_164_569, 151_325_798,
    179_323_175, 203_211_926, 226_545_805, 248_709_873, 281_421_906,
])
target_year = 2010
actual_population = 308_745_538
nodes = (years - 2000) / 10
values = population / 1_000_000


def newton(points):
    coefficients = values.copy()
    for order in range(1, len(nodes)):
        coefficients[order:] = ((coefficients[order:] - coefficients[order - 1:-1])
                                / (nodes[order:] - nodes[:-order]))
    result = coefficients[-1]
    for i in range(len(nodes) - 2, -1, -1):
        result = coefficients[i] + (points - nodes[i]) * result
    return result


def spline_coefficients():
    steps = np.diff(nodes)
    slopes = np.diff(values) / steps
    diagonal = 2 * (steps[:-1] + steps[1:])
    right_side = 6 * np.diff(slopes)
    for i in range(1, len(diagonal)):
        factor = steps[i] / diagonal[i - 1]
        diagonal[i] -= factor * steps[i]
        right_side[i] -= factor * right_side[i - 1]
    moments = np.zeros(len(nodes))
    for i in range(len(diagonal) - 1, -1, -1):
        moments[i + 1] = (right_side[i] - steps[i + 1] * moments[i + 2]) / diagonal[i]
    return (
        values[:-1],
        slopes - steps * (2 * moments[:-1] + moments[1:]) / 6,
        moments[:-1] / 2,
        np.diff(moments) / (6 * steps),
    )


def spline(points):
    interval = np.clip(np.searchsorted(nodes, points, side="right") - 1, 0, len(nodes) - 2)
    offset = points - nodes[interval]
    a, b, c, d = coefficients
    return a[interval] + offset * (b[interval] + offset * (c[interval] + offset * d[interval]))


coefficients = spline_coefficients()
matrix = np.column_stack((np.ones_like(nodes), nodes, nodes**2))
least_squares_coefficients = np.linalg.lstsq(matrix, values, rcond=None)[0]
methods = {
    "Полином Ньютона": newton,
    "Кубический сплайн": spline,
    "Квадратичный МНК": lambda points: np.polynomial.polynomial.polyval(points, least_squares_coefficients),
}

print(f"Население США в {target_year} году: {actual_population} чел.\n")
for method_name, method in methods.items():
    prediction = method((target_year - 2000) / 10) * 1_000_000
    error = abs(prediction - actual_population)
    print(f"{method_name}: {prediction:.0f} чел., погрешность {error:.0f} чел. ({100 * error / actual_population:.3f}%)")

plot_years = np.linspace(years[0], target_year, 500)
figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for axis in axes:
    for method_name, method in methods.items():
        axis.plot(plot_years, method((plot_years - 2000) / 10), label=method_name)
    axis.scatter(years, values, color="black", label="Переписи 1910–2000", zorder=3)
    axis.scatter(target_year, actual_population / 1_000_000, color="red", marker="x", label="Перепись 2010", zorder=3)
    axis.set(xlabel="Год", ylabel="Население, млн чел.")
    axis.grid(alpha=0.3)
axes[0].set_title("Приближение населения США")
axes[0].legend()
axes[1].set(title="Прогноз на 2010 год", xlim=(1990, 2011), ylim=(240, 345))
plt.show()
