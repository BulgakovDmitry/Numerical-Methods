import matplotlib.pyplot as plt
import numpy as np

accuracy = 1e-10
size = 20
matrix = 10 * np.eye(size)
for offset, value in ((1, 1.0), (2, 0.1)):
    diagonal = np.diag(np.full(size - offset, value), offset)
    matrix += diagonal + diagonal.T
right_side = np.arange(1, size + 1, dtype=float)


def triangular_solve(matrix, right_side, lower=False):
    solution = np.zeros(len(right_side))
    for i in (range(len(solution)) if lower else range(len(solution) - 1, -1, -1)):
        part = matrix[i, :i] @ solution[:i] if lower else matrix[i, i + 1:] @ solution[i + 1:]
        solution[i] = (right_side[i] - part) / matrix[i, i]
    return solution


def gaussian_elimination(matrix, right_side):
    matrix, right_side = matrix.copy(), right_side.copy()
    for column in range(len(right_side)):
        pivot = column + np.argmax(abs(matrix[column:, column]))
        matrix[[column, pivot]] = matrix[[pivot, column]]
        right_side[[column, pivot]] = right_side[[pivot, column]]
        for row in range(column + 1, len(right_side)):
            factor = matrix[row, column] / matrix[column, column]
            matrix[row, column:] -= factor * matrix[column, column:]
            right_side[row] -= factor * right_side[column]
    return triangular_solve(matrix, right_side)


def lu_solve(matrix, right_side):
    lower, upper = np.eye(len(right_side)), np.zeros_like(matrix)
    for i in range(len(right_side)):
        upper[i, i:] = matrix[i, i:] - lower[i, :i] @ upper[:i, i:]
        lower[i + 1:, i] = (matrix[i + 1:, i] - lower[i + 1:, :i] @ upper[:i, i]) / upper[i, i]
    return triangular_solve(upper, triangular_solve(lower, right_side, lower=True))


def iterate(method, relaxation=1.05):
    approximation = np.zeros(len(right_side))
    residual = right_side - matrix @ approximation
    direction, shadow = residual.copy(), residual.copy()
    product = np.zeros_like(residual)
    previous_rho = alpha = omega = 1.0
    history = [np.linalg.norm(residual)]
    while history[-1] > accuracy:
        if method == "jacobi":
            approximation += residual / np.diag(matrix)
        elif method in ("gauss_seidel", "sor"):
            weight = relaxation if method == "sor" else 1.0
            for i in range(len(right_side)):
                approximation[i] += weight * (right_side[i] - matrix[i] @ approximation) / matrix[i, i]
        elif method in ("gradient", "minimal_residual"):
            product = matrix @ residual
            alpha = ((residual @ residual) / (residual @ product) if method == "gradient"
                     else (product @ residual) / (product @ product))
            approximation += alpha * residual
        elif method == "cg":
            product = matrix @ direction
            alpha = (residual @ residual) / (direction @ product)
            approximation += alpha * direction
            next_residual = residual - alpha * product
            direction = next_residual + (next_residual @ next_residual) / (residual @ residual) * direction
            residual = next_residual
        elif method == "bicgstab":
            rho = shadow @ residual
            beta = rho / previous_rho * alpha / omega
            direction = residual + beta * (direction - omega * product) if len(history) > 1 else residual.copy()
            product = matrix @ direction
            alpha = rho / (shadow @ product)
            intermediate = residual - alpha * product
            approximation += alpha * direction
            if np.linalg.norm(right_side - matrix @ approximation) <= accuracy:
                history.append(np.linalg.norm(right_side - matrix @ approximation))
                break
            image = matrix @ intermediate
            omega = (image @ intermediate) / (image @ image)
            approximation += omega * intermediate
            residual = intermediate - omega * image
            previous_rho = rho
        true_residual = right_side - matrix @ approximation
        history.append(np.linalg.norm(true_residual))
        if method not in ("cg", "bicgstab"):
            residual = true_residual
    return approximation, history


direct_methods = {"Гаусс": gaussian_elimination, "LU-разложение": lu_solve}
iteration_methods = {
    "Якоби": "jacobi",
    "Зейдель": "gauss_seidel",
    "Верхняя релаксация (SOR), ω = 1.05": "sor",
    "Градиентный спуск": "gradient",
    "Минимальные невязки": "minimal_residual",
    "Сопряжённые градиенты (CG)": "cg",
    "BiCGStab": "bicgstab",
}

np.set_printoptions(precision=10, suppress=True)
for method_name, solve in direct_methods.items():
    solution = solve(matrix, right_side)
    print(f"{method_name}:\n{solution}\nНевязка: {np.linalg.norm(right_side - matrix @ solution):.3e}\n")

plt.figure(figsize=(10, 6))
for method_name, method in iteration_methods.items():
    solution, history = iterate(method)
    print(f"{method_name}:\n{solution}\nИтераций: {len(history) - 1}, невязка: {history[-1]:.3e}\n")
    plt.semilogy(history, '.-', label=method_name)
plt.xlabel("Номер итерации")
plt.ylabel("Норма невязки ‖b − Ax‖₂")
plt.title("Сходимость итерационных методов")
plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
