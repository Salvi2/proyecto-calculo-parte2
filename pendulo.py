import numpy as np
import matplotlib.pyplot as plt

# Condiciones iniciales
theta0 = np.pi / 12.0
omega0 = -1.0 / 3.0

# Parámetros de tiempo
dt = 0.001
t_max = 10.0
t = np.arange(0, t_max, dt)

def pendulo(t, y):
    theta, omega = y
    return np.array([omega, -np.sin(theta)])

def runge_kutta_4(f, y0, t):
    n = len(t)
    y = np.zeros((n, len(y0)))
    y[0] = y0
    for i in range(n - 1):
        h = t[i+1] - t[i]
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h/2, y[i] + h*k1/2)
        k3 = f(t[i] + h/2, y[i] + h*k2/2)
        k4 = f(t[i] + h, y[i] + h*k3)
        y[i+1] = y[i] + (h/6) * (k1 + 2*k2 + 2*k3 + k4)
    return y

# Resolver
sol = runge_kutta_4(pendulo, [theta0, omega0], t)
theta = sol[:, 0]

# Encontrar primer cruce por cero
cambios_signo = np.where(np.diff(np.sign(theta)))[0]
if len(cambios_signo) > 0:
    t1 = t[cambios_signo[0]]
    print(f"Primer tiempo t1 donde θ(t1) = 0: {t1:.4f} segundos")

# Graficar
plt.figure(figsize=(10, 6))
plt.plot(t, theta, 'b-', linewidth=2)
plt.axhline(0, color='k', linestyle='--', alpha=0.5)
plt.xlabel('Tiempo (s)')
plt.ylabel('θ (rad)')
plt.title('Desplazamiento angular del péndulo no lineal')
plt.grid(True, alpha=0.3)
plt.show()