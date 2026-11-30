import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Initial conditions (same as Euler method)
# ==========================================

P1 = np.array([1.0, 0.0])
P2 = np.array([-1.0, 2.0])
P3 = np.array([3.0, 1.0])

V1 = np.array([0.5, 0.8])
V2 = np.array([0.0, 1.0])
V3 = np.array([0.1, 0.1])

m1, m2, m3 = 1.0, 1.0, 1.0

g = 1.0
n = 40000
t = 10

# ==========================================
# 2. Gravitational acceleration
# ==========================================

def acceleration(P1, P2, P3, m1, m2, m3, g=1.0):

    r12 = P2 - P1
    r13 = P3 - P1
    r23 = P3 - P2

    d12 = np.linalg.norm(r12)
    d13 = np.linalg.norm(r13)
    d23 = np.linalg.norm(r23)

    if min(d12, d13, d23) == 0:
        raise ValueError("Two bodies occupy the same position.")

    a1 = g * (
        m2 * r12 / d12**3
        + m3 * r13 / d13**3
    )

    a2 = g * (
        -m1 * r12 / d12**3
        + m3 * r23 / d23**3
    )

    a3 = g * (
        -m1 * r13 / d13**3
        - m2 * r23 / d23**3
    )

    return a1, a2, a3


# ==========================================
# 3. Total energy
# ==========================================

def energy(P1, P2, P3, m1, m2, m3, V1, V2, V3, g=1.0):

    K = 0.5 * (
        m1 * np.dot(V1, V1)
        + m2 * np.dot(V2, V2)
        + m3 * np.dot(V3, V3)
    )

    U = -g * (
        m1 * m2 / np.linalg.norm(P2 - P1)
        + m1 * m3 / np.linalg.norm(P3 - P1)
        + m2 * m3 / np.linalg.norm(P3 - P2)
    )

    return K + U


# ==========================================
# 4. Velocity Verlet simulation
# ==========================================

def three_body_simulation_verlet(
    P1, P2, P3, m1, m2, m3,
    V1, V2, V3, n=40000, t=10, g=1.0
):

    dt = 1 / n
    steps = int(round(n * t))

    P1, P2, P3 = P1.copy(), P2.copy(), P3.copy()
    V1, V2, V3 = V1.copy(), V2.copy(), V3.copy()

    # Preallocate arrays for all stored states
    P1s = np.empty((steps + 1, 2))
    P2s = np.empty((steps + 1, 2))
    P3s = np.empty((steps + 1, 2))
    E = np.empty(steps + 1)

    P1s[0], P2s[0], P3s[0] = P1, P2, P3
    E[0] = energy(
        P1, P2, P3, m1, m2, m3, V1, V2, V3, g
    )

    a1, a2, a3 = acceleration(
        P1, P2, P3, m1, m2, m3, g
    )

    for i in range(steps):

        # Update all positions
        P1_new = P1 + V1 * dt + 0.5 * a1 * dt**2
        P2_new = P2 + V2 * dt + 0.5 * a2 * dt**2
        P3_new = P3 + V3 * dt + 0.5 * a3 * dt**2

        # Calculate new accelerations
        a1_new, a2_new, a3_new = acceleration(
            P1_new, P2_new, P3_new, m1, m2, m3, g
        )

        # Update velocities
        V1 += 0.5 * (a1 + a1_new) * dt
        V2 += 0.5 * (a2 + a2_new) * dt
        V3 += 0.5 * (a3 + a3_new) * dt

        # Replace old positions and accelerations
        P1, P2, P3 = P1_new, P2_new, P3_new
        a1, a2, a3 = a1_new, a2_new, a3_new

        # Store results
        P1s[i + 1] = P1
        P2s[i + 1] = P2
        P3s[i + 1] = P3

        E[i + 1] = energy(
            P1, P2, P3, m1, m2, m3,
            V1, V2, V3, g
        )

    return P1s, P2s, P3s, E


# ==========================================
# 5. Run simulation
# ==========================================

P1v, P2v, P3v, Ev = three_body_simulation_verlet(
    P1, P2, P3, m1, m2, m3,
    V1, V2, V3, n, t, g
)

time = np.arange(len(Ev)) / n


# ==========================================
# 6. Energy error and close encounters
# ==========================================

# Relative energy error in percent
relative_error = np.abs((Ev - Ev[0]) / Ev[0]) * 100

# Find maximum energy error
peak = np.argmax(relative_error)
t_peak = time[peak]

# Calculate distances between each pair
d12 = np.linalg.norm(P2v - P1v, axis=1)
d13 = np.linalg.norm(P3v - P1v, axis=1)
d23 = np.linalg.norm(P3v - P2v, axis=1)

distances = np.column_stack((d12, d13, d23))
pair_names = ["1-2", "1-3", "2-3"]

# Closest encounter at the time of maximum error
pair_at_peak = np.argmin(distances[peak])

# Closest encounter over the entire simulation
i_close, pair_close = np.unravel_index(
    np.argmin(distances), distances.shape
)

print(f"Initial energy: {Ev[0]:.10f}")
print(f"Final energy: {Ev[-1]:.10f}")
print(f"Maximum relative energy error: {relative_error[peak]:.6f}%")
print(f"Time of maximum error: {t_peak:.6f}")

print(
    f"Closest pair at maximum error: "
    f"Bodies {pair_names[pair_at_peak]}"
)

print(
    f"Separation at maximum error: "
    f"{distances[peak, pair_at_peak]:.8f}"
)

print(
    f"Minimum separation overall: "
    f"{distances[i_close, pair_close]:.8f}"
)

print(
    f"Closest encounter: Bodies {pair_names[pair_close]} "
    f"at t = {time[i_close]:.6f}"
)


# ==========================================
# 7. Plot results
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

ax1, ax2 = axes[0]
ax3, ax4 = axes[1]

# Plot 1: Trajectories
ax1.plot(P1v[:, 0], P1v[:, 1], label="Body 1", color="red")
ax1.plot(P2v[:, 0], P2v[:, 1], label="Body 2", color="green")
ax1.plot(P3v[:, 0], P3v[:, 1], label="Body 3", color="blue")

ax1.set_title("Velocity Verlet: trajectories")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_aspect("equal", adjustable="datalim")
ax1.legend()
ax1.grid(True)

# Plot 2: Relative energy error over full simulation
ax2.plot(time, relative_error, color="purple")
ax2.axvline(
    t_peak, color="red", linestyle="--",
    label=f"Peak: {relative_error[peak]:.4f}%"
)

ax2.set_title("Relative energy error")
ax2.set_xlabel("Time")
ax2.set_ylabel("Relative energy error (%)")
ax2.legend()
ax2.grid(True)

# Zoom window around maximum error
window = 0.05
left = max(0, t_peak - window)
right = min(t, t_peak + window)

# Plot 3: Zoomed energy error
ax3.plot(time, relative_error, color="purple")
ax3.axvline(t_peak, color="red", linestyle="--")
ax3.set_xlim(left, right)

ax3.set_title("Zoomed energy error near peak")
ax3.set_xlabel("Time")
ax3.set_ylabel("Relative energy error (%)")
ax3.grid(True)

# Plot 4: Pairwise distances near the encounter
ax4.plot(time, d12, label="Bodies 1-2")
ax4.plot(time, d13, label="Bodies 1-3")
ax4.plot(time, d23, label="Bodies 2-3")

ax4.axvline(t_peak, color="red", linestyle="--")
ax4.set_xlim(left, right)

ax4.set_title("Body separation near energy peak")
ax4.set_xlabel("Time")
ax4.set_ylabel("Distance")
ax4.legend()
ax4.grid(True)

plt.tight_layout()
plt.show()