import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# 1. Parameters
# ==================================================
beta = 0.95
sigma = 2.0
r = 0.03
R = 1.0 + r

# Asset grid
a_min = 0.0
a_max = 20.0
a_size = 500
a_grid = np.linspace(a_min, a_max, a_size)

# Income states and transition matrix
y_states = np.array([0.35, 0.7, 1.0, 1.3, 1.65])
Pi = np.array([
    [0.5, 0.3, 0.1, 0.05, 0.05],
    [0.2, 0.5, 0.2, 0.05, 0.05],
    [0.1, 0.2, 0.4, 0.2, 0.1],
    [0.05, 0.1, 0.2, 0.5, 0.15],
    [0.05, 0.05, 0.1, 0.3, 0.5]
])

num_y = len(y_states)
num_a = len(a_grid)

# ==================================================
# 2. Utility function
# ==================================================
def utility(c):
    """
    CRRA utility.
    If consumption is not positive, assign a very low utility.
    """
    u = np.full_like(c, -1e12, dtype=float)
    feasible = c > 0

    if sigma == 1.0:
        u[feasible] = np.log(c[feasible])
    else:
        u[feasible] = (c[feasible] ** (1.0 - sigma)) / (1.0 - sigma)

    return u

# ==================================================
# 3. Build consumption and utility matrices
# ==================================================
# consumption[i_y, i_a, j_a]
# = y_i + (1+r)a_i - a'_j
consumption = np.empty((num_y, num_a, num_a))

for i_y in range(num_y):
    y = y_states[i_y]
    for i_a in range(num_a):
        a = a_grid[i_a]
        consumption[i_y, i_a, :] = y + R * a - a_grid

utility_matrix = utility(consumption)

# ==================================================
# 4. Value function iteration
# ==================================================
tol = 1e-6
max_iter = 2000

V = np.zeros((num_y, num_a))
V_new = np.zeros((num_y, num_a))
policy_idx = np.zeros((num_y, num_a), dtype=int)

for it in range(max_iter):
    for i_y in range(num_y):
        # expected continuation value for each possible a'
        EV = Pi[i_y, :] @ V   # shape: (num_a,)

        # Bellman RHS for each current asset and each candidate next asset
        RHS = utility_matrix[i_y, :, :] + beta * EV[np.newaxis, :]

        # maximize over a'
        V_new[i_y, :] = np.max(RHS, axis=1)
        policy_idx[i_y, :] = np.argmax(RHS, axis=1)

    diff = np.max(np.abs(V_new - V))
    V[:] = V_new

    if diff < tol:
        print(f"Converged after {it+1} iterations.")
        print(f"Sup norm diff = {diff:.2e}")
        break
else:
    print("Warning: did not converge within max_iter.")

# ==================================================
# 5. Recover policy functions
# ==================================================
asset_policy = a_grid[policy_idx]
consumption_policy = np.empty((num_y, num_a))

for i_y in range(num_y):
    consumption_policy[i_y, :] = y_states[i_y] + R * a_grid - asset_policy[i_y, :]

# ==================================================
# 6. Print some results
# ==================================================
print("\nDimensions:")
print("V:", V.shape)
print("asset_policy:", asset_policy.shape)
print("consumption_policy:", consumption_policy.shape)

mid_y = 2
print("\nFirst 10 values of asset policy for y = 1.0:")
print(asset_policy[mid_y, :10])

print("\nFirst 10 values of consumption policy for y = 1.0:")
print(consumption_policy[mid_y, :10])

# ==================================================
# 7. Plot asset policy
# ==================================================
plt.figure(figsize=(8, 5))
for i_y in range(num_y):
    plt.plot(a_grid, asset_policy[i_y, :], label=f"y = {y_states[i_y]}")
plt.plot(a_grid, a_grid, linestyle="--", linewidth=1, label="45-degree line")
plt.xlabel("Current assets a")
plt.ylabel("Next-period assets a'")
plt.title("Asset Policy Function")
plt.legend()
plt.grid(True)
plt.savefig("asset_policy.png", dpi=300, bbox_inches="tight")
plt.show()

# ==================================================
# 8. Plot consumption policy
# ==================================================
plt.figure(figsize=(8, 5))
for i_y in range(num_y):
    plt.plot(a_grid, consumption_policy[i_y, :], label=f"y = {y_states[i_y]}")
plt.xlabel("Current assets a")
plt.ylabel("Consumption c")
plt.title("Consumption Policy Function")
plt.legend()
plt.grid(True)
plt.savefig("consumption_policy.png", dpi=300, bbox_inches="tight")
plt.show()

binding_constraint = (asset_policy == a_min)
print("\nNumber of states where borrowing constraint binds:")
print(binding_constraint.sum())
