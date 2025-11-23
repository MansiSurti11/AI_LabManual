import numpy as np


class HopfieldNetwork:
    def __init__(self, size):
        self.size = size
        self.weights = np.zeros((size, size))

    def train(self, patterns):
        for p in patterns:
            p = np.array(p)
            self.weights += np.outer(p, p)
        np.fill_diagonal(self.weights, 0)
        self.weights /= len(patterns)

    def recall(self, pattern, steps=5):
        pattern = np.array(pattern)
        for _ in range(steps):
            for i in range(self.size):
                net_input = np.dot(self.weights[i], pattern)
                pattern[i] = 1 if net_input >= 0 else -1
        return pattern

    def energy(self, pattern):
        p = np.array(pattern)
        return -0.5 * np.dot(p, np.dot(self.weights, p))


# --- (A) Associative Memory: 10x10 Hopfield Network ---

# Generate random binary patterns (+1/-1) for training
np.random.seed(42)
patterns = [np.random.choice([-1, 1], size=100) for _ in range(10)]

# Initialize Hopfield network
hopfield = HopfieldNetwork(100)
hopfield.train(patterns)

# Test recall and error correcting capability
noisy_pattern = patterns[0].copy()
flip_indices = np.random.choice(100, size=10, replace=False)
for idx in flip_indices:
    noisy_pattern[idx] *= -1

recalled_pattern = hopfield.recall(noisy_pattern, steps=10)
corrected_bits = (patterns[0] == recalled_pattern).sum()
print(f"Error correction: {corrected_bits}/100 bits corrected")

# --- (B) Capacity Estimation of Hopfield Network ---

max_patterns = 20
print("\nCapacity Check (Perfect Recall):")
for n in range(1, max_patterns + 1):
    hn = HopfieldNetwork(100)
    train_patterns = [np.random.choice([-1, 1], size=100) for _ in range(n)]
    hn.train(train_patterns)
    recalled = hn.recall(train_patterns[0], steps=10)
    accuracy = (train_patterns[0] == recalled).sum() / 100
    print(f"Patterns: {n}, Recall accuracy: {accuracy:.2f}")


# --- (C) Eight-rook Problem with Hopfield Network ---

def eight_rook_energy(x):
    N = 8
    # x: flattened N*N array, binary {0,1}
    x = np.array(x).reshape(N, N)
    # Energy terms:
    row_term = np.sum((np.sum(x, axis=1) - 1) ** 2)
    col_term = np.sum((np.sum(x, axis=0) - 1) ** 2)
    num_rook_term = (np.sum(x) - N) ** 2
    energy = 0.5 * (row_term + col_term + num_rook_term)
    return energy


# Example: random initial configuration
x_init = np.zeros(64)
x_init[:8] = 1
np.random.shuffle(x_init)

print(f"Eight-rook initial energy: {eight_rook_energy(x_init)}")


# Use simple dynamics to minimize energy, update one bit at a time
def optimize_rooks(x_init, steps=200):
    x = x_init.copy()
    for _ in range(steps):
        for i in range(len(x)):
            # Try flipping each bit, keep if lowers energy
            x_test = x.copy()
            x_test[i] = 1 - x_test[i]
            if eight_rook_energy(x_test) < eight_rook_energy(x):
                x = x_test
    return x


solution = optimize_rooks(x_init, steps=500)
print("Eight-rook solution:", solution.reshape(8, 8))
print("Final energy:", eight_rook_energy(solution))


# --- (D) TSP for 10 cities: Hopfield Formulation ---

def tsp_energy(x, dist_mat, A=500, B=500, C=200):
    N = dist_mat.shape[0]
    x = np.array(x).reshape(N, N)
    # Constraint: Each city visited once
    row_term = np.sum((np.sum(x, axis=1) - 1) ** 2)
    # Constraint: Each position contains one city
    col_term = np.sum((np.sum(x, axis=0) - 1) ** 2)
    # Cost term: path distance
    cost_term = 0
    for i in range(N):
        for j in range(N):
            for k in range(N):
                cost_term += dist_mat[i, j] * x[i, k] * x[j, (k + 1) % N]
    energy = A * row_term + B * col_term + C * cost_term
    return energy


N_cities = 10
# Random distances
np.random.seed(1)
dist_mat = np.random.randint(1, 100, size=(N_cities, N_cities))
x_init = np.zeros(N_cities * N_cities)
x_init[:N_cities] = 1
np.random.shuffle(x_init)

print(f"TSP initial energy: {tsp_energy(x_init, dist_mat)}")


def optimize_tsp(x_init, dist_mat, steps=1000):
    x = x_init.copy()
    for _ in range(steps):
        for i in range(len(x)):
            x_test = x.copy()
            x_test[i] = 1 - x_test[i]
            if tsp_energy(x_test, dist_mat) < tsp_energy(x, dist_mat):
                x = x_test
    return x


tsp_solution = optimize_tsp(x_init, dist_mat, steps=1500)
print("TSP solution (city order matrix):", tsp_solution.reshape(N_cities, N_cities))
print("Final TSP energy:", tsp_energy(tsp_solution, dist_mat))

# How many weights in this TSP Hopfield network?
print(f"Weights needed: {(N_cities * N_cities) ** 2}")