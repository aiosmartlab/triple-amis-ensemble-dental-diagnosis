"""
pop-AMIS: Population-Based Artificial Multiple Intelligence System

Population-based variant of AMIS used as a decision fusion strategy to
synergize ensemble image segmentation and collective CNN architecture framework.

Implements Equations (12)-(22) from the paper.

Each work package (WP) i has J positions, where J = number of models.
The value Y_ij^t is iteratively updated using 8 Intelligence Boxes (IBs)
derived from simplified metaheuristic operators (ACO, DE, PSO, GA, WOA, ABC, random).
"""

import numpy as np
from copy import deepcopy

from utils import config


def compute_weights_pop(Y: np.ndarray) -> np.ndarray:
    """Eq (12): Z_ij^t = Y_ij^t / sum(Y_id^t) — normalize position values."""
    Y_abs = np.abs(Y) + 1e-10
    return Y_abs / np.sum(Y_abs)


class PopAMIS:
    """Population-based AMIS for decision fusion optimization."""

    IB_LABELS = [
        "IB-1 (ACO)",    # Eq 14
        "IB-2 (DE)",     # Eq 15
        "IB-3 (PSO)",    # Eq 16
        "IB-4 (GA-1)",   # Eq 17
        "IB-5 (GA-2)",   # Eq 18
        "IB-6 (WOA)",    # Eq 19
        "IB-7 (ABC)",    # Eq 20
        "IB-8 (Random)", # Eq 21
    ]
    NUM_IB = config.POP_AMIS_NUM_IB  # 8

    def __init__(
        self,
        fitness_fn,
        J: int = None,
        max_iter: int = None,
        pop_size: int = None,
        alpha: float = None,
        G1: float = None,
        G2: float = None,
        omega: float = None,
        CR: float = None,
        b: float = None,
    ):
        """
        Args:
            fitness_fn: Callable(Z_vector) -> accuracy/dice (float).
                        Evaluates a normalized weight vector.
            J: Dimensionality (number of models to fuse).
            max_iter: Maximum iterations.
            pop_size: Number of work packages (I).
            alpha: Evaporation rate for ACO-style IB.
            G1, G2: Scaling factors for DE/PSO-style IBs.
            omega: Inertia weight for PSO-style IB.
            CR: Crossover rate for GA-style IBs.
            b: Spiral constant for WOA-style IB.
        """
        self.fitness_fn = fitness_fn
        self.J = J or config.NUM_AUG_METHODS
        self.max_iter = max_iter or config.POP_AMIS_MAX_ITER
        self.I = pop_size or config.POP_AMIS_POP_SIZE
        self.alpha = alpha or config.POP_AMIS_ALPHA
        self.G1 = G1 or config.POP_AMIS_G1
        self.G2 = G2 or config.POP_AMIS_G2
        self.omega = omega or config.POP_AMIS_OMEGA
        self.CR = CR or config.POP_AMIS_CR
        self.b = b or config.POP_AMIS_B

        # Scaling factors for Eq 22
        self.F_scale = config.POP_AMIS_F_SCALE
        self.H1 = config.POP_AMIS_H1
        self.H2 = config.POP_AMIS_H2
        self.H3 = config.POP_AMIS_H3

        # Population: I work packages, each of dimension J
        self.population = None       # (I, J)
        self.prev_population = None  # (I, J) for t-2
        self.fitness = None          # (I,)

        # Global best
        self.Y_gbest = None
        self.gbest_accuracy = -np.inf

        # IB tracking statistics for Eq (22)
        # N_b^(t-1): total count of WPs that selected IB b
        self.N_b = np.ones(self.NUM_IB)
        # A_b^(t-1): mean objective function value of WPs that selected IB b
        self.A_b = np.zeros(self.NUM_IB)
        # S_b^(t-1): count of times IB b contained the best solution
        self.S_b = np.zeros(self.NUM_IB)
        # Running sum for computing A_b
        self._acc_sum_b = np.zeros(self.NUM_IB)

        # History
        self.history = []

    def _init_population(self):
        """Generate random initial population and evaluate fitness."""
        self.population = np.random.uniform(0.0, 1.0, size=(self.I, self.J))
        self.prev_population = self.population.copy()
        self.fitness = np.zeros(self.I)

        for i in range(self.I):
            Z = compute_weights_pop(self.population[i])
            self.fitness[i] = self.fitness_fn(Z)

        best_idx = np.argmax(self.fitness)
        self.Y_gbest = self.population[best_idx].copy()
        self.gbest_accuracy = self.fitness[best_idx]

        self.history.append({
            "iteration": 0,
            "best_accuracy": self.gbest_accuracy,
            "mean_accuracy": float(np.mean(self.fitness)),
            "weights": compute_weights_pop(self.Y_gbest).tolist(),
        })
        print(f"  Init | best={self.gbest_accuracy:.4f} | mean={np.mean(self.fitness):.4f}")

    def _select_ib(self) -> int:
        """Eq (22): Probabilistic IB selection.

        P_b^t = (F^(H1*N_b) * F^(H2*A_b) * F^(H3*S_b)) /
                sum(F^(H1*N_c) * F^(H2*A_c) * F^(H3*S_c))
        """
        scores = np.zeros(self.NUM_IB)
        for b_idx in range(self.NUM_IB):
            exponent = (
                self.H1 * self.N_b[b_idx]
                + self.H2 * self.A_b[b_idx]
                + self.H3 * self.S_b[b_idx]
            )
            scores[b_idx] = self.F_scale ** exponent

        # Numerical stability
        scores = np.clip(scores, 1e-30, 1e30)
        total = scores.sum()
        if total == 0 or np.isnan(total) or np.isinf(total):
            return np.random.randint(0, self.NUM_IB)

        probs = scores / total
        probs = np.clip(probs, 0, 1)
        probs = probs / probs.sum()

        return np.random.choice(self.NUM_IB, p=probs)

    def _random_indices(self, exclude_i: int, count: int = 4):
        """Pick distinct random population indices, excluding exclude_i."""
        candidates = [idx for idx in range(self.I) if idx != exclude_i]
        chosen = np.random.choice(
            candidates, size=min(count, len(candidates)), replace=False
        )
        return chosen

    def _apply_ib(self, ib_index: int, i: int) -> np.ndarray:
        """Apply the selected Intelligence Box to individual i.

        IB-1 (Eq 14) ACO:  Y_ij = Y_ij^(t-1) + α*(Y_r - Y_ij^(t-1)) + (1-α)*(Y_gbest - Y_ij^(t-1))
        IB-2 (Eq 15) DE:   Y_ij = Y_r^(t-1) + G1*(Y_r - Y_m) + G2*(Y_n - Y_o)
        IB-3 (Eq 16) PSO:  Y_ij = Y_ij^(t-1) + ω*(Y_ij^(t-1) - Y_ij^(t-2)) + G1*r1*(Y_ij^(t-2) - Y_ij^(t-1)) + G2*r2*(Y_gbest - Y_ij^(t-1))
        IB-4 (Eq 17) GA-1: Y_ij = Y_gbest if r1 >= CR else Y_ij^(t-1)
        IB-5 (Eq 18) GA-2: Y_ij = Y_r^(t-1) if r1 >= CR else Y_ij^(t-1)
        IB-6 (Eq 19) WOA:  Y_ij = |Y_gbest - Y_ij^(t-1)| * e^(b*l) * cos(2πl) + Y_gbest
        IB-7 (Eq 20) ABC:  Y_ij = Y_ij^(t-1) + ϑ*(Y_r - Y_ij^(t-1))
        IB-8 (Eq 21) Rand: Y_ij = ℝ_ij (random restart)
        """
        indices = self._random_indices(i, count=4)
        r_idx = indices[0]
        m_idx = indices[1] if len(indices) > 1 else indices[0]
        n_idx = indices[2] if len(indices) > 2 else indices[0]
        o_idx = indices[3] if len(indices) > 3 else indices[0]

        Y_i = self.population[i]
        Y_i_prev = self.prev_population[i]
        Y_r = self.population[r_idx]
        Y_m = self.population[m_idx]
        Y_n = self.population[n_idx]
        Y_o = self.population[o_idx]

        if ib_index == 0:  # IB-1 (Eq 14) ACO-style
            Y_new = (
                Y_i + self.alpha * (Y_r - Y_i)
                + (1 - self.alpha) * (self.Y_gbest - Y_i)
            )

        elif ib_index == 1:  # IB-2 (Eq 15) DE-style
            Y_new = Y_r + self.G1 * (Y_r - Y_m) + self.G2 * (Y_n - Y_o)

        elif ib_index == 2:  # IB-3 (Eq 16) PSO-style
            r1 = np.random.uniform(0.0, 1.0)
            r2 = np.random.uniform(0.0, 1.0)
            Y_new = (
                Y_i
                + self.omega * (Y_i - Y_i_prev)
                + self.G1 * r1 * (Y_i_prev - Y_i)
                + self.G2 * r2 * (self.Y_gbest - Y_i)
            )

        elif ib_index == 3:  # IB-4 (Eq 17) GA crossover with best
            r1 = np.random.uniform(0.0, 1.0, size=self.J)
            Y_new = np.where(r1 >= self.CR, self.Y_gbest, Y_i)

        elif ib_index == 4:  # IB-5 (Eq 18) GA crossover with random
            r1 = np.random.uniform(0.0, 1.0, size=self.J)
            Y_new = np.where(r1 >= self.CR, Y_r, Y_i)

        elif ib_index == 5:  # IB-6 (Eq 19) WOA spiral
            l = np.random.uniform(-1.0, 1.0, size=self.J)
            Y_new = (
                np.abs(self.Y_gbest - Y_i)
                * np.exp(self.b * l)
                * np.cos(2 * np.pi * l)
                + self.Y_gbest
            )

        elif ib_index == 6:  # IB-7 (Eq 20) ABC-style
            theta = np.random.uniform(-1.0, 1.0, size=self.J)
            Y_new = Y_i + theta * (Y_r - Y_i)

        elif ib_index == 7:  # IB-8 (Eq 21) Random restart
            Y_new = np.random.uniform(0.0, 1.0, size=self.J)

        else:
            Y_new = np.random.uniform(0.0, 1.0, size=self.J)

        return np.clip(Y_new, 0.01, 10.0)

    def optimize(self) -> dict:
        """Run pop-AMIS optimization loop.

        Returns:
            dict with keys: best_vector, best_weights, best_accuracy, history
        """
        print("=" * 60)
        print("pop-AMIS Optimization Start")
        print("=" * 60)

        self._init_population()

        for t in range(1, self.max_iter + 1):
            # Store previous population for PSO-style velocity
            prev_pop_backup = self.population.copy()

            for i in range(self.I):
                # Select IB using probability function (Eq 22)
                ib_idx = self._select_ib()
                ib_name = self.IB_LABELS[ib_idx]

                # Generate new solution for work package i
                Y_new = self._apply_ib(ib_idx, i)

                # Evaluate fitness using normalized weights (Eq 12-13)
                Z_new = compute_weights_pop(Y_new)
                accuracy = self.fitness_fn(Z_new)

                # Update IB statistics for Eq (22)
                self.N_b[ib_idx] += 1
                self._acc_sum_b[ib_idx] += accuracy
                self.A_b[ib_idx] = self._acc_sum_b[ib_idx] / self.N_b[ib_idx]

                # Greedy selection: keep better solution
                if accuracy > self.fitness[i]:
                    self.population[i] = Y_new.copy()
                    self.fitness[i] = accuracy

                # Update global best
                if accuracy > self.gbest_accuracy:
                    self.gbest_accuracy = accuracy
                    self.Y_gbest = Y_new.copy()
                    self.S_b[ib_idx] += 1
                    print(
                        f"  Iter {t:3d}/{self.max_iter} | WP {i} | {ib_name} | "
                        f"acc={accuracy:.4f} *NEW GLOBAL BEST*"
                    )

            # Update previous population
            self.prev_population = prev_pop_backup

            mean_fit = float(np.mean(self.fitness))
            self.history.append({
                "iteration": t,
                "best_accuracy": self.gbest_accuracy,
                "mean_accuracy": mean_fit,
                "weights": compute_weights_pop(self.Y_gbest).tolist(),
            })
            print(
                f"  Iter {t:3d}/{self.max_iter} | "
                f"gbest={self.gbest_accuracy:.4f} | mean={mean_fit:.4f}"
            )

        best_weights = compute_weights_pop(self.Y_gbest)
        print("=" * 60)
        print(f"pop-AMIS Complete | Best accuracy: {self.gbest_accuracy:.4f}")
        print(f"  Optimal weights: {np.round(best_weights, 4)}")
        print("=" * 60)

        return {
            "best_vector": self.Y_gbest.copy(),
            "best_weights": best_weights,
            "best_accuracy": self.gbest_accuracy,
            "history": self.history,
        }
