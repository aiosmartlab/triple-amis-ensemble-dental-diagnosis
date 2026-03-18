
import numpy as np
from copy import deepcopy

from utils import config
from classification.augmentation import compute_weights

class NpAMIS:
    """Non-population based AMIS for augmentation weight optimization."""

    NUM_IB = config.NP_AMIS_NUM_IB  # 8 IBs (Eqs 3-10)

    def __init__(
        self,
        fitness_fn,
        J: int = None,
        max_iter: int = None,
        CR: float = None,
        F1: float = None,
    ):
        """
        Args:
            fitness_fn: Callable(Y_vector) -> accuracy (float).
            J: Dimensionality of the solution vector (number of aug methods).
            max_iter: Maximum number of iterations (I in the paper).
            CR: Crossover rate.
            F1: Scaling factor for DE-style mutation.
        """
        self.fitness_fn = fitness_fn
        self.J = J or config.NUM_AUG_METHODS
        self.max_iter = max_iter or config.NP_AMIS_MAX_ITER
        self.CR = CR or config.NP_AMIS_CR
        self.F1 = F1 or config.NP_AMIS_F1

        # Scaling factors for probability function (Eq 11)
        self.F2 = config.NP_AMIS_F2  # for N_e (selection count)
        self.F3 = config.NP_AMIS_F3  # for A_e (mean accuracy)
        self.F4 = config.NP_AMIS_F4  # for I_e (new best count)

        # Current solution vector Y_j^t
        self.Y = None
        # Previous solution vector Y_j^(t-1)
        self.Y_prev = None
        # Best solution found so far Y_j^best
        self.Y_best = None
        # Second best solution Y_j^2nd_best
        self.Y_2nd_best = None
        self.best_accuracy = -np.inf
        self.second_best_accuracy = -np.inf

        # IB tracking statistics for Eq (11)
        # A_e^(t-1): mean accuracy yielded by equation e
        self.A_e = np.zeros(self.NUM_IB)
        # N_e^(t-1): cumulative number of times equation e has been employed
        self.N_e = np.ones(self.NUM_IB)  # start at 1 to avoid division by zero
        # I_e^(t-1): total instances wherein equation e found a new optimal solution
        self.I_e = np.zeros(self.NUM_IB)

        # Running sum of accuracies per IB (for computing mean)
        self._acc_sum = np.zeros(self.NUM_IB)

        # History for analysis
        self.history = []

    def _init_solution(self):
        """Generate random initial solution vector in [0, 1]."""
        self.Y = np.random.uniform(0.0, 1.0, size=self.J)
        self.Y_prev = self.Y.copy()
        self.Y_best = self.Y.copy()
        self.Y_2nd_best = self.Y.copy()
        self.best_accuracy = self.fitness_fn(self.Y)
        self.second_best_accuracy = -np.inf
        self.history.append({
            "iteration": 0,
            "accuracy": self.best_accuracy,
            "best_accuracy": self.best_accuracy,
            "weights": compute_weights(self.Y_best).tolist(),
        })

    def _select_ib(self) -> int:
        """Eq (11): Probabilistic IB selection via roulette wheel.

        p_e^t = (F2^N_e * F3^A_e * F4^I_e) / sum(F2^N_g * F3^A_g * F4^I_g)
        """
        scores = np.zeros(self.NUM_IB)
        for e in range(self.NUM_IB):
            scores[e] = (
                (self.F2 ** self.N_e[e])
                * (self.F3 ** self.A_e[e])
                * (self.F4 ** self.I_e[e])
            )

        # Numerical stability
        scores = np.clip(scores, 1e-30, 1e30)
        total = scores.sum()
        if total == 0 or np.isnan(total) or np.isinf(total):
            return np.random.randint(0, self.NUM_IB)

        probs = scores / total
        # Ensure valid probability distribution
        probs = np.clip(probs, 0, 1)
        probs = probs / probs.sum()

        return np.random.choice(self.NUM_IB, p=probs)

    def _apply_ib(self, ib_index: int) -> np.ndarray:
        """Apply the selected Intelligence Box equation to generate a new Y.

        IB-1 (Eq 3):  Y_j^t = Y_j^(t-1) + F1 * (R_j^t - Y_j^(t-1))
        IB-2 (Eq 4):  Y_j^t = R_j^t if ℜ >= CR else Y_j^(t-1)
        IB-3 (Eq 5):  Y_j^t = Y_j^(t-1) + F1 * (Y_best - Y_j^(t-1))
        IB-4 (Eq 6):  Y_j^t = Y_best + F1 * (R_j^t - Y_j^(t-1))
        IB-5 (Eq 7):  Y_j^t = Y_best + F1 * (R_j^t - Y_2nd_best)
        IB-6 (Eq 8):  Y_j^t = ℜ_j^t  (random restart)
        IB-7 (Eq 9):  Y_j^t = R_j^t + F1 * (Y_best - Y_j^(t-1))
        IB-8 (Eq 10): Y_j^t = Y_best if ℜ >= CR else Y_j^(t-1)
        """
        Y_new = np.zeros(self.J)
        R = np.random.uniform(0.0, 1.0, size=self.J)
        rand_vals = np.random.uniform(0.0, 1.0, size=self.J)

        if ib_index == 0:  # IB-1 (Eq 3)
            Y_new = self.Y + self.F1 * (R - self.Y)

        elif ib_index == 1:  # IB-2 (Eq 4)
            for j in range(self.J):
                Y_new[j] = R[j] if rand_vals[j] >= self.CR else self.Y[j]

        elif ib_index == 2:  # IB-3 (Eq 5)
            Y_new = self.Y + self.F1 * (self.Y_best - self.Y)

        elif ib_index == 3:  # IB-4 (Eq 6)
            Y_new = self.Y_best + self.F1 * (R - self.Y)

        elif ib_index == 4:  # IB-5 (Eq 7)
            Y_new = self.Y_best + self.F1 * (R - self.Y_2nd_best)

        elif ib_index == 5:  # IB-6 (Eq 8) - random restart
            Y_new = rand_vals.copy()

        elif ib_index == 6:  # IB-7 (Eq 9)
            Y_new = R + self.F1 * (self.Y_best - self.Y)

        elif ib_index == 7:  # IB-8 (Eq 10)
            for j in range(self.J):
                Y_new[j] = self.Y_best[j] if rand_vals[j] >= self.CR else self.Y[j]

        return np.clip(Y_new, 0.01, 10.0)

    def optimize(self) -> dict:
        """Run np-AMIS optimization loop.

        Returns:
            dict with keys: best_vector, best_weights, best_accuracy, history
        """
        print("=" * 60)
        print("np-AMIS Optimization Start")
        print("=" * 60)

        self._init_solution()

        for t in range(1, self.max_iter + 1):
            # Select IB using probability function (Eq 11)
            ib_idx = self._select_ib()
            ib_name = f"IB-{ib_idx + 1}"

            # Generate new solution
            Y_new = self._apply_ib(ib_idx)

            # Evaluate fitness
            accuracy = self.fitness_fn(Y_new)

            # Update IB statistics
            self.N_e[ib_idx] += 1
            self._acc_sum[ib_idx] += accuracy
            self.A_e[ib_idx] = self._acc_sum[ib_idx] / self.N_e[ib_idx]

            # Update best and second best
            found_new_best = False
            if accuracy > self.best_accuracy:
                self.second_best_accuracy = self.best_accuracy
                self.Y_2nd_best = self.Y_best.copy()
                self.best_accuracy = accuracy
                self.Y_best = Y_new.copy()
                self.I_e[ib_idx] += 1
                found_new_best = True
            elif accuracy > self.second_best_accuracy:
                self.second_best_accuracy = accuracy
                self.Y_2nd_best = Y_new.copy()

            # Update current and previous
            self.Y_prev = self.Y.copy()
            self.Y = Y_new.copy()

            self.history.append({
                "iteration": t,
                "accuracy": accuracy,
                "best_accuracy": self.best_accuracy,
                "ib_used": ib_name,
                "new_best": found_new_best,
                "weights": compute_weights(self.Y_best).tolist(),
            })

            print(
                f"  Iter {t:3d}/{self.max_iter} | {ib_name} | "
                f"acc={accuracy:.4f} | best={self.best_accuracy:.4f}"
                f"{' *NEW BEST*' if found_new_best else ''}"
            )

        best_weights = compute_weights(self.Y_best)
        print("=" * 60)
        print(f"np-AMIS Complete | Best accuracy: {self.best_accuracy:.4f}")
        print(f"  Optimal weights: {np.round(best_weights, 4)}")
        print("=" * 60)

        return {
            "best_vector": self.Y_best.copy(),
            "best_weights": best_weights,
            "best_accuracy": self.best_accuracy,
            "history": self.history,
        }
