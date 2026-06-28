import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.config import *

class ImprovedFireflyAlgorithm:

    def __init__(self):
        self.n = N_FIREFLIES
        self.T = MAX_ITER
        self.a0 = ALPHA0
        self.a_min = ALPHA_MIN
        self.b0 = BETA0
        self.gm = GAMMA
        self.Cr = C_RANGE
        self.Gr = GAMMA_RANGE
        self.kf = CV_FOLDS
        self.rs = RANDOM_STATE
        self.hist_best = []
        self.hist_mean = []

    def _fitness(self, logC, logG, X, y):
        model = SVC(
            kernel="rbf",
            C=10 ** logC,
            gamma=10 ** logG,
            random_state=self.rs
        )
        cv = StratifiedKFold(
            n_splits=self.kf,
            shuffle=True,
            random_state=self.rs
        )
        score = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="accuracy"
        )
        return score.mean()

    def _beta(self, r):
        return self.b0 * np.exp(-self.gm * r ** 2)

    def _dist(self, a, b):
        return np.linalg.norm(a - b)

    def _alpha_fa(self, t):
        return (self.a0 * (1 - t / self.T)) + self.a_min

    def _alpha_ifa(self, pos_i, pos_best, dmax, t):
        d = self._dist(pos_i, pos_best)
        decay = 1 - t / self.T
        return (self.a0 * (d / (dmax + 1e-10)) * decay) + self.a_min

    def _clip(self, pos):
        pos = pos.copy()
        pos[0] = np.clip(pos[0], *self.Cr)
        pos[1] = np.clip(pos[1], *self.Gr)
        return pos

    def optimize(self, X, y, mode="IFA", verbose=True):
        rng = np.random.default_rng(self.rs if mode == "IFA" else self.rs + 1)
        
        pos = np.column_stack([
            rng.uniform(*self.Cr, self.n),
            rng.uniform(*self.Gr, self.n)
        ])
        
        fit = np.array([
            self._fitness(p[0], p[1], X, y) for p in pos
        ])
        
        best_idx = np.argmax(fit)
        best_pos = pos[best_idx].copy()
        best_fit = fit[best_idx]

        if verbose:
            print("\n" + "=" * 75)
            print(f"Running {mode}")
            print("=" * 75)
            print(f"{'Iter':>5}{'BestAcc':>12}{'MeanAcc':>12}{'Best C':>12}{'Best Gamma':>15}")

        for t in range(1, self.T + 1):
            dists = [self._dist(pos[i], best_pos) for i in range(self.n)]
            dmax = max(dists)
            if dmax < 1e-10:
                dmax = 1.0

            for i in range(self.n):
                for j in range(self.n):
                    if fit[j] > fit[i]:
                        r = self._dist(pos[i], pos[j])
                        beta = self._beta(r)
                        alpha = self._alpha_ifa(pos[i], best_pos, dmax, t) if mode == "IFA" else self._alpha_fa(t)
                        
                        rand_step = alpha * (rng.random(2) - 0.5)
                        new_pos = pos[i] + beta * (pos[j] - pos[i]) + rand_step
                        new_pos = self._clip(new_pos)
                        new_fit = self._fitness(new_pos[0], new_pos[1], X, y)

                        if new_fit > fit[i]:
                            pos[i] = new_pos
                            fit[i] = new_fit

            best_idx = np.argmax(fit)
            if fit[best_idx] > best_fit:
                best_fit = fit[best_idx]
                best_pos = pos[best_idx].copy()

            if mode == "IFA":
                sigma = 0.05 * (1.0 - t / self.T)
                perturbed = best_pos + sigma * rng.normal(size=2)
                perturbed = self._clip(perturbed)
                perturbed_fit = self._fitness(perturbed[0], perturbed[1], X, y)

                if perturbed_fit > best_fit:
                    best_fit = perturbed_fit
                    best_pos = perturbed.copy()
                    worst_idx = np.argmin(fit)
                    fit[worst_idx] = perturbed_fit
                    pos[worst_idx] = perturbed.copy()

            self.hist_best.append(best_fit)
            self.hist_mean.append(np.mean(fit))

            if verbose and (t == 1 or t % 5 == 0):
                print(f"{t:>5}{best_fit*100:>11.2f}%{np.mean(fit)*100:>11.2f}%{10**best_pos[0]:>12.4f}{10**best_pos[1]:>15.6f}")

        joblib.dump(self.hist_best, HISTORY_FILE)
        return 10 ** best_pos[0], 10 ** best_pos[1], best_fit