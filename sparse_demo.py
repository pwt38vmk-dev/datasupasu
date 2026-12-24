"""圧縮センシングの実験: y = A x0 + ノイズ から疎な x0 を復元する"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

N, M, K, SIGMA = 200, 80, 10, 0.01   # 未知数, 観測数, 非零数, ノイズ
rng = np.random.default_rng(0)
A = rng.normal(0, 1/np.sqrt(M), (M, N))
x0 = np.zeros(N)
x0[rng.choice(N, K, replace=False)] = rng.normal(0, 1, K)
noise = SIGMA * rng.normal(size=M)

def soft(v, t):
    """軟判定しきい値関数 S_t(v)"""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0)

def cost(A, y, x, lam):
    return 0.5*np.sum((y - A @ x)**2) + lam*np.abs(x).sum()

def lasso(A, y, lam, n_iter=3000, fast=True):
    """min 1/2||y-Ax||^2 + lam||x||_1 を ISTA (fast=False) / FISTA で解く"""
    L = np.linalg.norm(A, 2)**2            # 勾配のリプシッツ定数
    x = z = np.zeros(A.shape[1]); t = 1.0; hist = []
    for _ in range(n_iter):
        x_new = soft(z + A.T @ (y - A @ z)/L, lam/L)
        t_new = (1 + np.sqrt(1 + 4*t*t))/2
        z = x_new + (t - 1)/t_new*(x_new - x) if fast else x_new
        x, t = x_new, t_new
        hist.append(cost(A, y, x, lam))
    return x, np.array(hist)

def basis_pursuit(A, y):
    """min ||x||_1  s.t. y = Ax  (x = u - v と分けて線形計画にする)"""
    n = A.shape[1]
    r = linprog(np.ones(2*n), A_eq=np.hstack([A, -A]), b_eq=y, bounds=(0, None))
    return r.x[:n] - r.x[n:]

err = lambda x: np.linalg.norm(x - x0)/np.linalg.norm(x0)

# 1) ノイズなし: L2 最小解と L1 最小解
x_l2 = np.linalg.pinv(A) @ (A @ x0)
x_bp = basis_pursuit(A, A @ x0)
print(f"ノイズなし  L2最小: 誤差 {err(x_l2):.3f} / L1最小(基底追跡): 誤差 {err(x_bp):.2e}")

# 2) ノイズあり: ISTA と FISTA の速さ
y = A @ x0 + noise
_, h_i = lasso(A, y, 0.02, 20000, fast=False)
x_f, h_f = lasso(A, y, 0.02, 20000)
best = min(h_i.min(), h_f.min())
for name, h in (("ISTA", h_i), ("FISTA", h_f)):
    print(f"{name}: 最小値+1e-6 まで {np.argmax(h - best < 1e-6) + 1} 回")

# 3) λ を変える + 5分割交差検証 (正解 x0 を使わずに λ を選ぶ)
lams = np.logspace(-4, 0, 25)
folds = np.array_split(rng.permutation(M), 5)
errors, nnz, cv = [], [], []
for lam in lams:
    x, _ = lasso(A, y, lam)
    errors.append(err(x)); nnz.append(np.sum(np.abs(x) > 1e-3))
    s = 0
    for f in folds:
        tr = np.setdiff1d(np.arange(M), f)
        xf, _ = lasso(A[tr], y[tr], lam*len(tr)/M, 1500)
        s += np.sum((y[f] - A[f] @ xf)**2)
    cv.append(s/M)
i = int(np.argmin(cv))
print(f"交差検証で選んだ λ = {lams[i]:.4f}: 誤差 {errors[i]:.3f}, |x|>1e-3 の数 {nnz[i]} (正解 {K})")

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
ax[0,0].stem(x0, label="true", basefmt=" "); ax[0,0].plot(x_f, "rx", label="LASSO")
ax[0,0].plot(x_l2, ".", color="gray", label="min L2"); ax[0,0].set_title("Recovery"); ax[0,0].legend()
ax[0,1].loglog(h_i - best + 1e-12, label="ISTA"); ax[0,1].loglog(h_f - best + 1e-12, label="FISTA")
ax[0,1].set_title("Cost - minimum"); ax[0,1].set_xlabel("iteration"); ax[0,1].legend()
ax[1,0].loglog(lams, errors, label="error"); ax[1,0].loglog(lams, cv, label="CV")
ax[1,0].axvline(lams[i], ls="--", color="k"); ax[1,0].set_xlabel("lambda"); ax[1,0].legend()
ax[1,1].semilogx(lams, nnz); ax[1,1].axhline(K, ls="--", color="k")
ax[1,1].set_xlabel("lambda"); ax[1,1].set_ylabel("number of nonzeros")
plt.tight_layout(); plt.savefig("result.png", dpi=130)
