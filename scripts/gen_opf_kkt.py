"""Write the KKT matrix of an AC-OPF barrier step for a MATPOWER grid (.mtx).

    pip download matpower --no-deps
    python3 scripts/gen_opf_kkt.py matpower-*.whl case13659pegase out.mtx

The sparsity is the real grid's: polar form, x = [va, vm, pg, qg, pf, qf, pt,
qt] and slacks s; equalities are the P/Q balances, four flow definitions per
branch and the reference angle; inequalities are two thermal limits and one
angle difference per branch. case13659pegase gives n = 349,359, the order
reported in issue #266 for that grid. The values are plausible but made
up: flow derivatives at a random operating point, random multipliers, and
barrier terms spread over eight decades (seeded). Used for #266 and #267.
"""
import re, sys, zipfile
import numpy as np

def table(txt, name):
    m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\];" % name, txt, re.S)
    rows = []
    for line in m.group(1).split("\n"):
        line = line.split("%")[0].replace(";", " ").strip()
        if line:
            rows.append([float(t) for t in line.replace(",", " ").split()])
    w = min(map(len, rows))
    return np.array([r[:w] for r in rows])

def main(whl, case, out):
    z = zipfile.ZipFile(whl)
    name = [f for f in z.namelist() if f.endswith("/" + case + ".m")][0]
    txt = z.read(name).decode("latin1")
    bus, gen, br = (table(txt, t) for t in ("bus", "gen", "branch"))
    rng = np.random.default_rng(1)
    idx = {int(b): i for i, b in enumerate(bus[:, 0])}
    nb, ng, nl = len(bus), len(gen), len(br)
    f = np.array([idx[int(v)] for v in br[:, 0]]); t = np.array([idx[int(v)] for v in br[:, 1]])
    gb = np.array([idx[int(v)] for v in gen[:, 0]])
    r, x, bc = br[:, 2], br[:, 3], br[:, 4]
    zz = r * r + x * x; zz[zz == 0] = 1e-8
    g, b = r / zz, -x / zz
    va = rng.normal(0, 0.1, nb); vm = rng.uniform(0.95, 1.05, nb)
    o = np.cumsum([0, nb, nb, ng, ng, nl, nl, nl, nl])
    VA, VM, PG, QG, PF, QF, PT, QT, nx = o
    nin = 3 * nl
    S0 = nx; E0 = nx + nin; neq = 2 * nb + 4 * nl + 1; I0 = E0 + neq; n = I0 + nin
    I, J, V = [], [], []
    def add(i, j, v):
        i, j, v = np.broadcast_arrays(i, j, v)
        I.append(np.maximum(i, j)); J.append(np.minimum(i, j)); V.append(v.astype(float))
    # Lagrangian Hessian + barrier
    sig = lambda m: 10.0 ** rng.uniform(-4, 4, m)
    add(np.arange(nx + nin), np.arange(nx + nin), sig(nx + nin))
    L = np.arange(nl)
    lam = rng.normal(0, 1, nl) * np.abs(b).clip(0, 100)
    for (p, q, s) in ((VA + f, VA + t, -1.0), (VA + f, VM + f, .2), (VA + f, VM + t, .3), (VA + t, VM + f, .3),
                      (VA + t, VM + t, .2), (VM + f, VM + t, -1.0)):
        add(p, q, s * lam)
    for p in (VA + f, VA + t, VM + f, VM + t):
        add(p, p, np.abs(lam))
    # balances
    B = np.arange(nb)
    for k, (G, F, T, sh) in enumerate(((PG, PF, PT, bus[:, 4]), (QG, QF, QT, -bus[:, 5]))):
        row = E0 + k * nb
        add(row + gb, G + np.arange(ng), 1.0)
        add(row + f, F + L, -1.0); add(row + t, T + L, -1.0)
        add(row + B, VM + B, -2 * sh / 100 * vm)
    # flow definitions
    for k, (P, a, c, isq) in enumerate(((PF, f, t, 0), (QF, f, t, 1), (PT, t, f, 0), (QT, t, f, 1))):
        row = E0 + 2 * nb + k * nl + L
        d = va[a] - va[c]; cs, sn = np.cos(d), np.sin(d)
        if isq:
            dth = -vm[a] * vm[c] * (g * cs + b * sn) ; dva = -2 * (b + bc / 2) * vm[a] - vm[c] * (g * sn - b * cs); dvc = -vm[a] * (g * sn - b * cs)
        else:
            dth = -vm[a] * vm[c] * (-g * sn + b * cs); dva = 2 * g * vm[a] - vm[c] * (g * cs + b * sn); dvc = -vm[a] * (g * cs + b * sn)
        add(row, P + L, -1.0)
        add(row, VA + a, dth); add(row, VA + c, -dth); add(row, VM + a, dva); add(row, VM + c, dvc)
    add(np.array([E0 + neq - 1]), np.array([VA]), np.array([1.0]))
    # inequalities
    for k, (P, Q) in enumerate(((PF, QF), (PT, QT))):
        row = I0 + k * nl + L
        add(row, P + L, rng.normal(0, 2, nl)); add(row, Q + L, rng.normal(0, 2, nl)); add(row, S0 + k * nl + L, -1.0)
    row = I0 + 2 * nl + L
    add(row, VA + f, 1.0); add(row, VA + t, -1.0); add(row, S0 + 2 * nl + L, -1.0)
    add(np.arange(E0, n), np.arange(E0, n), 0.0)
    I, J, V = map(np.concatenate, (I, J, V))
    key = J * n + I
    u, inv = np.unique(key, return_inverse=True)
    V = np.bincount(inv, V); J, I = u // n, u % n
    with open(out, "w") as fh:
        fh.write("%%%%MatrixMarket matrix coordinate real symmetric\n%d %d %d\n" % (n, n, len(V)))
        fh.write("\n".join("%d %d %.17g" % q for q in zip((I + 1).tolist(), (J + 1).tolist(), V.tolist())) + "\n")
    print(case, "n", n, "nnz", len(V))
main(*sys.argv[1:])
