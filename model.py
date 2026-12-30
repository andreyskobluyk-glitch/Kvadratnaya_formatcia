"""Доха, один зенитный пролёт 10 × 10. Единицы — км, с, градусы (вход/выход)."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.distance import pdist
from scipy.optimize import brentq
from scipy.linalg import null_space

R, MU, WE, J2 = 6371.0, 398600.4, 7.292115e-5, 1.08262668e-3
LAT, LON, INC = np.deg2rad([25.3026, 51.5132, 97.8])
N = 10
K, L = np.indices((N, N)).reshape(2, -1)  # строки снизу, столбцы слева
G = (L - 4.5) + 1j * (K - 4.5)
PAIRS = np.column_stack(np.triu_indices(N * N, 1))
CORNERS = np.array([0, 9, 99, 90])
U, V = L / 9, K / 9
W = np.column_stack([(1 - U) * (1 - V), U * (1 - V), U * V, (1 - U) * V])
F = np.array([[1.0, 0.0], [0.0, -1.0]])
X = np.array([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)])
EAST = np.array([-np.sin(LON), np.cos(LON), 0.0])
Q = np.cos(INC) / np.cos(LAT)
Y = Q * EAST + np.sqrt(1 - Q**2) * np.cross(X, EAST)  # восходящий пролёт
Z = np.cross(X, Y)
B = np.column_stack((X, Y, Z))


def observer(t):
    lam = LON + WE * t
    return R * np.array([np.cos(LAT) * np.cos(lam), np.cos(LAT) * np.sin(lam), np.sin(LAT)])


def axes(ray, tangent):
    s = ray / np.linalg.norm(ray)
    e = tangent - (tangent @ s) * s
    e /= np.linalg.norm(e)
    return s, e, np.cross(e, s)  # (1.5) из методики


def frequency(h):
    return np.sqrt(MU / (R + h) ** 3)


def fit(h, side, planar=False, nodes=641, equal_axes=True):
    """МНК по 4 углам, (3.3)–(3.24); equal_axes включает ограничение на большую полуось."""
    tau, m, n = 150.0, nodes, frequency(h)
    p = side / h * np.column_stack((G[CORNERS].real, G[CORNERS].imag)) / 9
    base = np.column_stack((np.zeros(4), h * p @ F))
    rays = np.column_stack((np.ones(4), p @ F))
    blocks, rhs = [], []
    for t in np.linspace(-tau, tau, m):
        u = n * t
        c, s = np.cos(u), np.sin(u)
        A = np.column_stack((c * X + s * Y, c * Y - s * X, Z))
        ray = (R + h) * A[:, 0] - observer(t)
        sc, ex, ey = axes(ray, A[:, 1])
        P = np.array([[4 - 3 * c, 0, 0], [6 * (s - u), 1, 0], [0, 0, c]])
        D = np.array([[s, 2 * (1 - c), 0], [2 * (c - 1), 4 * s - 3 * u, 0], [0, 0, s]]) / n
        for j in range(4):
            H = (np.array([ex, ey]) - p[j, :, None] * sc) @ A
            M = np.zeros((2, 16))
            M[:, 4 * j : 4 * j + 4] = H @ np.column_stack((P @ rays[j], D / tau))
            blocks.append(M)
            rhs.append((np.linalg.norm(ray) * p[j] - H @ P @ base[j]) / side)
    # Нулевые суммы относительных положений и скоростей; допускается δλ=0.
    E = np.zeros((6, 16))
    E[:3, ::4] = rays.T
    for j in range(4):
        E[3:, 4 * j + 1: 4 * j + 4] += np.eye(3)  # было '=', стало '+='

    if equal_axes:
        # Равенство больших полуосей: n*x + v_y = 0 для каждого угла.
        # В переменных q: x = q[j,0], v_y = q[j,2]/tau (side сокращается).
        E_eq_a = np.zeros((4, 16))
        for j in range(4):
            E_eq_a[j, 4 * j] = n
            E_eq_a[j, 4 * j + 2] = 1.0 / tau
        E = np.vstack([E, E_eq_a])

    if planar:
        E = np.vstack([E, np.eye(16)[::4]])
    T = null_space(E)
    C = np.vstack(blocks) @ T
    q = T @ np.linalg.solve(C.T @ C + m * np.eye(T.shape[1]), C.T @ np.concatenate(rhs))
    pars = side * q.reshape(4, 4)
    rho = base + rays * pars[:, :1]
    # Абсолютные скорости содержат вращение ОСО; интерполируем лишь при t=0.
    vel = (R + h) * n * Y + (pars[:, 1:] / tau + n * np.cross([0, 0, 1], rho)) @ B.T
    lam = h + W @ pars[:, 0]
    assert np.min(lam) > 0
    pos = observer(0) + lam[:, None] * (
        X + side / (9 * h) * (G.real[:, None] * Y - G.imag[:, None] * Z)
    )
    return np.column_stack((pos, W @ vel))


def derivative(t, y):
    st = y.reshape(-1, 6)
    r = st[:, :3]
    rr = np.sum(r * r, axis=1, keepdims=True)
    b = 1.5 * J2 * R**2 / rr
    a = -MU * r / (rr**1.5) * (1 + b * (np.array([1.0, 1.0, 3.0]) - 5 * r[:, 2:] ** 2 / rr))
    return np.hstack((st[:, 3:], a)).ravel()


def integrate(initial, end, max_step=35.0):
    res = solve_ivp(
        derivative,
        (0.0, end),
        initial.ravel(),
        max_step=max_step,
        method="DOP853",
        dense_output=True,
        rtol=2e-12,
        atol=2e-13,
    )
    if not res.success:
        raise RuntimeError(res.message)
    return lambda t: res.sol(t).T.reshape(np.shape(t) + initial.shape)


def project(t, pos):
    r = observer(t)
    los = pos - r
    sc, ex, ey = axes(los.mean(axis=0), Y)
    d = los @ sc
    if np.min(d) <= 0:
        raise ValueError("Проекция за наблюдателем")
    p = (los @ ex + 1j * (los @ ey)) / d
    z = p - p.mean()
    w = np.vdot(G, z) / np.vdot(G, G).real
    eps = abs(z / w - G)
    dirs = los / np.linalg.norm(los, axis=1, keepdims=True)
    chords = pdist(dirs)
    amin, diam = np.rad2deg(2 * np.arcsin(np.clip([chords.min() / 2, chords.max() / 2], 0, 1)))
    elev = np.rad2deg(np.arcsin(np.clip(np.min(dirs @ (r / R)), -1.0, 1.0)))
    return np.array([eps.max(), amin, diam, elev, pdist(pos).min()]), z / w, eps


def match_axes(initial, h):
    """Задать общую начальную оскулирующую a, сохранив направления скоростей."""
    r, v = initial[:, :3], initial[:, 3:]
    speed = np.sqrt(MU * (2 / np.linalg.norm(r, axis=1) - 1 / (R + h)))
    out = initial.copy()
    out[:, 3:] = v * (speed / np.linalg.norm(v, axis=1))[:, None]
    return out


def intervals(t, f, values):
    """Отдельные участки f>=0. Уточняется каждый переход через границу."""
    ok = values >= 0
    start = np.flatnonzero(ok & ~np.r_[False, ok[:-1]])
    stop = np.flatnonzero(ok & ~np.r_[ok[1:], False])
    edges = []
    for i, j in zip(start, stop):
        a = t[i] if i == 0 else brentq(f, t[i - 1], t[i], xtol=1.0e-7)
        b = t[j] if j == len(t) - 1 else brentq(f, t[j], t[j + 1], xtol=1.0e-7)
        edges.append((a, b))
    return sorted(edges, key=lambda edge: edge[1] - edge[0], reverse=True)


def margins(metrics, alpha):
    """Доступность изображения (1.22). Дистанции контролируются отдельно."""
    eps, amin, diam, elev, _ = np.asarray(metrics).T
    return np.minimum.reduce([0.1 - eps, amin - alpha, diam - 2, 15 - diam, elev - 15])


def passage(before, after, step):
    t = np.arange(-450.0, 450.0 + step / 2, step)

    def metric(x):
        return project(x, (before if x < 0 else after)(x)[:, :3])[0]

    pos = np.concatenate((before(t[t < 0]), after(t[t >= 0])))[:, :, :3]
    data = np.array([project(x, r)[0] for x, r in zip(t, pos)])
    out = {}
    for key, alpha in [("main", 1.0), ("method", 0.1), ("extra", 1.02), ("two", 2.0)]:
        wins = intervals(t, lambda x: margins(metric(x), alpha), margins(data, alpha))
        a, b = wins[0] if wins else (np.nan, np.nan)
        out["T_" + key + "_s"] = b - a if wins else 0.0
        if key == "main":
            out.update(start_s=a, end_s=b, windows=len(wins))
            for bound, key2 in [(a, "left"), (b, "right")]:
                if wins:
                    e, s, d, beta, _ = metric(bound)
                    values = [abs(0.1 - e), abs(s - 1), abs(d - 2), abs(15 - d), abs(beta - 15)]
                    why = ["shape", "angle", "diameter", "diameter", "elevation"][
                        int(np.argmin(values))
                    ]
                else:
                    why = "none"
                out["limit_" + key2] = why
    visible = intervals(t, lambda x: metric(x)[3] - 15, data[:, 3] - 15)
    a, b = visible[0]
    assert a > t[0] and b < t[-1], "Окно пролёта надо расширить"
    m = data[len(t) // 2]
    out.update(
        T_visible_s=b - a,
        alpha0_deg=m[1],
        diam0_deg=m[2],
        d0_km=m[4],
        d_pass_grid_km=data[:, 4].min(),
        eps0=m[0],
    )
    return out, np.column_stack((t, data))


def audit(after, h, step):
    """Все 4950 пар. Поиск сближений на [0, T] с уточнением между отсчётами.

    Сначала определяем минимум на сетке. Затем рассматриваем каждый интервал,
    на котором хотя бы одна пара может стать ближе. Размах скоростей между
    любыми двумя аппаратами ограничиваем удвоенной максимальной скоростью
    относительно среднего в данном узле с запасом на относительное ускорение.
    Проверяем также обе границы периода.
    """
    period = 2 * np.pi / frequency(h)
    time = np.r_[np.arange(0.0, period, step), period]
    states = after(time)
    pos, vel = states[:, :, :3], states[:, :, 3:]
    alt = np.linalg.norm(pos, axis=2) - R
    assert alt.min() > 100.0
    # На каждом узле расстояния в порядке scipy.pdist == PAIRS.
    D = np.array([pdist(r) for r in pos])
    env = D.min(axis=1)
    k, j = np.unravel_index(D.argmin(), D.shape)
    best = (D[k, j], time[k], j)
    vmax = 2 * np.linalg.norm(vel - vel.mean(axis=1, keepdims=True), axis=2).max(axis=1)
    # 0.025 км/с² — запас свыше удвоенного ускорения в рассматриваемых орбитах.
    travel = (vmax[:-1] + 0.025 * step) * np.diff(time)
    # За интервал расстояние не может уменьшиться сильнее, чем на travel.
    # Для оставшихся пар исследуем корни (r_i-r_j)·(v_i-v_j)=0.
    ii, jj = np.where(D[:-1] <= best[0] + travel[:, None])
    a, b = PAIRS[jj].T

    def rate(shift):
        dif = states[ii + shift, a] - states[ii + shift, b]
        return np.sum(dif[:, :3] * dif[:, 3:], axis=1)

    select = (rate(0) < 0) & (rate(1) > 0)
    for k, j in zip(ii[select], jj[select]):
        u, v = PAIRS[j]

        def rel(t):
            s = after(t)
            return s[u] - s[v]

        def scalar(t):
            x = rel(t)
            return x[:3] @ x[3:]

        t = brentq(scalar, time[k], time[k + 1], xtol=1.0e-7)
        best = min(best, (np.linalg.norm(rel(t)[:3]), t, j))
    dmin, tmin, j = best
    i1, i2 = PAIRS[j]
    return dict(
        period_s=period,
        d_orbit_km=dmin,
        closest_s=tmin,
        i=i1,
        j=i2,
        min_alt_grid_km=alt.min(),
        max_alt_grid_km=alt.max(),
    ), np.column_stack((time, env))


def calculate(h, side, kind="equal", fine=False):
    """kind: equal — две серии, flat — до выравнивания a, ref — контроль PDF."""
    m = 21 if kind == "ref21" else 641
    raw = fit(
        h,
        side,
        planar=kind in ("equal", "flat"),
        nodes=m,
        equal_axes=kind == "equal",
    )
    state = match_axes(raw, h) if kind == "equal" else raw
    delta = np.linalg.norm((state - raw)[:, 3:], axis=1).max() * 1000
    step = 0.5 if fine else 1.0
    before = integrate(state, -450.0, 35 * step)
    after = integrate(state, 2 * np.pi / frequency(h), 35 * step)
    stats, history = passage(before, after, step)
    checks, distances = audit(after, h, 2 * step)
    out = dict(h_km=h, L_km=side, pitch_km=side / 9, vmax_change_ms=delta, **stats, **checks)
    return out, history, distances, state
