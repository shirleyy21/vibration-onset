import bisect, itertools, json, math, os

L = math.log


def med(a):
    s = sorted(a)
    n = len(s)
    return (s[n // 2] + s[(n - 1) // 2]) / 2 if n else 0.0


def mgap(ts):
    d = sorted(b - a for a, b in zip(ts, ts[1:]))
    return d[len(d) // 2]


def floors(t, x):
    n = len(x)
    s = sorted(x)
    best, cut = 0, None
    for k in range(n - 2):
        g = s[k + 1] - s[k]
        if g < L(1.45) or g <= best:
            continue
        c = (s[k] + s[k + 1]) / 2
        H = [i for i in range(n) if x[i] >= c]
        lo = med([y for y in x if y < c])
        d = sorted(x[i] for i in H)[int(0.1 * (len(H) - 1) + 0.5)] - lo
        if d < L(2.5) or lo > L(0.3) and d < L(20) or len(H) < 4 and (lo > L(0.3) or d < L(5)):
            continue
        if all(t[i] < t[H[0]] for i in range(n) if x[i] < c) and d < L(8) and not (lo < L(0.25) and d > L(3)):
            continue
        best, cut = g, c
    return [cut is not None and y < cut for y in x]


def solve(t, v):
    n = len(t)
    x = [L(max(a, 1e-12)) for a in v]
    low = floors(t, x)
    act = [i for i in range(n) if not low[i]]
    gl, gh = set(), set()
    for p, i in enumerate(act):
        nb = [x[j] for j in act[max(0, p - 3):p] + act[p + 1:p + 4]]
        if len(nb) < 2:
            continue
        r = med(nb)
        if x[i] < r - L(2.8):
            gl.add(i)
        elif x[i] > r + L(2) and all(x[i] - x[j] > L(1.8) for j in act[max(0, p - 1):p] + act[p + 1:p + 2]):
            gh.add(i)
    for p, i in enumerate(act):
        if i in gl and gl & set(act[max(0, p - 1):p] + act[p + 1:p + 2]):
            low[i] = True
    A = [i for i in range(n) if not low[i] or 0 < i < n - 1 and not low[i - 1] and not low[i + 1]]
    if len(A) < 15 or t[A[-1]] - t[A[0]] < 14:
        return 'insufficient_data', None
    c = trans(t, x, low, [i for i in A if not (low[i] or i in gl or i in gh)])
    k, f = crule(t, x, low, A, c)
    lab, on = classify(t, x, c[:len(c) - k], A)
    if f == 3 and lab == 'spike_recovery':
        return 'no_change', None
    if f == 1 and lab == 'no_change':
        return 'insufficient_data', None
    return lab, on


def trans(t, x, low, c):
    if len(c) < 10:
        return c
    ct = [t[i] for i in c]
    mi = mgap(ct)
    drop = set()
    for p in range(1, len(c)):
        i, j = c[p - 1], c[p]
        r = t[j]
        if not (any(low[i + 1:j]) and r - t[i] > 0.4 or r - t[i] > max(3, 5 * mi)):
            continue
        lat = [x[k] for k in c[bisect.bisect_right(ct, r + 3):bisect.bisect_right(ct, r + 12)]]
        e = len(lat) < 3
        if e:
            if ct[-1] > r + 12:
                continue
            lat = [x[k] for k in c[max(0, p - 6):p]]
        s = med(lat)
        h = s + 2 * (1.4826 * med([abs(y - s) for y in lat]) + 0.03)
        q = p
        while q < len(c) and t[c[q]] < r + 3 and x[c[q]] > h:
            q += 1
        if q > p and (not e or q < len(c) and x[c[q]] <= h or x[c[q - 1]] < x[j] - 0.05):
            drop.update(c[p:q])
    return [i for i in c if i not in drop]


def crule(t, x, low, A, c):
    if len(c) < 12:
        return 0, 0
    for k in range(5, 1, -1):
        tl, pre = c[-k:], c[:-k]
        pt = [i for i in pre if t[i] >= t[pre[-1]] - 15][-30:]
        if len(pt) < 5:
            pt = pre[-8:]
        r = med([x[i] for i in pt])
        h = r + max(L(1.25), 4 * (1.4826 * med([abs(x[i] - r) for i in pt])))
        if min(x[i] for i in tl) <= h or x[pre[-1]] > h:
            continue
        f = tl[0]
        lp = max(i for i in A if t[i] < t[f])
        if t[A[-1]] - (t[lp] + t[f]) / 2 >= 7:
            continue
        if (any(low[pre[-1] + 1:f]) or t[f] - t[pre[-1]] > max(5, 8 * mgap([t[i] for i in c]))) and x[tl[-1]] < x[f] + 0.05:
            return k, 0
        lev = r + 0.75 * (med([x[i] for i in tl]) - r)
        return k, 3 if any(med([x[i] for i in pre[j:j + 3]]) >= lev for j in range(len(pre) - 2)) else 1
    return 0, 0


def lsq(N, Sy, Syy, G, GG, GY):
    det = N * GG - G * G
    if det <= 1e-12:
        return Syy - Sy * Sy / N, 0.0
    b = (Sy * GG - G * GY) / det
    c = (N * GY - G * Sy) / det
    return Syy - b * Sy - c * GY, c


def classify(t, x, c, A):
    T0 = t[c[0]]
    span = t[c[-1]] - T0
    w = max(0.5, span / 300)
    gs = [list(g) for _, g in itertools.groupby(c, lambda i: int((t[i] - T0) / w))]
    bins = [[t[i] for i in g] for g in gs]
    m = len(bins)
    if m < 8:
        return 'no_change', None
    sc = max(span, 1e-9)
    F = [b[0] for b in bins]
    E = [b[-1] for b in bins]
    U = [(sum(b) / len(b) - T0) / sc for b in bins]
    Y = [med([x[i] for i in g]) for g in gs]
    rm = [med(Y[max(0, i - 3):i + 4]) for i in range(m)]
    res = [Y[i] - rm[i] for i in range(m)]
    sig = max(0.01, 1.4826 * med([abs(r) for r in res]))
    big = [abs(r) > 3 * sig for r in res]
    Y = [rm[i] + max(-3 * sig, min(3 * sig, res[i])) if big[i] and not any(big[j] and res[j] * res[i] > 0 for j in (i - 1, i + 1) if 0 <= j < m) else Y[i] for i in range(m)]
    S = [[0.0] * (m + 1) for _ in range(6)]
    for i in range(m):
        for q, z in enumerate((1, Y[i], Y[i] * Y[i], U[i], U[i] * U[i], U[i] * Y[i])):
            S[q][i + 1] = S[q][i] + z

    def R(q, i, j):
        return S[q][j] - S[q][i]

    def sse(i, j):
        n, y = R(0, i, j), R(1, i, j)
        return (R(2, i, j) - y * y / n, y / n) if n else (0.0, 0.0)

    Sy, Syy = S[1][m], S[2][m]
    sse0 = Syy - Sy * Sy / m
    at = [t[i] for i in A]
    ok = [k for k in range(1, m) if bisect.bisect_right(at, E[k - 1]) >= 6 and len(at) - bisect.bisect_left(at, F[k]) >= 7 and E[k - 1] - T0 >= 10 and at[-1] - F[k] >= 13]
    if not ok:
        return 'no_change', None

    def on(k):
        return (E[k - 1] + F[k]) / 2

    abr = min((sse(0, k)[0] + sse(k, m)[0], k) for k in ok)
    st, rise, sp = (abr[0], abr[1], 0), (math.inf, None), (math.inf, None, None)
    for k in ok:
        u0 = (U[k - 1] + U[k]) / 2
        a, b0 = sse(0, k)
        for r in (0.5, 1, 2, 3, 5, 8, 12):
            rr = r / sc
            j = k
            while j < m and U[j] < u0 + rr:
                j += 1
            n1 = R(0, k, j)
            s1 = R(3, k, j) - u0 * n1
            s2 = R(4, k, j) - 2 * u0 * R(3, k, j) + u0 * u0 * n1
            sy = R(5, k, j) - u0 * R(1, k, j)
            e = lsq(m, Sy, Syy, s1 / rr + (m - j), s2 / rr / rr + (m - j), sy / rr + R(1, j, m))[0]
            if j < m - 2 and e < 0.9 * abr[0] and e < st[0]:
                st = (e, k, r)
        for pw in (-0.01, -0.02, -0.05, -0.1, 1, 2):
            G = GG = GY = 0.0
            for i in range(k, m):
                g = (U[i] - u0) ** pw if pw > 0 else L(1 - (U[i] - u0) / pw)
                G += g
                GG += g * g
                GY += g * Y[i]
            e, cc = lsq(m, Sy, Syy, G, GG, GY)
            if cc > 0 and e < rise[0]:
                rise = (e, k)
        for j in range(k + 2, m):
            if U[j] - U[k] > 40 / sc:
                break
            if m - j < 2:
                continue
            c1, bm = sse(k, j)
            c2, bp = sse(j, m)
            e = a + c1 + c2
            if bm > b0 and bp - b0 < 0.5 * (bm - b0) and e < sp[0]:
                sp = (e, k, j)

    def hl(k, a=0):
        h = -1e9
        for i in range(a, k):
            win = [Y[j] for j in range(i, k) if U[j] - U[i] <= 6 / sc]
            if len(win) >= 5:
                h = max(h, med(win))
        return h if h > -1e9 else max(Y[a:k])

    def bp(k, e):
        b = med(Y[:k])
        return b, max(sig, 1.4826 * med([abs(y - b) for y in Y[:k]])), (sse0 - e) / sig ** 2

    out = []
    if sp[1] is not None:
        e, k, j = sp
        b, psd, g = bp(k, e)
        el = max(med(Y[i:min(j, i + 3)]) for i in range(k, j))
        if g > 100 and el - b > max(L(1.35), 3 * psd) and med(Y[j:]) - b < 0.5 * (el - b) and el - hl(k) > L(1.08) and hl(m, j) - b < 0.7 * (el - b):
            out.append((g - 6, 'spike_recovery', on(k)))
    e, k, r = st
    b, psd, g = bp(k, e)
    tr = T0 + U[k] * sc + r
    post = [Y[i] for i in range(k, m) if T0 + U[i] * sc >= tr]
    lvl = med(post) if post else Y[-1]
    end = med(Y[max(k, m - max(3, (m - k) // 4)):])
    if lvl - b > max(L(1.18), 3 * psd) and end - b > 0.6 * (lvl - b) and lvl - hl(k) > L(1.06):
        out.append((g - 4, 'step_stable', on(k)))
    if rise[1] is not None:
        e, k = rise
        b, psd, g = bp(k, e)
        end = med(Y[max(k, m - max(3, (m - k) // 6)):])
        o = on(k)
        f = m - 2
        while f > 1 and med(Y[f - 1:f + 2]) > b + psd:
            f -= 1
        lb = [i for i in range(k, f) if Y[i] <= b + psd]
        if lb:
            o = min(max(o, E[lb[-1]] - 3), F[f])
        if end - b > max(L(1.2), 3 * psd) and end - hl(k) > L(1.1):
            out.append((g - 4 + (1e6 if e < st[0] * 0.98 else -1e6), 'sustained_rise', o))
    s = max(out, key=lambda z: z[0], default=(0, 'no_change', None))
    return s[1:] if s[0] >= 10 else ('no_change', None)


def main():
    I = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    O = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(O, exist_ok=True)
    for f in sorted(os.listdir(I)):
        if f.endswith('.in'):
            try:
                d = json.load(open(os.path.join(I, f), encoding='utf-8'))
                t = d['timestamps']
                lab, on = solve(t, d['values'])
                if on is not None:
                    on = round(min(max(on, t[0]), t[-1]), 4)
            except Exception:
                lab, on = 'no_change', None
            with open(os.path.join(O, f[:-3] + '.out'), 'w', encoding='utf-8') as g:
                g.write(json.dumps({'label': lab, 'onset_time': on}) + '\n')


if __name__ == '__main__':
    main()
