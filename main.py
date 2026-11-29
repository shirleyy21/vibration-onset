import bisect, json, math, os

LG = math.log
HW, HN = 6, 5
KD = 1
OFF = 3
SPE = 1.35
SPG = 100
TS = 5
RAMP = 0.9
QR = 0.95


def med(a):
    s = sorted(a)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def quant(a, q):
    s = sorted(a)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def find_low(t, x):
    """Indices of floor (inactive) readings: the low side of the widest gap in the sorted log values."""
    n = len(x)
    s = sorted(x)
    best, thr = 0.0, None
    for k in range(n - 1):
        g = s[k + 1] - s[k]
        if g < LG(1.45) or g <= best or n - k - 1 < 2:
            continue
        cut = (s[k] + s[k + 1]) / 2
        S = [i for i in range(n) if x[i] < cut]
        H = [i for i in range(n) if x[i] >= cut]
        lo = med([x[i] for i in S])
        hq = quant([x[i] for i in H], 0.1)
        if hq - lo < LG(2.5) or (lo > LG(0.3) and hq - lo < LG(20)) or (len(H) < 4 and (lo > LG(0.3) or hq - lo < LG(5))):
            continue
        first_h = t[H[0]]
        if all(t[i] < first_h for i in S) and hq - lo < LG(8) and not (lo < LG(0.25) and hq - lo > LG(3)):
            continue  # a leading low block looks like a step's baseline, not a floor
        best, thr = g, cut
    return [thr is not None and xi < thr for xi in x]


def solve(t, v):
    n = len(t)
    x = [LG(max(a, 1e-12)) for a in v]
    low = find_low(t, x)
    act = [i for i in range(n) if not low[i]]
    # local isolated lows / highs among the active readings
    glow, ghigh = set(), set()
    for p, i in enumerate(act):
        nb = [x[j] for j in act[max(0, p - 3):p] + act[p + 1:p + 4]]
        if len(nb) < 2:
            continue
        ref = med(nb)
        prv = x[act[p - 1]] if p > 0 else None
        nxt = x[act[p + 1]] if p + 1 < len(act) else None
        side = [y for y in (prv, nxt) if y is not None]
        if x[i] < ref - LG(2.8):
            glow.add(i)
        elif x[i] > ref + LG(2) and all(x[i] - y > LG(1.8) for y in side):
            ghigh.add(i)
    # isolated lows count as active glitches; runs of lows are inactive
    pos = {i: p for p, i in enumerate(act)}
    for i in list(glow):
        p = pos[i]
        if (p > 0 and act[p - 1] in glow) or (p + 1 < len(act) and act[p + 1] in glow):
            low[i] = True
    for i in range(n):
        if low[i]:
            glow.discard(i)
    actall = [i for i in range(n) if not low[i] or 0 < i < n - 1 and not low[i - 1] and not low[i + 1]]
    if len(actall) < 15 or t[actall[-1]] - t[actall[0]] < 14:
        return 'insufficient_data', None
    clean = [i for i in actall if not low[i] and i not in glow and i not in ghigh]
    clean = drop_transients(t, x, low, clean)
    tail, isc = c_rule(t, x, low, actall, clean)
    if tail:
        clean = clean[:-tail]
    lab, on = classify(t, x, clean, actall)
    if isc == 3 and lab == 'spike_recovery':
        return 'no_change', None  # the elevated level recurs at the end: an operating level
    if isc == 1 and lab == 'no_change':
        return 'insufficient_data', None
    return lab, on


def drop_transients(t, x, low, clean):
    """Drop the elevated decaying readings that follow a restart (after floor readings or a long silence)."""
    if len(clean) < 10:
        return clean
    ivs = sorted(t[clean[i + 1]] - t[clean[i]] for i in range(len(clean) - 1))
    mi = ivs[len(ivs) // 2]
    ct = [t[i] for i in clean]
    drop = set()
    for p in range(1, len(clean)):
        i, j = clean[p - 1], clean[p]
        floors = any(low[k] for k in range(i + 1, j))
        if not ((floors and t[j] - t[i] > 0.4) or t[j] - t[i] > max(3, 5 * mi)):
            continue
        r = t[j]
        later = [x[k] for k in clean[bisect.bisect_right(ct, r + 3):bisect.bisect_right(ct, r + 12)]]
        endt = len(later) < 3
        if endt and ct[-1] > r + 12:
            continue
        if endt:
            later = [x[k] for k in clean[max(0, p - 6):p]]  # near the end: compare with the level before
        settled = med(later)
        sd = 1.4826 * med([abs(y - settled) for y in later]) + 0.03
        q = p
        while q < len(clean) and t[clean[q]] < r + 3 and x[clean[q]] > settled + 2 * sd:
            q += 1
        back = q < len(clean) and x[clean[q]] <= settled + 2 * sd
        if q > p and (not endt or back or x[clean[q - 1]] < x[clean[p]] - 0.05):
            drop.update(clean[p:q])
    return [i for i in clean if i not in drop]


def c_rule(t, x, low, actall, clean):
    """An upward departure in only the last 2..5 clean readings within 7 days: (its length, 1 rule C / 2 restart transient / 3 earlier level)."""
    if len(clean) < 12:
        return 0, 0
    for k in range(5, 1, -1):
        tl = clean[-k:]
        pre = clean[:-k]
        pt = [i for i in pre if t[i] >= t[pre[-1]] - 15][-30:]
        if len(pt) < 5:
            pt = pre[-8:]
        ref = med([x[i] for i in pt])
        sd = 1.4826 * med([abs(x[i] - ref) for i in pt])
        thr = ref + max(LG(1.25), 4 * sd)
        if min(x[i] for i in tl) <= thr or x[pre[-1]] > thr:
            continue
        first = tl[0]
        lastpre = max(i for i in actall if t[i] < t[first])
        if t[actall[-1]] - (t[lastpre] + t[first]) / 2 >= 7:
            continue
        # a restart transient (after floor readings or a long silence) decays instead of rising
        gaps = sorted(t[clean[i + 1]] - t[clean[i]] for i in range(len(clean) - 1))
        if (any(low[i] for i in range(pre[-1] + 1, first)) or t[first] - t[pre[-1]] > max(TS, 8 * gaps[len(gaps) // 2])) and x[tl[-1]] < x[tl[0]] + 0.05:
            return k, 0
        # a return to an earlier high regime does not count
        lev = ref + 0.75 * (med([x[i] for i in tl]) - ref)
        seen = any(med([x[i] for i in pre[j:j + 3]]) >= lev for j in range(len(pre) - 2))
        return k, 3 if seen else 1
    return 0, 0


class Pre:
    def __init__(s, u, y):
        s.c, s.y, s.yy, s.t, s.tt, s.ty = ([0.0] for _ in range(6))
        for a, b in zip(u, y):
            for arr, val in ((s.c, 1), (s.y, b), (s.yy, b * b), (s.t, a), (s.tt, a * a), (s.ty, a * b)):
                arr.append(arr[-1] + val)

    def r(s, arr, i, j):
        return arr[j] - arr[i]

    def sse(s, i, j):
        c = s.r(s.c, i, j)
        if c == 0:
            return 0.0, 0.0
        y = s.r(s.y, i, j)
        return s.r(s.yy, i, j) - y * y / c, y / c


def lsq(N, Sy, Syy, G, GG, GY):
    det = N * GG - G * G
    if det <= 1e-12:
        return Syy - Sy * Sy / N, Sy / N, 0.0
    b = (Sy * GG - G * GY) / det
    c = (N * GY - G * Sy) / det
    return Syy - b * Sy - c * GY, b, c


def classify(t, x, clean, actall):
    T0 = t[clean[0]]
    span = t[clean[-1]] - T0
    w = max(0.5, span / 300)
    bins = []
    for i in clean:
        k = int((t[i] - T0) / w)
        if bins and bins[-1][0] == k:
            bins[-1][1].append(i)
        else:
            bins.append((k, [i]))
    B = [([t[i] for i in g], med([x[i] for i in g])) for _, g in bins]
    m = len(B)
    if m < 8:
        return 'no_change', None
    sc = max(span, 1e-9)
    U = [(sum(ts) / len(ts) - T0) / sc for ts, _ in B]
    Y = [y for _, y in B]
    # clip outliers against a rolling median
    rm = [med(Y[max(0, i - 3):i + 4]) for i in range(m)]
    res = [Y[i] - rm[i] for i in range(m)]
    sig = max(0.01, 1.4826 * med([abs(r) for r in res]))
    big = [abs(r) > 3 * sig for r in res]
    Y = [rm[i] + max(-3 * sig, min(3 * sig, res[i])) if big[i] and not any(big[j] and res[j] * res[i] > 0 for j in (i - 1, i + 1) if 0 <= j < m) else Y[i] for i in range(m)]
    P = Pre(U, Y)
    N, Sy, Syy = m, P.y[m], P.yy[m]
    sse0 = Syy - Sy * Sy / N
    # allowed onset positions: split k means bins k.. are post
    at = [t[i] for i in actall]
    ok = []
    for k in range(1, m):
        t_pre_last = B[k - 1][0][-1]
        t_post_first = B[k][0][0]
        npre = bisect.bisect_right(at, t_pre_last)
        npost = len(at) - bisect.bisect_left(at, t_post_first)
        if npre >= 6 and npost >= 7 and t_pre_last - T0 >= 10 and t[actall[-1]] - t_post_first >= 13:
            ok.append(k)
    if not ok:
        return 'no_change', None

    def onset_at(k):
        return (B[k - 1][0][-1] + B[k][0][0]) / 2

    best = {}
    R = [0, 0.5, 1, 2, 3, 5, 8, 12]
    for k in ok:
        a, b0 = P.sse(0, k)
        c, b1 = P.sse(k, m)
        if 'abr' not in best or a + c < best['abr'][0]:
            best['abr'] = (a + c, k, b0, b1, 0)
    best['step'] = best['abr']
    for k in ok:
        u0 = (U[k - 1] + U[k]) / 2
        a, b0 = P.sse(0, k)
        # ramps
        for r in R[1:]:
            rr = r / sc
            j = k
            while j < m and U[j] < u0 + rr:
                j += 1
            n1 = P.r(P.c, k, j)
            s1 = P.r(P.t, k, j) - u0 * n1
            s2 = P.r(P.tt, k, j) - 2 * u0 * P.r(P.t, k, j) + u0 * u0 * n1
            sy1 = P.r(P.ty, k, j) - u0 * P.r(P.y, k, j)
            n2 = m - j
            G = s1 / rr + n2
            GG = s2 / rr / rr + n2
            GY = sy1 / rr + P.r(P.y, j, m)
            e, bb, cc = lsq(N, Sy, Syy, G, GG, GY)
            if j < m - 2 and e < RAMP * best['abr'][0] and e < best['step'][0]:
                best['step'] = (e, k, bb, bb + cc, r)
        # hinges with several powers
        for pw in (-0.01, -0.02, -0.05, -0.1, 1, 2):
            G = GG = GY = 0.0
            for i in range(k, m):
                g = (U[i] - u0) ** pw if pw > 0 else LG(1 - (U[i] - u0) / pw)
                G += g
                GG += g * g
                GY += g * Y[i]
            e, bb, cc = lsq(N, Sy, Syy, G, GG, GY)
            if cc > 0 and ('rise' not in best or e < best['rise'][0]):
                best['rise'] = (e, k, bb, cc, pw)
        # spike: pre, elevated [k, j), post
        for j in range(k + 2, m):
            if U[j] - U[k] > 40 / sc:
                break
            c1, bm = P.sse(k, j)
            c2, bp = P.sse(j, m)
            if m - j < 2:
                continue
            e = a + c1 + c2
            if bm > b0 and bp - b0 < 0.5 * (bm - b0) and ('spike' not in best or e < best['spike'][0]):
                best['spike'] = (e, k, j)

    def hi_level(k, a=0):
        # the highest sustained level in bins [a, k) (rolling median over ~4 days)
        h = -1e9
        for i in range(a, k):
            win = [Y[j] for j in range(i, k) if U[j] - U[i] <= HW / sc]
            if len(win) >= HN:
                h = max(h, med(win))
        return h if h > -1e9 else max(Y[a:k])

    out = []
    if 'spike' in best:
        _, k, j = best['spike']
        base = med(Y[:k])
        psd = max(sig, 1.4826 * med([abs(y - base) for y in Y[:k]]))
        el = [med(Y[i:min(j, i + 3)]) for i in range(k, j)]
        elev = max(el) - base
        rec = med(Y[j:]) - base
        g = (sse0 - best['spike'][0]) / sig ** 2
        if g > SPG and elev > max(LG(SPE), 3 * psd) and rec < 0.5 * elev and max(el) - hi_level(k) > LG(1.08) and hi_level(m, j) - base < 0.7 * elev:
            out.append((g - 6, 'spike_recovery', onset_at(k)))
    st = best['step']
    k, r = st[1], st[4]
    base = med(Y[:k])
    psd = max(sig, 1.4826 * med([abs(y - base) for y in Y[:k]]))
    tr = T0 + U[k] * sc + r
    post = [Y[i] for i in range(k, m) if T0 + U[i] * sc >= tr]
    lvl = med(post) if post else Y[-1]
    end = med(Y[max(k, m - max(3, (m - k) // 4)):])
    hi = hi_level(k)
    g = (sse0 - st[0]) / sig ** 2
    if lvl - base > max(LG(1.18), 3 * psd) and end - base > 0.6 * (lvl - base) and lvl - hi > LG(1.06):
        out.append((g - 4, 'step_stable', onset_at(k)))
    if 'rise' in best:
        rs = best['rise']
        k = rs[1]
        base = med(Y[:k])
        psd = max(sig, 1.4826 * med([abs(y - base) for y in Y[:k]]))
        end = med(Y[max(k, m - max(3, (m - k) // 6)):])
        g = (sse0 - rs[0]) / sig ** 2
        on = onset_at(k)
        if KD:
            # the onset cannot precede the last baseline reading before the persistent departure
            thr = base + KD * psd
            f = m - 2
            while f > 1 and med(Y[f - 1:f + 2]) > thr:
                f -= 1
            lb = [i for i in range(k, f) if Y[i] <= thr]
            if lb:
                on = min(max(on, B[lb[-1]][0][-1] - OFF), B[f][0][0])
        if end - base > max(LG(1.2), 3 * psd) and end - hi_level(k) > LG(1.1):
            out.append((g - 4 + (1e6 if rs[0] < st[0] * QR else -1e6), 'sustained_rise', on))
    if not out:
        return 'no_change', None
    out.sort(key=lambda z: -z[0])
    if out[0][0] < 10:
        return 'no_change', None
    return out[0][1], out[0][2]


def main():
    ind = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outd = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outd, exist_ok=True)
    for fn in sorted(os.listdir(ind)):
        if not fn.endswith('.in'):
            continue
        try:
            with open(os.path.join(ind, fn), encoding='utf-8') as f:
                d = json.loads(f.read())
            lab, on = solve(d['timestamps'], d['values'])
        except Exception:
            lab, on = 'no_change', None
        if on is not None:
            on = round(min(max(on, d['timestamps'][0]), d['timestamps'][-1]), 4)
        with open(os.path.join(outd, fn[:-3] + '.out'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'label': lab, 'onset_time': on}) + '\n')


if __name__ == '__main__':
    main()
