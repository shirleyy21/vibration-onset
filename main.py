import json, math, os

LG = math.log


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
        if g < LG(1.45) or g <= best or n - k - 1 < 4:
            continue
        cut = (s[k] + s[k + 1]) / 2
        S = [i for i in range(n) if x[i] < cut]
        H = [i for i in range(n) if x[i] >= cut]
        lo = med([x[i] for i in S])
        hq = quant([x[i] for i in H], 0.1)
        if hq - lo < LG(2.5):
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
    for i in list(glow):
        p = act.index(i)
        if (p > 0 and act[p - 1] in glow) or (p + 1 < len(act) and act[p + 1] in glow):
            low[i] = True
    for i in range(n):
        if low[i]:
            glow.discard(i)
    actall = [i for i in range(n) if not low[i]]
    if len(actall) < 15 or t[actall[-1]] - t[actall[0]] < 14:
        return 'insufficient_data', None
    clean = [i for i in actall if i not in glow and i not in ghigh]
    clean = drop_transients(t, x, low, clean)
    tail = c_rule(t, x, actall, clean)
    if tail:
        clean = clean[:-tail]
    lab, on = classify(t, x, clean, actall)
    if tail and lab == 'no_change':
        return 'insufficient_data', None
    return lab, on


def drop_transients(t, x, low, clean):
    """Drop the elevated decaying readings that follow a restart (after floor readings or a long silence)."""
    if len(clean) < 10:
        return clean
    ivs = sorted(t[clean[i + 1]] - t[clean[i]] for i in range(len(clean) - 1))
    mi = ivs[len(ivs) // 2]
    drop = set()
    for p in range(1, len(clean)):
        i, j = clean[p - 1], clean[p]
        floors = any(low[k] for k in range(i + 1, j))
        if not ((floors and t[j] - t[i] > 0.4) or t[j] - t[i] > max(3, 5 * mi)):
            continue
        r = t[j]
        later = [x[k] for k in clean[p:] if r + 3 < t[k] <= r + 12]
        if len(later) < 3:
            continue
        settled = med(later)
        sd = 1.4826 * med([abs(y - settled) for y in later]) + 0.03
        q = p
        while q < len(clean) and t[clean[q]] < r + 10 and x[clean[q]] > settled + 2 * sd:
            drop.add(clean[q])
            q += 1
    return [i for i in clean if i not in drop]


def c_rule(t, x, actall, clean):
    """Rule C: a clear upward departure in only the last 2..5 clean readings, within 7 days. Returns its length."""
    if len(clean) < 12:
        return 0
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
        # a return to an earlier high regime does not count
        lev = min(x[i] for i in tl)
        hist = [x[i] for i in pre]
        run = 0
        seen = False
        for y in hist:
            run = run + 1 if y >= lev - 0.05 else 0
            if run >= 3:
                seen = True
                break
        if seen:
            return 0
        return k
    return 0


class Pre:
    def __init__(s, u, y):
        s.u = u
        z = [0.0]
        s.c, s.y, s.yy, s.t, s.tt, s.ty, s.t3, s.t4, s.tty = ([0.0] for _ in range(9))
        for a, b in zip(u, y):
            for arr, val in ((s.c, 1), (s.y, b), (s.yy, b * b), (s.t, a), (s.tt, a * a), (s.ty, a * b),
                             (s.t3, a ** 3), (s.t4, a ** 4), (s.tty, a * a * b)):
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
    w = max(0.5, span / 700)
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
    Y = [rm[i] + max(-3 * sig, min(3 * sig, res[i])) for i in range(m)]
    P = Pre(U, Y)
    N, Sy, Syy = m, P.y[m], P.yy[m]
    sse0 = Syy - Sy * Sy / N
    # allowed onset positions: split k means bins k.. are post
    times = [t[i] for i in clean]
    ok = []
    for k in range(1, m):
        t_pre_last = B[k - 1][0][-1]
        t_post_first = B[k][0][0]
        npre = sum(1 for z in actall if t[z] <= t_pre_last)
        npost = sum(1 for z in actall if t[z] >= t_post_first)
        if npre >= 5 and npost >= 6 and t_pre_last - T0 >= 8 and t[actall[-1]] - t_post_first >= 11:
            ok.append(k)
    if not ok:
        return 'no_change', None

    def onset_at(k, u0=None):
        if u0 is not None:
            tt = T0 + u0 * sc
            return min(max(tt, B[k - 1][0][-1]), B[k][0][0]) if k > 0 else tt
        return (B[k - 1][0][-1] + B[k][0][0]) / 2

    best = {}
    R = [0, 0.5, 1, 2, 3, 5, 8, 12]
    for k in ok:
        u0 = (U[k - 1] + U[k]) / 2
        a, b0 = P.sse(0, k)
        c, b1 = P.sse(k, m)
        if 'step' not in best or a + c < best['step'][0]:
            best['step'] = (a + c, k, b0, b1, 0)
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
            if j < m - 2 and e < best['step'][0]:
                best['step'] = (e, k, bb, bb + cc, r)
        # hinge p=1
        nc = m - k
        St, Stt, Sty = P.r(P.t, k, m), P.r(P.tt, k, m), P.r(P.ty, k, m)
        Syp = P.r(P.y, k, m)
        G = St - u0 * nc
        GG = Stt - 2 * u0 * St + u0 * u0 * nc
        GY = Sty - u0 * Syp
        e, bb, cc = lsq(N, Sy, Syy, G, GG, GY)
        if cc > 0 and ('rise' not in best or e < best['rise'][0]):
            best['rise'] = (e, k, bb, cc, 1)
        # hinge p=2
        S3, S4, Stty = P.r(P.t3, k, m), P.r(P.t4, k, m), P.r(P.tty, k, m)
        G2 = GG
        GG2 = S4 - 4 * u0 * S3 + 6 * u0 * u0 * Stt - 4 * u0 ** 3 * St + u0 ** 4 * nc
        GY2 = Stty - 2 * u0 * Sty + u0 * u0 * Syp
        e, bb, cc = lsq(N, Sy, Syy, G2, GG2, GY2)
        if cc > 0 and e < best['rise'][0] if 'rise' in best else cc > 0:
            best['rise'] = (e, k, bb, cc, 2)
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
                best['spike'] = (e, k, b0, bm, bp, j)
    st = best['step']
    k = st[1]
    pre = Y[:k]
    base = med(pre)
    psd = max(sig, 1.4826 * med([abs(y - base) for y in pre]))
    end = med(Y[max(k, m - max(3, (m - k) // 4)):])
    peak = max(med(Y[i:i + 3]) for i in range(k, m - 2)) if m - k >= 3 else end
    feats = dict(base=base, psd=psd, sig=sig, end=end, peak=peak)
    gain = {key: (sse0 - val[0]) / (sig * sig) for key, val in best.items()}
    # no change: small elevation
    rise_amt = max(peak, end) - base
    if rise_amt < max(LG(1.15), 3 * psd):
        return 'no_change', None
    if 'spike' in best:
        sp = best['spike']
        if gain['spike'] > gain['step'] + 2 and (sp[3] - sp[2]) > max(LG(1.2), 3 * psd) and sp[4] - sp[2] < 0.4 * (sp[3] - sp[2]):
            return 'spike_recovery', onset_at(sp[1])
    if end - base < 0.5 * rise_amt:
        if 'spike' in best:
            return 'spike_recovery', onset_at(best['spike'][1])
        return 'no_change', None
    if 'rise' in best and best['rise'][0] < st[0] * 0.9:
        rk = best['rise'][1]
        return 'sustained_rise', onset_at(rk)
    return 'step_stable', onset_at(k)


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
