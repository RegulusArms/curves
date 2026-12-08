#!/usr/bin/env python3
"""The ecdlp.live challenge curves: parameters, daily target keys, and submission signatures.

  python3 curves.py list                                  the curves and their sizes
  python3 curves.py today CURVE [--round R]               today's target key (drand + RFC 9380 hash-to-curve)
  python3 curves.py params CURVE [PUBKEY ...]             rho params file (default: today's key)
  python3 curves.py random CURVE                          rho params file for a random key (answer included)
  python3 curves.py round CURVE PUBKEY                    which recent round a public key belongs to
  python3 curves.py next CURVE                            wait for the next 00:00 UTC round, print its key
  python3 curves.py proof CURVE --key FILE --handle H --round R    submission signature + request
  python3 curves.py submit CURVE --key FILE --handle H --round R   sign and POST it to ecdlp.live
  python3 curves.py verify CURVE --round R --handle H --sig HEX PUBKEY

Parameters are those of the site's source (crates/ecdlp-core: small_curve.rs and
big_weierstrass.rs); `python3 curves.py check` re-verifies them (p, n prime, G on the curve,
n*G = O). The target for each curve changes every day at 00:00 UTC: it is hash-to-curve of
the drand quicknet randomness for the first round at or after midnight.
"""
import argparse, datetime, hashlib, hmac, json, math, os, random, sys, urllib.error, urllib.request

H = lambda s: int(s.replace("_", ""), 16)

# id: p, a, b, n, h, gx, gy, SSWU Z, hash-to-field length L, DST suite
CURVES = {
    "ecdlp-36": dict(p=H("0000_000f_ffff_fffb"), a=-3, b=33, n=H("0000_000f_fff9_11cb"), h=1,
                     gx=2, gy=H("0000_0003_f3f2_025c"), z=-5, L=21, suite="ECDLP36_XMD:SHA-256_SSWU_RO_"),
    "ecdlp-52": dict(p=H("000f_ffff_ffff_ff53"), a=-3, b=124, n=H("000f_ffff_f93b_7551"), h=1,
                     gx=2, gy=H("000b_aa6a_51ea_47ae"), z=-3, L=23, suite="ECDLP52_XMD:SHA-256_SSWU_RO_"),
    "ecdlp-64": dict(p=H("ffff_ffff_ffff_ff43"), a=-3, b=147, n=H("ffff_ffff_f411_0c1d"), h=1,
                     gx=4, gy=H("c8ff_9798_44ad_4580"), z=7, L=24, suite="ECDLP64_XMD:SHA-256_SSWU_RO_"),
    "ecdlp-80": dict(p=H("ffffffffffffffffffbf"), a=H("ffffffffffffffffffbc"), b=5, n=H("fffffffffe820ef79bab"), h=1,
                     gx=7, gy=H("1112b53010172edf2664"), z=-4, L=26, suite="ECDLP80_XMD:SHA-256_SSWU_RO_"),
    "ecdlp-96": dict(p=H("ffffffffffffffffffffffef"), a=H("ffffffffffffffffffffffec"), b=0x49,
                     n=H("ffffffffffffc9e15e67db59"), h=1, gx=2, gy=H("6eaad194bd901851b2f6cfaa"),
                     z=-4, L=28, suite="ECDLP96_XMD:SHA-256_SSWU_RO_"),
    "eccp-109": dict(p=H("1bd579792b380b5b521e6d9fb599"), a=H("0fd4c926fd178e9805e663021744"),
                     b=H("153d3cbb508ffe3a7f31ff4faffd"), n=H("1bd579792b380b049c4d13a75ae5"), h=1,
                     gx=H("04cc974ebbcbfdc3636feb9f11c7"), gy=H("07611b0eb1229c0bfc5f35521692"),
                     z=3, L=30, suite="ECCp109_XMD:SHA-256_SSWU_RO_"),
    "secp112r1": dict(p=H("db7c2abf62e35e668076bead208b"), a=H("db7c2abf62e35e668076bead2088"),
                      b=H("659ef8ba043916eede8911702b22"), n=H("db7c2abf62e35e7628dfac6561c5"), h=1,
                      gx=H("09487239995a5ee76b55f9c2f098"), gy=H("a89ce5af8724c0a23e0e0ff77500"),
                      z=14, L=30, suite="secp112r1_XMD:SHA-256_SSWU_RO_"),
    "curve125": dict(p=H("1ffffffffffffffffffffffffffffff7"), a=H("15555555555555555555555341571e0f"),
                     b=H("0f684bda12f684bda1308f79f3c0fd9b"), n=H("07fffffffffffffff86372349fbba0eb"), h=4,
                     gx=H("15555555555555555555555555562a79"), gy=H("0b976324a6df18ef4c6bca2f90249a7e"),
                     z=-2, L=32, suite="CURVE125_XMD:SHA-256_SSWU_RO_"),
    "eccp-131": dict(p=H("048e1d43f293469e33194c43186b3abc0b"), a=H("041cb121ce2b31f608a76fc8f23d73cb66"),
                     b=H("02f74f717e8dec90991e5ea9b2ff03da58"), n=H("048e1d43f293469e317f7ed728f6b8e6f1"), h=1,
                     gx=H("03df84a96b5688ef574fa91a32e197198a"), gy=H("014721161917a44fb7b4626f36f0942e71"),
                     z=6, L=33, suite="ECCp131_XMD:SHA-256_SSWU_RO_"),
}
for _c in CURVES.values():
    _c["a"] %= _c["p"]
    _c["z"] %= _c["p"]
    _c["bytes"] = (_c["p"].bit_length() + 7) // 8     # SEC1 coordinate width
    _c["nbytes"] = (_c["n"].bit_length() + 7) // 8    # width of r and of s in a signature

DRAND_CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"   # quicknet
DRAND_GENESIS, DRAND_PERIOD = 1692803367, 3
DRAND_URLS = ["https://api.drand.sh", "https://drand.cloudflare.com", "https://api2.drand.sh"]
UA = {"user-agent": "curves-rho"}   # some mirrors refuse Python's default user agent
SITE = "https://ecdlp.live"


def curve(name):
    c = CURVES.get(name.lower())
    if not c:
        sys.exit(f"unknown curve {name!r}; one of: {', '.join(CURVES)}")
    return c


# ---------------------------------------------------------------- group arithmetic
def add(c, P, Q):
    p = c["p"]
    if P is None: return Q
    if Q is None: return P
    if P[0] == Q[0]:
        if (P[1] + Q[1]) % p == 0: return None
        lam = (3 * P[0] * P[0] + c["a"]) * pow(2 * P[1], -1, p) % p
    else:
        lam = (Q[1] - P[1]) * pow(Q[0] - P[0], -1, p) % p
    x = (lam * lam - P[0] - Q[0]) % p
    return (x, (lam * (P[0] - x) - P[1]) % p)


def mul(c, k, P):
    R = None
    while k:
        if k & 1: R = add(c, R, P)
        P = add(c, P, P)
        k >>= 1
    return R


def sqrt_mod(a, p):
    """A square root mod prime p (Tonelli-Shanks), or None."""
    a %= p
    if a == 0: return 0
    if pow(a, (p - 1) // 2, p) != 1: return None
    if p % 4 == 3: return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0: q //= 2; s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1: z += 1
    m, cc, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1: t2 = t2 * t2 % p; i += 1
        b = pow(cc, 1 << (m - i - 1), p)
        m, cc, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


def on_curve(c, P):
    x, y = P
    return 0 <= x < c["p"] and 0 <= y < c["p"] and (y * y - (x ** 3 + c["a"] * x + c["b"])) % c["p"] == 0


def encode(c, P, compressed=True):
    L = c["bytes"]
    if compressed:
        return ("03" if P[1] & 1 else "02") + P[0].to_bytes(L, "big").hex()
    return "04" + P[0].to_bytes(L, "big").hex() + P[1].to_bytes(L, "big").hex()


def parse_pubkey(c, parts):
    """'X Y' / 'X,Y' (decimal or 0x hex) or SEC1 hex (04|X|Y, 02|X, 03|X); checked to be in <G>."""
    import re
    txt = " ".join(parts).strip()
    toks = [t for t in re.split(r"[\s,()]+", txt) if t]
    p, L = c["p"], c["bytes"]
    if len(toks) == 2:
        x, y = (int(t, 0) for t in toks)
    elif len(toks) == 1:
        h = toks[0].lower().removeprefix("0x")
        if not re.fullmatch(r"[0-9a-f]+", h) or len(h) % 2:
            raise ValueError("unrecognised public key format")
        tag, body = h[:2], bytes.fromhex(h[2:])
        if tag == "04" and len(body) == 2 * L:
            x, y = int.from_bytes(body[:L], "big"), int.from_bytes(body[L:], "big")
        elif tag in ("02", "03") and len(body) == L:
            x = int.from_bytes(body, "big")
            y = sqrt_mod((x ** 3 + c["a"] * x + c["b"]) % p, p)
            if y is None:
                raise ValueError("no point with that x-coordinate on this curve")
            if (y & 1) != (tag == "03"):
                y = p - y
        else:
            raise ValueError(f"SEC1 key for this curve must be 04+{2*L} bytes or 02/03+{L} bytes of hex")
    else:
        raise ValueError("give the public key as X Y, X,Y or SEC1 hex")
    if not on_curve(c, (x, y)):
        raise ValueError("that point is not on the curve")
    if mul(c, c["n"], (x, y)) is not None:
        raise ValueError("point is not in the subgroup generated by G")
    return x, y


# ---------------------------------------------------------------- RFC 9380 hash-to-curve
def expand_message_xmd(msg, dst, n):
    if len(dst) > 255:
        dst = hashlib.sha256(b"H2C-OVERSIZE-DST-" + dst).digest()
    dstp = dst + bytes([len(dst)])
    ell = (n + 31) // 32
    b0 = hashlib.sha256(bytes(64) + msg + n.to_bytes(2, "big") + b"\0" + dstp).digest()
    bs = [hashlib.sha256(b0 + b"\1" + dstp).digest()]
    for i in range(2, ell + 1):
        bs.append(hashlib.sha256(bytes(x ^ y for x, y in zip(b0, bs[-1])) + bytes([i]) + dstp).digest())
    return b"".join(bs)[:n]


def sswu(c, u):
    """Simplified SWU (RFC 9380 6.6.2) straight onto y^2 = x^3 + a x + b (a, b != 0)."""
    p, A, B, Z = c["p"], c["a"], c["b"], c["z"]
    inv = lambda v: pow(v, p - 2, p)
    tv1 = (Z * Z * pow(u, 4, p) + Z * u * u) % p
    tv1 = inv(tv1) if tv1 else 0
    x1 = (-B * inv(A) * (1 + tv1)) % p if tv1 else B * inv(Z * A) % p
    gx1 = (x1 ** 3 + A * x1 + B) % p
    y = sqrt_mod(gx1, p)
    if y is not None:
        x = x1
    else:
        x = Z * u * u * x1 % p
        y = sqrt_mod((x ** 3 + A * x + B) % p, p)
    if (u & 1) != (y & 1):
        y = (p - y) % p
    return (x, y)


def target_key(c, rnd, randomness):
    """The day's public key: hash_to_curve(msg) with msg = 'ecdlp.live:v1:round:<round>:' + 32 raw bytes."""
    msg = f"ecdlp.live:v1:round:{rnd}:".encode() + randomness
    dst = b"ECDLP.LIVE-V1-with-" + c["suite"].encode()
    uni = expand_message_xmd(msg, dst, 2 * c["L"])
    u0, u1 = (int.from_bytes(uni[i * c["L"]:(i + 1) * c["L"]], "big") % c["p"] for i in range(2))
    P = add(c, sswu(c, u0), sswu(c, u1))
    return mul(c, c["h"], P) if c["h"] > 1 else P


# ---------------------------------------------------------------- drand rounds
def round_for_day(day):
    """First drand quicknet round at or after 00:00 UTC of `day` (a date)."""
    mid = int(datetime.datetime(day.year, day.month, day.day, tzinfo=datetime.timezone.utc).timestamp())
    return -(-(mid - DRAND_GENESIS) // DRAND_PERIOD) + 1


def round_time(rnd):
    return DRAND_GENESIS + (rnd - 1) * DRAND_PERIOD


def drand_randomness(rnd):
    err = None
    for base in DRAND_URLS:
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{base}/{DRAND_CHAIN}/public/{rnd}", headers=UA), timeout=10) as r:
                j = json.load(r)
            if int(j["round"]) == rnd:
                return bytes.fromhex(j["randomness"])
        except Exception as e:   # try the next mirror
            err = e
    raise RuntimeError(f"could not fetch drand round {rnd}: {err}")


# ---------------------------------------------------------------- site signatures
def bits2int(b, qlen):
    v = int.from_bytes(b, "big")
    return v >> max(0, len(b) * 8 - qlen)


def rfc6979_k(c, d, h1):
    """Deterministic nonce (RFC 6979 3.2) with HMAC-SHA256."""
    n, qlen = c["n"], c["n"].bit_length()
    rl = (qlen + 7) // 8
    i2o = lambda v: v.to_bytes(rl, "big")
    bx = i2o(d) + i2o(bits2int(h1, qlen) % n)
    V, K = b"\1" * 32, b"\0" * 32
    K = hmac.new(K, V + b"\0" + bx, hashlib.sha256).digest(); V = hmac.new(K, V, hashlib.sha256).digest()
    K = hmac.new(K, V + b"\1" + bx, hashlib.sha256).digest(); V = hmac.new(K, V, hashlib.sha256).digest()
    while True:
        T = b""
        while len(T) < rl:
            V = hmac.new(K, V, hashlib.sha256).digest(); T += V
        k = bits2int(T[:rl], qlen)
        if 1 <= k < n:
            return k
        K = hmac.new(K, V + b"\0", hashlib.sha256).digest(); V = hmac.new(K, V, hashlib.sha256).digest()


def canonical_message(name, rnd, handle):
    return f"ecdlp.live|v1|{name}|{rnd}|{handle}"


def site_sign(c, d, msg):
    """ECDSA-SHA256, RFC 6979 nonce, low-s, fixed-width r||s (IEEE P1363) hex."""
    n, G = c["n"], (c["gx"], c["gy"])
    h1 = hashlib.sha256(msg.encode()).digest()
    z = bits2int(h1, n.bit_length()) % n
    k = rfc6979_k(c, d, h1)
    r = mul(c, k, G)[0] % n
    s = pow(k, -1, n) * (z + r * d) % n
    if s > n // 2:
        s = n - s
    assert r and s
    w = c["nbytes"]
    return r.to_bytes(w, "big").hex() + s.to_bytes(w, "big").hex()


def site_verify(c, Q, msg, sig_hex):
    n, w = c["n"], c["nbytes"]
    sig = bytes.fromhex(sig_hex)
    if len(sig) != 2 * w: return False
    r, s = int.from_bytes(sig[:w], "big"), int.from_bytes(sig[w:], "big")
    if not (0 < r < n and 0 < s <= n // 2): return False
    z = bits2int(hashlib.sha256(msg.encode()).digest(), n.bit_length()) % n
    sw = pow(s, -1, n)
    X = add(c, mul(c, z * sw % n, (c["gx"], c["gy"])), mul(c, r * sw % n, Q))
    return X is not None and X[0] % n == r


# ---------------------------------------------------------------- checks
def isprime(n):
    if n < 2: return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0: return n == q
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for _ in range(40):
        x = pow(random.randrange(2, n - 1), d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else:
            return False
    return True


def post_json(path, body):
    req = urllib.request.Request(SITE + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "user-agent": "curves-rho"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def clock_offset():
    """Local clock minus drand time, in seconds: watch the latest round tick over and compare.
    Includes the beacon's publication delay (a few tenths of a second), so ~0.0-0.5 means in sync."""
    import time
    def latest():
        for base in DRAND_URLS:
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{base}/{DRAND_CHAIN}/public/latest", headers=UA), timeout=5) as r:
                    return int(json.load(r)["round"])
            except Exception:
                continue
        raise RuntimeError("drand unreachable")
    r0 = latest()
    deadline = time.time() + 8
    while time.time() < deadline:
        time.sleep(0.1)
        r = latest()
        if r != r0:
            return time.time() - round_time(r)
    raise RuntimeError("drand round did not advance")


def wait_for_next_round(rnd=None):
    """Sleep until the first drand round of the next UTC day (or round `rnd`) exists; return (round, randomness).
    Polling starts 10 s early (more if the local clock is behind), so a slow clock does not delay the start."""
    import time
    now = datetime.datetime.now(datetime.timezone.utc)
    rnd = rnd or round_for_day(now.date() + datetime.timedelta(days=1))
    try:
        off = clock_offset()
        note = ("fine: includes the network delay, so a correct clock reads about +0.3 to +1.5 s" if off >= 0
                else "clock BEHIND: polling starts that much earlier to make up for it")
        print(f"clock check: {off:+.2f} s against drand ({note})", file=sys.stderr)
    except RuntimeError as e:
        off = 0.0
        print(f"clock check skipped: {e}", file=sys.stderr)
    t = round_time(rnd) - 10 + min(off, 0.0)   # local time at which to start asking
    while True:
        left = t - time.time()
        if left <= 0: break
        print(f"waiting for drand round {rnd} (00:00 UTC): starts in {int(left) // 3600}h {int(left) % 3600 // 60:02d}m {int(left) % 60:02d}s ",
              file=sys.stderr, end="\r", flush=True)
        time.sleep(min(left, 60 if left > 120 else 0.5))
    print(file=sys.stderr)
    while True:   # HTTP 425 until the round exists; it is published within a fraction of a second of its time
        try:
            return rnd, drand_randomness(rnd)
        except RuntimeError:
            time.sleep(0.2)


# ---------------------------------------------------------------- the race: kept-alive connections
class Conn:
    """One HTTPS connection kept open between requests (a new one costs a TCP and TLS handshake,
    100-1000 ms); reopened once if the server has closed it."""
    def __init__(self, host):
        import http.client, threading
        self.host, self.c, self.lock, self.hc = host, None, threading.Lock(), http.client

    def request(self, method, path, body=None, headers=None, timeout=5):
        h = dict(UA); h.update(headers or {})
        with self.lock:
            for attempt in (0, 1):
                try:
                    if self.c is None:
                        self.c = self.hc.HTTPSConnection(self.host, timeout=timeout)
                    self.c.request(method, path, body=body, headers=h)
                    r = self.c.getresponse()
                    return r.status, r.read()
                except (self.hc.HTTPException, OSError):
                    try:
                        self.c.close()
                    except Exception:
                        pass
                    self.c = None
                    if attempt:
                        raise


def race_round(rnd, conns, start, poll=0.015):
    """Poll every mirror in parallel from `start` (local time) until one has round `rnd`.
    Returns (randomness, mirror host, local time it arrived)."""
    import threading, time
    found, done = [], threading.Event()

    def run(cn):
        while not done.is_set():
            gap = start - time.time()
            if gap > 0.3:   # not yet: keep the connection warm without hammering
                try:
                    cn.request("GET", f"/{DRAND_CHAIN}/public/latest")
                except Exception:
                    pass
                time.sleep(min(1.0, gap - 0.25))
                continue
            try:
                st, data = cn.request("GET", f"/{DRAND_CHAIN}/public/{rnd}")
                if st == 200:
                    j = json.loads(data)
                    if int(j["round"]) == rnd and not done.is_set():
                        found.append((bytes.fromhex(j["randomness"]), cn.host, time.time()))
                        done.set()
                        return
            except Exception:
                time.sleep(0.05)
            time.sleep(poll)

    for cn in conns:
        threading.Thread(target=run, args=(cn,), daemon=True).start()
    done.wait()
    return found[0]


def submission(name, c, d, rnd, handle):
    Q = mul(c, d, (c["gx"], c["gy"]))
    msg = canonical_message(name, rnd, handle)
    sig = site_sign(c, d, msg)
    if not site_verify(c, Q, msg, sig):
        sys.exit("internal error: the signature does not verify")
    return msg, dict(curve_id=name, round=rnd, handle=handle, signature_hex=sig, public_key_hex=encode(c, Q))


def check_handle(h):
    import re
    if not re.fullmatch(r"[A-Za-z0-9_]{1,15}", h or ""):
        sys.exit("the handle must be 1-15 letters, digits or _")


def arm(name, c, a):
    """Wait for the round, hand its key to the waiting solver, then sign (and post) its answer at once.
    Connections to the drand mirrors and to ecdlp.live are opened beforehand and kept warm, the
    mirrors are polled in parallel from just before the round's time, and the answer file is
    watched every 0.5 ms. Prints when each step happened, in ms after the round's time."""
    import threading, time
    if a.handle:
        check_handle(a.handle)
    now = datetime.datetime.now(datetime.timezone.utc)
    rnd = a.round or round_for_day(now.date() + datetime.timedelta(days=1))
    try:
        off = clock_offset()
        print(f"clock check: {off:+.2f} s against drand ({'fine: includes the network delay' if off >= 0 else 'clock BEHIND: polling starts that much earlier'})",
              file=sys.stderr)
    except RuntimeError as e:
        off = 0.0
        print(f"clock check skipped: {e}", file=sys.stderr)
    t_round = round_time(rnd)               # the round's time (00:00 UTC for a daily key)
    start = t_round - 0.05 + min(off, 0.0)  # local time to start fast polling
    while True:                             # sleep until 20 s before, showing a countdown
        left = start - 20 - time.time()
        if left <= 0:
            break
        print(f"waiting for drand round {rnd}: {int(left + 20) // 3600}h {int(left + 20) % 3600 // 60:02d}m {int(left + 20) % 60:02d}s ",
              file=sys.stderr, end="\r", flush=True)
        time.sleep(min(left, 30))
    print(file=sys.stderr)
    mirrors = [Conn(u.split("://", 1)[1]) for u in DRAND_URLS]
    site = Conn(SITE.split("://", 1)[1])
    warm_stop = threading.Event()

    def keep_site_warm():   # a cheap request every few seconds keeps the connection open
        while not warm_stop.is_set():
            try:
                site.request("HEAD", "/")
            except Exception:
                pass
            warm_stop.wait(4)
    if a.handle and a.submit:
        threading.Thread(target=keep_site_warm, daemon=True).start()
    R, host, t_drand = race_round(rnd, mirrors, start)
    Q = target_key(c, rnd, R)
    tmp = a.keyfile + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{Q[0]} {Q[1]}\n")
    os.replace(tmp, a.keyfile)
    t_key = time.time()
    with open(a.keyfile + ".round", "w") as f:   # for run.sh, to file the result under runs/<qx>
        f.write(f"{rnd} {Q[0]},{Q[1]}\n")
    ms = lambda t: f"{(t - t_round) * 1000:+.0f} ms"
    print(f"round {rnd} from {host} at {ms(t_drand)}; key {encode(c, Q)} handed to the solver at {ms(t_key)}", flush=True)
    while True:
        try:
            d = int(open(a.answer).read().split()[0])
            break
        except (OSError, ValueError, IndexError):
            pass
        if a.pid:
            try:
                os.kill(a.pid, 0)
            except ProcessLookupError:
                time.sleep(0.2)   # it may have written the answer as it exited
                if not os.path.exists(a.answer):
                    warm_stop.set()
                    sys.exit("the solver stopped without an answer")
        time.sleep(0.0005)
    t_ans = time.time()
    if mul(c, d, (c["gx"], c["gy"])) != Q:
        warm_stop.set()
        sys.exit(f"the solver's answer {d} does not match the key")
    if not a.handle:
        warm_stop.set()
        print(f"solved at {ms(t_ans)} ({(t_ans - t_key) * 1000:.0f} ms after the key was handed over)")
        return
    msg, body = submission(name, c, d, rnd, a.handle)
    t_sig = time.time()
    if a.submit:
        path = "/api/verify" if a.verify_post else "/api/submissions"
        st, text = site.request("POST", path, json.dumps(body).encode(), {"content-type": "application/json"}, timeout=30)
        t_post = time.time()
        warm_stop.set()
        print(f"solved at {ms(t_ans)}, signed at {ms(t_sig)}, ecdlp.live answered at {ms(t_post)} "
              f"(the request took {(t_post - t_sig) * 1000:.0f} ms)\n{'checked (rehearsal, nothing recorded)' if a.verify_post else 'submitted'} {msg}\n"
              f"ecdlp.live answered {st}: {text.decode(errors='replace')}", flush=True)
        sys.exit(0 if st in (200, 201, 202) else 1)
    warm_stop.set()
    print(f"solved at {ms(t_ans)}, signed at {ms(t_sig)}")
    print(f"message:   {msg}\nsignature: {body['signature_hex']}\npublic key: {body['public_key_hex']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "check", "today", "next", "arm", "params", "random", "round", "proof", "submit", "verify"])
    ap.add_argument("curve", nargs="?")
    ap.add_argument("pubkey", nargs="*")
    ap.add_argument("--round", type=int)
    ap.add_argument("--key", help="file holding the private key (as written by rho)")
    ap.add_argument("--handle")
    ap.add_argument("--sig")
    ap.add_argument("--keyfile", help="arm: where to write the new key (\"qx qy\") for the waiting solver")
    ap.add_argument("--answer", help="arm: the file the solver writes the private key to")
    ap.add_argument("--pid", type=int, help="arm: the solver's process id (stop waiting if it exits)")
    ap.add_argument("--submit", action="store_true", help="arm: post the solution to ecdlp.live (default: print it)")
    ap.add_argument("--verify-post", action="store_true", help="arm: post to /api/verify instead (a rehearsal: nothing is recorded)")
    a = ap.parse_intermixed_args()

    if a.cmd == "list":
        for name, c in CURVES.items():
            work = math.sqrt(math.pi * c["n"] / 4)
            print(f"{name:10s} p {c['p'].bit_length():3d} bits, n {c['n'].bit_length():3d} bits, "
                  f"expected work 2^{math.log2(work):.1f} additions, key {1 + c['bytes']} bytes compressed")
        return
    if a.cmd == "check":
        bad = 0
        for name, c in CURVES.items():
            ok = (isprime(c["p"]) and isprime(c["n"]) and on_curve(c, (c["gx"], c["gy"]))
                  and mul(c, c["n"], (c["gx"], c["gy"])) is None)
            print(f"{name:10s} {'OK' if ok else 'BAD'}")
            bad += not ok
        sys.exit(1 if bad else 0)
    if not a.curve:
        sys.exit("give a curve: " + ", ".join(CURVES))
    name = a.curve.lower()
    c = curve(name)

    if a.cmd == "arm":
        if not (a.keyfile and a.answer):
            sys.exit("arm needs --keyfile and --answer")
        arm(name, c, a)
    elif a.cmd == "next":
        rnd, R = wait_for_next_round(a.round)
        print(rnd, encode(c, target_key(c, rnd, R)))
    elif a.cmd == "today":
        rnd = a.round or round_for_day(datetime.datetime.now(datetime.timezone.utc).date())
        Q = target_key(c, rnd, drand_randomness(rnd))
        print(rnd, encode(c, Q))
    elif a.cmd == "params":
        if a.pubkey:
            try:
                qx, qy = parse_pubkey(c, a.pubkey)
            except ValueError as e:
                sys.exit(f"bad public key: {e}")
        else:
            rnd = a.round or round_for_day(datetime.datetime.now(datetime.timezone.utc).date())
            qx, qy = target_key(c, rnd, drand_randomness(rnd))
        for k in ("p", "a", "b", "n", "gx", "gy"):
            print(k, c[k])
        print("qx", qx)
        print("qy", qy)
    elif a.cmd == "random":
        import secrets
        d = secrets.randbelow(c["n"] - 1) + 1
        qx, qy = mul(c, d, (c["gx"], c["gy"]))
        for k in ("p", "a", "b", "n", "gx", "gy"):
            print(k, c[k])
        print("qx", qx)
        print("qy", qy)
        print("k", d)   # the solver reports whether the key it finds matches
    elif a.cmd == "round":
        # the key of which of the last 7 days' rounds (newest first)
        Q = parse_pubkey(c, a.pubkey)
        today = datetime.datetime.now(datetime.timezone.utc).date()
        for back in range(7):
            rnd = round_for_day(today - datetime.timedelta(days=back))
            if round_time(rnd) > datetime.datetime.now(datetime.timezone.utc).timestamp():
                continue
            if target_key(c, rnd, drand_randomness(rnd)) == Q:
                print(rnd); return
        sys.exit("not the target of any of the last 7 days")
    elif a.cmd == "proof":
        if not (a.key and a.handle and a.round):
            sys.exit("proof needs --key, --handle and --round")
        d = int(open(a.key).read().split()[0])
        Q = mul(c, d, (c["gx"], c["gy"]))
        msg = canonical_message(name, a.round, a.handle)
        sig = site_sign(c, d, msg)
        assert site_verify(c, Q, msg, sig)
        body = json.dumps(dict(curve_id=name, round=a.round, handle=a.handle, signature_hex=sig,
                               public_key_hex=encode(c, Q)))
        print(f"message:   {msg}\nsignature: {sig}\npublic key: {encode(c, Q)}\n")
        print("check it (nothing is recorded):")
        print(f"  curl -s -X POST {SITE}/api/verify -H 'content-type: application/json' -d '{body}'")
        print("submit it:")
        print(f"  curl -s -X POST {SITE}/api/submissions -H 'content-type: application/json' -d '{body}'")
    elif a.cmd == "submit":
        if not (a.key and a.handle and a.round):
            sys.exit("submit needs --key, --handle and --round")
        check_handle(a.handle)
        d = int(open(a.key).read().split()[0])
        msg, body = submission(name, c, d, a.round, a.handle)
        print(f"submitting {msg}")
        status, text = post_json("/api/submissions", body)
        print(f"ecdlp.live answered {status}: {text}")
        sys.exit(0 if status in (200, 201, 202) else 1)
    elif a.cmd == "verify":
        if not (a.round and a.handle and a.sig and a.pubkey):
            sys.exit("verify needs --round, --handle, --sig and the public key")
        Q = parse_pubkey(c, a.pubkey)
        ok = site_verify(c, Q, canonical_message(name, a.round, a.handle), a.sig)
        print("VALID" if ok else "INVALID")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
