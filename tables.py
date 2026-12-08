#!/usr/bin/env python3
"""Upload and download precompute tables as GitHub release assets.

    python3 tables.py upload   <curve> <table.bin>
    python3 tables.py download <curve> <table.bin> [tag]
    python3 tables.py list     [curve]

One release per snapshot, tagged <curve>-<UTC time>. Assets: the table in parts of up to
1.9 GB (GitHub's limit is 2 GB per asset), its .sessions file, and manifest.json (sizes and
SHA-256 of every part), which is uploaded last: a release without it is incomplete and ignored.
Downloads resume: parts already present and intact are kept.

Repository: RHO_TABLES_REPO (default RegulusArms/curves-tables). Token: GH_TOKEN or GITHUB_TOKEN,
else the one `gh auth token` gives. A private repository needs a token with the repo scope.
"""
import hashlib, json, os, subprocess, sys, time, urllib.error, urllib.request

REPO = os.environ.get("RHO_TABLES_REPO", "RegulusArms/curves-tables")
API = "https://api.github.com"
PART = int(os.environ.get("RHO_TABLES_PART_MB", 1900)) * 2 ** 20   # the env setting is for testing
HDR, REC = 128, 32   # rho.cu: TabHeader, TabRec


def token():
    t = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if t:
        return t
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sys.exit("no GitHub token: set GH_TOKEN=<token with repo scope> (or log in with `gh auth login`)")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def request(method, url, data=None, headers=None, accept="application/vnd.github+json", follow=True):
    h = {"Authorization": f"Bearer {token()}", "Accept": accept, "User-Agent": "curves-tables",
         "X-GitHub-Api-Version": "2022-11-28"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    opener = urllib.request.build_opener() if follow else urllib.request.build_opener(NoRedirect)
    try:
        return opener.open(req, timeout=600)
    except urllib.error.HTTPError as e:
        if not follow and e.code in (301, 302, 303, 307, 308):
            return e   # caller reads Location
        sys.exit(f"GitHub {method} {url.split('?')[0]}: {e.code} {e.read().decode(errors='replace')[:300]}")


def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with request(method, API + path, data, {"Content-Type": "application/json"} if data else None) as r:
        return json.load(r)


def asset_stream(asset_id):
    """The asset's bytes: GitHub redirects to a signed URL that must be fetched without our token."""
    r = request("GET", f"{API}/repos/{REPO}/releases/assets/{asset_id}", accept="application/octet-stream", follow=False)
    loc = r.headers.get("Location")
    if not loc:
        return r
    return urllib.request.urlopen(urllib.request.Request(loc, headers={"User-Agent": "curves-tables"}), timeout=600)


class Range:
    """File-like view of bytes [off, off+n) of a file, for streaming an upload."""
    def __init__(self, path, off, n):
        self.f = open(path, "rb"); self.f.seek(off); self.left = n; self.sent = 0; self.n = n; self.t0 = time.time()

    def read(self, size=-1):
        size = self.left if size < 0 else min(size, self.left)
        b = self.f.read(size)
        self.left -= len(b); self.sent += len(b)
        if self.sent % (64 << 20) < len(b) or not self.left:
            rate = self.sent / max(time.time() - self.t0, 1e-3) / 1e6
            print(f"\r    {self.sent / 1e9:.2f} / {self.n / 1e9:.2f} GB, {rate:.0f} MB/s ", end="", flush=True)
        return b


def sha256_range(path, off, n):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(off)
        while n:
            b = f.read(min(n, 8 << 20))
            if not b:
                break
            h.update(b); n -= len(b)
    return h.hexdigest()


def table_info(path):
    with open(path, "rb") as f:
        h = f.read(HDR)
    if h[:8] != b"ECTAB01\0":
        sys.exit(f"{path} is not a precompute table")
    size = os.path.getsize(path)
    return size, (size - HDR) // REC, int.from_bytes(h[120:124], "little")


def releases(curve=None):
    out, page = [], 1
    while True:
        rs = api("GET", f"/repos/{REPO}/releases?per_page=100&page={page}")
        out += rs
        if len(rs) < 100:
            break
        page += 1
    done = []
    for r in out:
        names = {a["name"]: a for a in r["assets"]}
        if "manifest.json" not in names or (curve and not r["tag_name"].startswith(curve + "-")):
            continue
        done.append(r)
    return sorted(done, key=lambda r: r["created_at"], reverse=True)


def upload(curve, path):
    size, entries, dp = table_info(path)
    sess = path + ".sessions"
    if not os.path.exists(sess):
        sys.exit(f"{sess} is missing: the table cannot be used without it")
    size = HDR + entries * REC   # whole records only (a build may have stopped mid-record)
    tag = f"{curve}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    parts = []
    for i, off in enumerate(range(0, size, PART)):
        n = min(PART, size - off)
        print(f"checksum part {i + 1}/{(size + PART - 1) // PART}", end="\r", flush=True)
        parts.append(dict(name=f"{curve}.bin.part{i:03d}", offset=off, size=n, sha256=sha256_range(path, off, n)))
    print()
    manifest = dict(curve=curve, entries=entries, dp=dp, size=size, parts=parts,
                    sessions=dict(name=f"{curve}.bin.sessions", size=os.path.getsize(sess),
                                  sha256=sha256_range(sess, 0, os.path.getsize(sess))))
    rel = api("POST", f"/repos/{REPO}/releases", dict(
        tag_name=tag, name=f"{curve}: {entries:.4g} entries, DP bits {dp}",
        body=f"{curve} precompute table: {entries} entries, DP bits {dp}, {size / 1e9:.2f} GB in {len(parts)} part(s)."))
    up = rel["upload_url"].split("{")[0]

    def put(name, path_, off, n):
        print(f"  {name}")
        with request("POST", f"{up}?name={name}", Range(path_, off, n),
                     {"Content-Type": "application/octet-stream", "Content-Length": str(n)}) as r:
            r.read()
        print()

    for p in parts:
        put(p["name"], path, p["offset"], p["size"])
    put(manifest["sessions"]["name"], sess, 0, manifest["sessions"]["size"])
    mpath = path + ".manifest.json"
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    put("manifest.json", mpath, 0, os.path.getsize(mpath))
    os.remove(mpath)
    print(f"uploaded {curve} table ({entries:.4g} entries, {size / 1e9:.2f} GB) as release {tag} of {REPO}")


def fetch(asset, dest, mode="wb", expect=None):
    h = hashlib.sha256()
    t0, got = time.time(), 0
    with asset_stream(asset["id"]) as r, open(dest, mode) as f:
        while True:
            b = r.read(8 << 20)
            if not b:
                break
            f.write(b); h.update(b); got += len(b)
            print(f"\r    {got / 1e9:.2f} / {asset['size'] / 1e9:.2f} GB, {got / max(time.time() - t0, 1e-3) / 1e6:.0f} MB/s ",
                  end="", flush=True)
    print()
    if expect and h.hexdigest() != expect:
        sys.exit(f"{asset['name']}: checksum mismatch; run the download again")
    return h.hexdigest()


def download(curve, path, tag=None):
    if os.path.exists(path):
        sys.exit(f"{path} exists; move it away first (a download replaces the whole table)")
    rs = releases(curve)
    if tag:
        rs = [r for r in rs if r["tag_name"] == tag]
    if not rs:
        sys.exit(f"no {curve} table in {REPO}" + (f" with tag {tag}" if tag else ""))
    rel = rs[0]
    assets = {a["name"]: a for a in rel["assets"]}
    tmpm = path + ".manifest.download"
    fetch(assets["manifest.json"], tmpm)
    m = json.load(open(tmpm)); os.remove(tmpm)
    print(f"{rel['tag_name']}: {m['entries']:.4g} entries, DP bits {m['dp']}, {m['size'] / 1e9:.2f} GB")
    part_path = path + ".download"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    # keep the parts already downloaded intact; drop anything after the first bad or partial one
    keep = 0
    for p in m["parts"]:
        if have >= p["offset"] + p["size"] and sha256_range(part_path, p["offset"], p["size"]) == p["sha256"]:
            keep = p["offset"] + p["size"]
        else:
            break
    with open(part_path, "ab") as f:
        f.truncate(keep)
    for p in m["parts"]:
        if p["offset"] + p["size"] <= keep:
            continue
        print(f"  {p['name']}")
        fetch(assets[p["name"]], part_path, "ab", p["sha256"])
    s = m["sessions"]
    print(f"  {s['name']}")
    fetch(assets[s["name"]], path + ".sessions", "wb", s["sha256"])
    os.replace(part_path, path)
    print(f"saved {path} ({m['entries']:.4g} entries)")


def main():
    a = sys.argv[1:]
    if not a or a[0] not in ("upload", "download", "list"):
        sys.exit(__doc__)
    if a[0] == "list":
        for r in releases(a[1] if len(a) > 1 else None):
            size = sum(x["size"] for x in r["assets"])
            print(f"{r['tag_name']:32s} {r['name']}  ({size / 1e9:.2f} GB)")
    elif a[0] == "upload" and len(a) == 3:
        upload(a[1], a[2])
    elif a[0] == "download" and len(a) in (3, 4):
        download(a[1], a[2], a[3] if len(a) == 4 else None)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
