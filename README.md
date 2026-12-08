# curves: Pollard rho for the ecdlp.live challenge curves on NVIDIA GPUs

Recovers the private key k from a public key Q = k·G on the [ecdlp.live](https://ecdlp.live)
challenge curves. It uses parallel Pollard rho with distinguished points and the negation map, the
same method used to solve the Certicom ECCp-109 challenge in 2002. Once a key is found,
`run.sh proof` makes the site's submission signature.

ecdlp.live derives a new target key for every curve each day at 00:00 UTC from the drand
randomness (RFC 9380 hash-to-curve). `curves.py` does the same derivation locally, so a run
can start the moment the day's randomness is out.

| Curve | Prime | Expected work (point additions) | Supported |
|---|---|---|---|
| `ecdlp-36` | 36 bits | 2^17.8 | yes |
| `ecdlp-52` | 52 bits | 2^25.8 | yes |
| `ecdlp-64` | 64 bits | 2^31.8 | yes |
| `ecdlp-80` | 80 bits | 2^39.8 | yes |
| `ecdlp-96` | 96 bits | 2^47.8 | yes |
| `eccp-109` | 109 bits | 2^54.2 ≈ 2.1·10^16 | yes |
| `secp112r1` | 112 bits | 2^55.7 | not yet (needs the >110-bit solver) |
| `curve125` | 125 bits | 2^61.3 | not yet |
| `eccp-131` | 131 bits | 2^64.9 | not yet |

The curve parameters come from the site's source (`crates/ecdlp-core`);
`python3 curves.py check` re-verifies them.

Rho is random, so a real run can be shorter or longer than the expected work:

| Chance of having the key | After this fraction of the expected work |
|---|---|
| 25% | 0.61× |
| 50% | 0.94× |
| 75% | 1.33× |
| 90% | 1.71× |
| 99% | 2.42× |

## Quick start (any Linux machine with an NVIDIA GPU)

```bash
./run.sh setup                       # detect GPUs, get a CUDA compiler, build, self-test
./run.sh list                        # the curves and today's target keys
./run.sh bench                       # speed and expected solve time
./run.sh ecdlp-80                    # solve today's ecdlp-80 key (Ctrl-C and re-run to resume)
./run.sh ecdlp-64 random             # practice: solve a random key and check the answer
RHO_HANDLE=Regulus RHO_SUBMIT=1 ./run.sh ecdlp-80 next
                                     # build and tune now, wait for 00:00 UTC, solve the new key, post it
./run.sh proof <handle> ecdlp-80     # once solved: the ecdlp.live submission signature
./run.sh -i                          # interactive menu for everything here and below
./run.sh setup-env                   # walk through your settings and save them to .env
```

**Settings in `.env`.** Your handle, whether to submit, the GPUs to use, where tables go and the
GitHub token can live in `.env`, so you don't have to type them each time. `./run.sh setup-env`
(or `s` in the menu) asks for each one and saves it; the menu also runs it the first time if
there's no `.env`. You can instead copy `.env-template` to `.env` and edit it. `.env` is in
`.gitignore` and saved with permissions 600; a variable given on the command line wins over it, e.g.
`RHO_SUBMIT=verify ./run.sh ecdlp-52 next ram` for a rehearsal.

- **Another key:** `./run.sh <curve> <pubkey>`. A bare `./run.sh <pubkey>` means ECCp-109. The
  public key can be written as `X Y`, `X,Y` (decimal or 0x hex), or SEC1 hex (`04XXYY`, or
  compressed `02XX`/`03XX`).
- **Proof right away:** with `RHO_HANDLE=<handle>`, the submission is printed the moment the
  key is found.
- **Starting at midnight:** `./run.sh <curve> next` builds and tunes first (on a random key of
  that curve), then waits for the first drand round of the next UTC day, derives the new key
  and starts solving at once. Start it any time before 00:00 UTC, inside `tmux`.
- **Posting automatically:** with `RHO_HANDLE=<handle> RHO_SUBMIT=1`, the result is signed and
  posted to `https://ecdlp.live/api/submissions` as soon as the key is found. The site's answer
  is saved in `runs/<qx>/submission.log`. Curve125 and ECCp-131 answers come back as "pending
  validation" (checked offline by the site).
- **Submitting by hand:** `proof` prints the signature and two `curl` commands, one to check it with
  the site's `/api/verify` (nothing is recorded) and one to submit it. It never sends anything
  itself. The signed message is `ecdlp.live|v1|<curve>|<round>|<handle>`. The handle is 1-15
  letters, digits or `_`.
- **Any message:** `./run.sh sign "message" [<curve>] [pubkey]` and `./run.sh verify "message"
  R S [<curve>] [pubkey]` make and check a plain ECDSA signature. `verify` needs only the public
  key, so anyone can check it.

Progress for each key is kept under `runs/<qx>/`:

| File | Contents |
|---|---|
| `params.txt` | the curve and the public key |
| `curve`, `round` | the curve name and, for a daily target, its drand round |
| `dps.bin` | distinguished points (DPs) |
| `rho.log` | log |
| `imports/` | DP files from other machines |
| `dps.bin.key` | the private key, once found |

`runs/` is in `.gitignore`.

## Precompute tables (the fast way to do the daily keys)

The curves stay the same every day; only the key changes. Walks that start at a known multiple of
G and end at a DP give a **table** of points whose logs are known. A walk from today's key that
lands on one of those paths reaches the same DP, which gives the key. This is the precomputed-rho
method of Bernstein and Lange, and it is how a daily ECDLP-96 is solved in seconds. The tables
are used like this:

```bash
./run.sh ecdlp-96 table build              # build or extend tables/ecdlp-96.bin; Ctrl-C stops, rerun continues
./run.sh ecdlp-96 table build 1e9          # ... stopping at 1e9 entries
./run.sh ecdlp-96 table info               # its size and what a solve costs with it
./run.sh ecdlp-96 table solve random       # practice: solve a random key with it
./run.sh ecdlp-96 table solve <pubkey>     # any key on the curve (none given: today's key)
./run.sh ecdlp-96 table test 50            # 50 random keys in a row; the table is loaded once
                                           # (and each solved key's DPs then help the next keys)
RHO_HANDLE=Regulus RHO_SUBMIT=1 ./run.sh ecdlp-96 next table
                                           # load the saved table, extend it until 00:00 UTC, solve, post
RHO_HANDLE=Regulus RHO_SUBMIT=1 ./run.sh ecdlp-96 next ram
                                           # no saved table: build one in RAM until 00:00 UTC, solve, post
```

How the midnight modes work:
- **The solver is already running when the key arrives.** It has the GPUs set up and the table in
  RAM, and has been adding to the table. `curves.py arm` fetches the drand round, computes the key
  and hands it to the solver in a file. The solver restarts its walks on the key in the same process.
- **The answer is signed and posted the moment it is written,** with no second program to start.
- **The rehearsal in this repo:** on one RTX 3090 with an ECDLP-64 table built in RAM for 40 s,
  the key was solved 0.19 s after it was handed over.
- **The result is filed like any other key,** under `runs/<qx>/`.

The table on disk, and what to know about it:
- **Format:** each entry is 32 bytes in `tables/<curve>.bin`, saved as it is built. The
  `.sessions` file next to it is needed too, so copy both.
- **A table is tied to its curve, the program's step table and its DP rule.** A table built by an
  older version of `rho` is refused.
- **To put tables elsewhere,** for example on a big volume: `RHO_TABLES_DIR=/workspace/tables` (all curves) or `RHO_TABLE=/workspace/ecdlp-96.bin` (one file).
- **RAM:** the index takes 8 bytes per entry. A `next ram` table also keeps its entries in RAM,
  at 40 bytes per entry in all.
- **Default size:** without a limit, a table may grow to what fits in 70% of RAM and, for a file,
  in 90% of the free disk.
- **The DP rule is chosen when a table is created,** to give the fastest solve for that size
  (`next ram`: for the time left until midnight).
- **Trade-off:** solve work ≈ (n/2) / (entries × 2^dp) + walks × 2^dp, so a bigger table gives
  a faster solve. The solver prints this estimate as the table grows ("a solve now: ...").

**Small curves solve on the CPU.** A table solve on ECDLP-36 or ECDLP-52 runs on CPU threads, one
or a few walks each, instead of on the GPUs. Each walk then reaches its DP in milliseconds, where
a GPU's ~10^6 walks each take a large share of a second.

Measured on this repo's 32-thread machine:

| Curve | GPU (RTX 3090) | CPU (32 threads) |
|---|---|---|
| ECDLP-36 | 184 ms | 0.5 ms |
| ECDLP-52 | 100 ms | 9–14 ms |

For ECDLP-64 the GPU is still faster here (0.27 s against 2.1 s). `RHO_CPU=1` or `RHO_CPU=0`
forces the choice, and `RHO_ARGS="--cpu N"` sets the thread count. In the midnight modes the
GPUs precompute until the key arrives and then the CPU solves.

**Sharing tables through GitHub:** they are kept as release assets in the private repo
`RegulusArms/curves-tables`, in parts of up to 1.9 GB (GitHub allows 2 GB per asset), each with
a SHA-256 checksum.

```bash
./run.sh ecdlp-96 table upload      # snapshot tables/ecdlp-96.bin (stop any build using it first)
./run.sh ecdlp-96 table remote      # the uploads for this curve
./run.sh ecdlp-96 table download    # newest upload -> tables/ecdlp-96.bin (resumes if interrupted)
./run.sh ecdlp-96 table download ecdlp-96-20261208-191515   # a particular one
```

- **Token:** a pod needs a GitHub token to download from the private repo:
  `export GH_TOKEN=<token with the repo scope>`. Where `gh` is logged in, its token is used.
- **Uploading from a pod:** usually faster than from home, because the pod's connection is faster.
- **Upload size:** releases suit tables up to tens of GB. For hundreds of GB, a RunPod network
  volume (no download at all) or object storage is a better home.

Rough sizes for ECDLP-96 on 16 × RTX 5090 (estimates, not yet measured):

| Entries | Disk | RAM | Precompute | Solve (compute) |
|---|---|---|---|---|
| 1e9 | 32 GB | 8 GB | ~4 h | ~2 min |
| 1e10 | 320 GB | 80 GB | ~12–16 h | ~35 s |

Fewer, faster walks make table solves faster, because every walk must reach a DP. The
auto-tuner still optimises for a plain solve, so try `RHO_ARGS="--k 16 --bps 1"`.

## Running on RunPod

### 1. Create the pod
- **Template:** any RunPod PyTorch / CUDA template. run.sh uses the `nvcc` that comes with
  it when it can build for your GPU. Otherwise it installs a matching compiler (conda, or
  pip wheels) in about 3 minutes.
- **GPUs:** any NVIDIA GPU works. Every GPU in the pod is used automatically.
- **SSH:** you need the **"SSH over exposed TCP"** command, in the form
  `ssh root@<IP> -p <PORT>`. The `ssh.runpod.io` proxy only gives an interactive shell, so
  `pull` cannot use it.

### 2. Get the project onto the pod
The project lives at `/curves` on the pod. `/workspace/curves` also works; `pull` finds
either, and still finds the old `/ECCp-109` locations.

```bash
ssh root@<IP> -p <PORT>
git clone https://github.com/RegulusArms/curves.git /curves     # first time
cd /curves && git pull                                        # later, to update
```

If the repository is private, the pod needs access: use a GitHub token or a deploy key.
Without git, copy the files from your own machine instead:
`scp -P <PORT> Makefile run.sh rho.cu curves.py ecdsa.py root@<IP>:/curves/`

### 3. Start the solver on the pod
Run it inside `tmux`, so it keeps going when your SSH session closes:

```bash
ssh root@<IP> -p <PORT>
apt-get install -y tmux >/dev/null 2>&1; tmux new -s rho        # reattach later: tmux attach -t rho
cd /curves
./run.sh bench 15                                               # optional: check speed
RHO_ARGS="--dp 25" ./run.sh eccp-109
```

Detach from tmux with `Ctrl-B` then `D`. The solver prints its speed, the DP count and the
ETA every 5 seconds.

**The target changes at 00:00 UTC.** `./run.sh <curve>` with no key always means *today's*
key. To keep working on a key after midnight, or on several machines that must agree, pass
the key itself: `./run.sh eccp-109 0208ef779156071f71cf7939b6ff12`.

**Every machine working on the same key must use the same `--dp`.** Two walks that meet are
only detected if both use the same DP rule. This project uses `--dp 25` for ECCp-109. On your
own machine run.sh copies the dp from the files in `imports/` automatically. A resumed run keeps
the dp of its existing `dps.bin`.

### 4. Copy the pod's progress to your own machine
Run this on your machine, in its own terminal, and leave it running:

```bash
./run.sh pull "ssh -p <PORT> root@<IP>" eccp-109 <pubkey>
```

Every 30 seconds it:
- appends the pod's new DPs to `runs/<qx>/imports/remote-<IP>-<PORT>.bin`. Only whole records
  are copied, and an interrupted copy resumes;
- checks whether the pod has found the key. If it has, the pull saves the key locally,
  prints it and stops.

If your own solver is running, it reads `imports/` every 30 seconds and looks for
collisions across all machines. That includes files from pulls started after the solver.
Your machine then finds the key itself, even when the colliding DPs came from two different
clusters. Each cluster checks only its own DPs, so this local solver is the only place where
a collision *between* clusters is found: keep it running while you pull from several.

**Several clusters:** run one pull per cluster, each in its own terminal. Each gets its own
file, named by address and port. If a pull finds a different run at an address it has used
before, for example a new pod behind the same IP and port, it starts a new file instead of
mixing the two. All clusters must use the same `--dp`; the solver warns if an imported file
does not.

Set `PULL_EVERY=60` (seconds) for a slower pull.

The pull also serves as a **backup**: stopping a RunPod pod wipes its container disk, but
the DPs already on your machine still count.

### 5. Updating the program on a running pod
1. Run `git pull` in `/curves` on the pod.
2. Ctrl-C the solver.
3. Re-run the same command, with the key itself if midnight UTC has passed. It rebuilds and
   resumes from `dps.bin`.

New builds stay compatible with old DP files whenever the walk is unchanged. If it ever
changes, the program refuses the old file instead of mixing them.

Each restart discards the walks that have not reached a DP yet, about walks × 2^dp
iterations. That is a few hours of GPU time on a big GPU, so avoid frequent restarts.

## Options

| Setting | Effect |
|---|---|
| `RHO_ARGS="--dp N"` | DP bits (0 = automatic). Must match across machines. |
| `RHO_ARGS="--k 16\|24\|32\|48\|64\|128\|256"` | walks per GPU thread. `run.sh` picks it by auto-tuning (below); `./rho` alone defaults to 128. Fewer walks cut the wait between the collision and its detection. |
| *(auto-tuning)* | Before solving, `run.sh` benches `--k` 16, 24, 32, 48, 64, 128 and 256, then `--bps` 1/2/4 (~1 min), and keeps the setting with the lowest expected time including the detection delay. The result is cached per GPU set, build, curve and dp in `.tune-cache`, so running the same curve again (any key) reuses it. `./run.sh tune` re-measures, `RHO_RETUNE=1` forces it, `RHO_TUNE=0` turns it off, and passing `--k`/`--bps`/`--blocks` in `RHO_ARGS` skips it. `RHO_TUNE_SECS` sets the length of each bench (default 6). |
| `RHO_ARGS="--bps N"` | thread blocks per SM (default 2) |
| `RHO_ARGS="--index-gb N"` | RAM for the DP index (default: enough for 3× the expected DPs, at most 60% of RAM). See "Disk and RAM" below. |
| `RHO_ARGS="--gpus 0,1"` | which GPUs to use (default: all) |
| `RHO_TABLE=/path/file.bin` | where the saved precompute table is (default `tables/<curve>.bin`) |
| `RHO_TABLES_DIR=/path` | folder for all saved tables (default `tables`) |
| `RHO_TOOLCHAIN=system\|conda\|pip` | force how the CUDA compiler is obtained |
| `NVCC_PATH=/path/to/nvcc` | use this compiler |
| `REMOTE_DIR=/path` | project location on the remote machine, for `pull` |
| `PULL_EVERY=N` | seconds between pulls (default 30) |

**Correctness check for a new machine or overclock (30 s):**
```bash
./rho --params runs/<qx>/params.txt --bench 30 --dp 16 --verify-dps 300
```
It must end with `Verified 300 DPs by CPU replay`.

## Disk and RAM

Every DP is kept on disk as a 48-byte record, in `dps.bin` and in the files under `imports/`.
The total depends only on the total work and the dp, not on how many machines did the work:

| dp | Disk at the expected work | Disk at 2.42× (99% of runs) | RAM for the index (default) |
|---|---|---|---|
| 24 | ~60 GB | ~146 GB | ~36 GB |
| 25 | ~30 GB | ~73 GB | ~18 GB |
| 26 | ~15 GB | ~37 GB | ~9 GB |

RAM holds only an index of 8 bytes per DP. It is allocated once at startup, sized for 3× the
expected number of DPs (99.8% of runs) and capped at 60% of RAM. If it fills anyway, it is
rebuilt 1.5× larger by re-reading the DP files, without holding two copies in memory.
The machine that merges the other machines' DPs needs this disk and RAM for the whole run's DPs.

When the 48-byte records also fit in RAM (with 20% to spare), the run keeps its own records
in RAM as well. If the disk then fills, the run prints a warning and carries on from RAM. The
file stops growing but stays clean, so a later resume or `pull` sees only the part already
written. RunPod's container disk is small (often 20–50 GB), and a short run on 16 GPUs at a
low dp can outgrow it: ECDLP-96 at dp 18 writes about 46 GB on average. The run prints the
free space at startup if it may not be enough.

## Benchmarks: RTX 3090

Setup:
- RTX 3090 (sm_86, 82 SMs, 24 GB), driver 615.71, CUDA 13.
- ECCp-109, target key `0208ef779156071f71cf7939b6ff12`, short `--bench` runs (7-15 s).
- Rates vary ~5% run to run with GPU temperature; figures below are typical steady state.
- One iteration is one point addition. With the negation map each iteration is worth √2
  plain rho steps.

| Build | K | Iterations/s | Expected solve time |
|---|---|---|---|
| Start of tuning (fused batched inversion, PTX multiply) | 64 | 5.45·10^9 | 44.7 days |
| + skip final reductions where the result only feeds another multiply | 64 | 5.55·10^9 | 43.9 days |
| same | 128 | 5.64·10^9 | 43.2 days |
| same | 256 | 5.84·10^9 | 41.7 days |
| + packed walk state (28 B/walk), trimmed multiply | 64 | 6.34·10^9 | — |
| same | 256 | 6.26·10^9 | — |
| same | 128 | 7.0–7.2·10^9 | ~34 days |
| same, +600 MHz effective memory-clock overclock | 128 | **up to 7.8·10^9** | **~31 days** |
| + Bernstein–Yang (safegcd) inversion, about 2.5× cheaper than Fermat | 16 | 5.7·10^9 (was 4.2·10^9) | — |
| same | 64 | 7.0·10^9 (was 6.2–6.9·10^9) | — |
| same | 128 | 7.1·10^9 | ~34 days |
| same, cool GPU (auto-tuner at the start of a real run) | **256** | **8.2·10^9** | **~30 days** |

The 3090 is limited mostly by integer arithmetic and its 420 W power cap. An experiment that
removed all walk-state memory traffic gained only 4% at K=16 and 11% at K=64, so overclocking
the memory helps only a little. For B300, RTX 5090 and RTX PRO 6000 results, see below.

Estimate for any GPU or cluster: expected time ≈ 2.1·10^16 / (total iterations/s). Add the
detection delay: about 2^dp × (walks / iterations/s) seconds, where the solver prints its
walk count at startup.

## Benchmarks: RTX 5090 (sm_120, 170 SMs), CUDA 13.4

Auto-tuner output, 6 s per setting, current build (Bernstein–Yang inversion):

| K | Iterations/s | Walks |
|---|---|---|
| 16 | 1.78·10^10 | 1.4 M |
| **32** | **1.87·10^10** (1.82·10^10 sustained) | 2.8 M |
| 64 | 1.61·10^10 | 5.6 M |
| 128 | 1.53·10^10 | 11.1 M |
| 256 | 1.46·10^10 | 22.3 M |

Blocks per SM made little difference (1.79·10^10 at both `--bps 1` and `--bps 4`, at K=32). Unlike the 3090 and
B300, the 5090 is fastest at small K. Alone it needs ~13.4 days on average. K=24 and K=48 were added after this
run and have not been measured on a 5090 yet.

16 × RTX 5090 in one pod (auto-tuned to K=32, dp 24 automatic): **2.92·10^11 iterations/s** sustained, i.e.
1.82·10^10 per GPU, the same as one GPU alone.

RTX PRO 6000 Blackwell Workstation (sm_120, 188 SMs), same build: K=16 1.83·10^10, **K=32 1.93·10^10**
(1.84·10^10 sustained), K=64 1.64·10^10, K=128 1.54·10^10, K=256 1.46·10^10. That is only ~1% more than the
5090 despite 10% more SMs. For comparison, the ecdlp.live solver that broke this key on 2026-12-08 reported
3.06·10^10 per GPU on this card.

## Benchmarks: B300 SXM6 (sm_103, 148 SMs)

2 × B300, CUDA 13.2, older build (Fermat inversion):

| K | Iterations/s (both GPUs) | Walks | Expected work | + detection delay at dp 25 | Expected total |
|---|---|---|---|---|---|
| 64 | 2.395·10^10 | 9.7 M | 10.2 days | 0.16 days | 10.4 days |
| 128 | 2.865·10^10 | 19.4 M | 8.5 days | 0.26 days | 8.8 days |
| **256** | **3.213·10^10** | 38.8 M | 7.6 days | 0.47 days | **8.1 days** |

One B300 SXM6 on the current build (Bernstein–Yang inversion), auto-tuner, 6 s per setting:

| K | 16 | 24 | 32 | 48 | 64 | 128 | **256** |
|---|---|---|---|---|---|---|---|
| Iterations/s (·10^10) | 1.09 | 1.20 | 1.28 | 1.38 | 1.45 | 1.61 | **1.74** |

That is +8% at K=256 and +12% at K=128 over the older build in the table above. Unlike the 5090, the B300 is
fastest at large K: its HBM keeps up with the larger working set.

On the current build, 2 × B300 at K=256 would need ~7.0 days of search plus ~0.4 days of detection delay,
about 7.5 days. The auto-tuner picks K=256 by itself, so the command is just:

```bash
RHO_ARGS="--dp 25" ./run.sh eccp-109
```

**Detection delay:** a collision is noticed only when both colliding walks reach their next
DP. Each walk needs about 2^dp of its own steps for that, so the delay is about
2^dp × walks per GPU / iterations/s per GPU. A larger K or a larger dp makes it longer.
More GPUs do not lengthen it in hours, but they shorten the search, so the delay becomes a
larger share of the total. Pick K by the lowest *total*, not the highest speed:
total ≈ (2.1·10^16 + walks × 2^dp) / (iterations/s). The auto-tuner does this for one
machine. The solver prints its walk count at startup.

Always pass `--dp 25` explicitly. Without it, the solver picks dp from the walk count (24 on
16 × 5090, 25–29 on single GPUs), and a run must use the same dp as the other machines.

## Time to break one key, every curve

Average time for a plain Pollard rho solve (no precompute table), from the measured speeds:
RTX 3090 8.2·10^9 it/s, RTX 5090 1.82·10^10, B300 3.21·10^10. Time = expected work / speed.

| Curve | Expected work | RTX 3090 | RTX 5090 | B300 | 16 × RTX 3090 | 16 × RTX 5090 | 16 × B300 | 46,000 × B300 (theoretical) |
|---|---|---|---|---|---|---|---|---|
| ecdlp-36 | 2^17.8 | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 1 ms | < 1 ms |
| ecdlp-52 | 2^25.8 | 7 ms | 3 ms | 2 ms | < 1 ms | < 1 ms | < 1 ms | < 1 ms |
| ecdlp-64 | 2^31.8 | 464 ms | 209 ms | 119 ms | 29 ms | 13 ms | 7 ms | < 1 ms |
| ecdlp-80 | 2^39.8 | 119 s | 54 s | 30 s | 7.4 s | 3.3 s | 1.9 s | < 1 ms |
| ecdlp-96 | 2^47.8 | 8.5 h | 3.8 h | 2.2 h | 32 min | 14 min | 8 min | 169 ms |
| eccp-109 | 2^54.2 | 30 days | 13 days | 7.6 days | 45 h | 20 h | 11 h | 14 s |
| secp112r1 | 2^55.7 | 83 days | 38 days | 21 days | 5.2 days | 2.4 days | 32 h | 40 s |
| curve125 | 2^61.3 | 11 years | 5 years | 3 years | 255 days | 115 days | 65 days | 33 min |
| eccp-131 | 2^64.9 | 135 years | 61 years | 34 years | 8 years | 4 years | 2 years | 6.6 h |

- **These are averages.** A run is about as likely to end before the average as after it. About
  1 run in 10 takes more than 1.7× the average, and 1 in 100 more than 2.4×.
- **Not included:**
  - **Startup:** building, tuning and setting up the walks take seconds to minutes. On the small
    curves this is nearly all of the real time.
  - **Detection delay:** every walk has to reach a DP before a collision can be seen.
  - **Precompute tables,** which make the daily keys much faster than this table shows.
- **Speeds were measured on ECCp-109,** whose 109-bit prime fits the current 4-limb arithmetic.
  secp112r1, Curve125 and ECCp-131 need wider arithmetic that isn't built yet. Expect them to run
  slower than shown, perhaps half to two-thirds of the speed.
- **16 GPUs are assumed to scale linearly** from one. The 16 × RTX 5090 run confirmed this for
  that card, at 2.92·10^11 it/s. The 16 × RTX 3090 and 16 × B300 columns are not measured.
- **Last column: a theoretical 65 MW datacenter.** It assumes 46,000 B300s (about 1.4 kW each
  with cooling and networking) at the single-B300 speed, scaling perfectly, for 1.48·10^15 it/s.
  At that scale the detection delay and the merging of 46,000 GPUs' DPs would dominate the
  shorter solves. Even so, ECCp-131 falls in hours.

## Estimates: 16 × RTX 5090 vs 16 × B300

Time to break one ECCp-109 key, for each setup running alone at `--dp 25`. With 16 GPUs
the detection delay is large, so a smaller K wins here even though it runs slower.

| | 16 × RTX 5090, `--k 16` | 16 × B300, `--k 128` |
|---|---|---|
| Speed per GPU | 1.78·10^10 it/s (**measured**) | 1.61·10^10 it/s (**measured** on one B300) |
| Total speed | ~2.8·10^11 it/s | ~2.6·10^11 it/s |
| Detection delay | ~0.7 h | ~5.6 h |
| 25% chance of the key by | ~13 h | ~20 h |
| 50% chance by | ~20 h | ~27 h |
| Average | **~21 h** | **~28 h** |
| 75% chance by | ~28 h | ~36 h |
| 90% chance by | ~36 h | ~45 h |
| 99% chance by | ~50 h | ~61 h |
| GPU-hours (average) | ~340 | ~450 |
| Cost (average) = GPU-hours × hourly price | at $11.71/h for all 16 ($0.73/GPU-h): **~$250** | at $10.71/GPU-h ($171.41/h for 16): **~$4,860** |
| Cost by 50% / 90% / 99% chance | ~$234 / ~$420 / ~$585 | ~$4,630 / ~$7,630 / ~$10,390 |

For 16 × 5090, `--k 32` (1.82·10^10 it/s, 1.4 h delay) averages ~21.5 h, nearly the same.

For 16 × B300, K=128 and K=64 tie on average (~28.3 h). K=128 is faster in the slow cases (by 90%: 45 h against
46 h). K=256 averages ~31.5 h because of its 10 h delay, and K=32 ~30.5 h because it runs slower. The B300 figures
assume 16 GPUs scale linearly from one, which the 16 × 5090 run confirmed for that card (2.92·10^11 it/s, 1.82·10^10
per GPU at K=32).

Caveats:
- 5090 speeds are measured: 1.78·10^10 at K=16 from a 6 s tuner bench, and 1.82·10^10 at
  K=32 sustained on 16 GPUs. K=24 has not been measured on a 5090 and may do slightly better.
- B300 speeds come from one B300 (6 s tuner bench) and assume 16 GPUs scale linearly.
- Cost scales with the run's actual length: a 90% run costs about 1.6–1.7× the average.
- The two setups can be combined: run both at once on the same `--dp` and use `pull` to
  merge the DPs. The time then follows the total speed.
- Prices are RunPod rates seen on 2026-12-08 and change over time. At those rates a key
  costs about 1/20 as much on 5090s as on B300s.
