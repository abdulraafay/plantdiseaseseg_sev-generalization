# PlantSeg inspection app

A local viewer for the thesis results: original image, ground-truth mask,
prediction, and (for a single model) a truth-vs-prediction panel, with per-image
severity / foreground Dice / foreground IoU and selection-level MAE / R² / mIoU.

## Quick start

```bash
./webapp/serve.sh              # local only -> http://127.0.0.1:5000
./webapp/serve.sh tunnel       # + a public Cloudflare quick-tunnel URL
./webapp/serve.sh tunnel-email # + gated by an email one-time PIN
```

For the email gate, pass the address:

```bash
ALLOWED_EMAIL='supervisor@ljmu.ac.uk' ./webapp/serve.sh tunnel-email
```

`tunnel` has **no** email gate — anyone with the URL reaches the app's login
screen, so the app password is the only thing protecting it. `tunnel-email`
adds a Cloudflare one-time-PIN step in front, so only the addresses you list can
even load the login page.

Requires `cloudflared` for the tunnel modes: `brew install cloudflared`.

## Secrets

`webapp/.env` (gitignored, mode 600) holds two values:

| variable | what it is |
|---|---|
| `INSPECT_PASSWORD` | the password a viewer types on the login screen |
| `INSPECT_SECRET` | signs the session cookie — keep it fixed and private |

`INSPECT_SECRET` is the key Flask uses to sign the "signed in" cookie. Anyone who
knows it can forge a logged-in cookie and skip the password, so treat it as a
second password. Changing it invalidates every existing session (everyone is
signed out); leaving it unset makes the app generate a random one at startup,
which is safe but logs you out on every restart.

Generate a fresh one with `openssl rand -hex 32`.

Real environment variables win over the file, so a one-off override works:

```bash
INSPECT_PASSWORD='something-else' ./webapp/serve.sh
```

## Modes

| mode | run | crops |
|---|---|---|
| in-domain | `E2_dlv3r50_std` (DeepLabV3+/R50) | all 23 |
| LOCO | `E6_cnxtb_loco-*` (ConvNeXt-B) | 9 of 14 |
| LDO | `E8_dlv3r50_ldo-*` (DeepLabV3+/R50) | 58 folds |
| All at once | in-domain + LOCO + LDO side by side | — |

The 14-crop LOCO arm (E5, DeepLabV3+) has no checkpoints, so LOCO is served by
E6 on its 9 crops; the other crops show a note in the LOCO column.

## Notes

- Predictions are computed on demand and cached under `webapp/cache/`
  (gitignored). Inference uses the Apple GPU (`mps`) when available.
- The app runs threaded, but model inference is serialised by a lock — the Apple
  GPU backend is not safe to drive from several threads at once.
- Class-aware mIoU is reported in-domain only. Under crop or disease shift the
  held-out class has ground truth but can never be predicted, so it would score
  zero by construction; the class-agnostic foreground metrics carry those
  comparisons.
