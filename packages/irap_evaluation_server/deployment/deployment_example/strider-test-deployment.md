# Test deployment on strider (2026-10-05)

A temporary public deployment of `irap_evaluation_server` at https://strider.zemris.fer.hr: the app in a rootless Podman container in tmux, Caddy on the host for HTTPS. Nothing restarts after a reboot.

## Layout on strider

- `~/projects/irap-tools`: the checkout.
- `~/data/irap-eval/server.toml`: the configuration. The data directory `~/data/irap-eval/data` is created at the first start.
- `~/data/datasets/*`: symlinks to `/mnt/sdb1/datasets/*`. The container mounts `/mnt/sdb1/datasets` itself, since the absolute links do not resolve inside it.

## Installation

```bash
cd ~/projects/irap-tools
podman build -t irap-eval-server -f packages/irap_evaluation_server/deployment/Containerfile .
sudo pacman -S --needed caddy
```

## Setup

1. Create `~/data/irap-eval/server.toml` (the paths are those inside the container) and `chmod 700 ~/data/irap-eval`:

   ```toml
   data_dir = "data"
   host = "0.0.0.0"               # inside the container; published only on the host's 127.0.0.1
   port = 8600
   is_served_over_https = true

   [datasets.iRAP-Vietnam-2026-10-09]   # first: the dataset of pages without one in the link
   dataset_dir = "/datasets/iRAP-Vietnam-2026-10-09"

   [datasets.iRAP-Vietnam-2026-11-26]
   dataset_dir = "/datasets/iRAP-Vietnam-2026-11-26"

   [datasets.iRAP-BH]
   dataset_dir = "/datasets/iRAP-BH"
   ```

   The dataset directories in `/mnt/sdb1/datasets` are named after the datasets, with the images and the metadata, and `~/data/datasets` has a symlink of the same name to each.

2. Configure Caddy:

   ```bash
   sudo cp ~/projects/irap-tools/packages/irap_evaluation_server/deployment/Caddyfile /etc/caddy/Caddyfile
   sudo sed -i 's/eval\.example\.org/strider.zemris.fer.hr/' /etc/caddy/Caddyfile
   ```

## Starting

1. Start the app in tmux:

   ```bash
   tmux new -s irap-eval
   podman run --rm -it --init -p 127.0.0.1:8600:8600 \
       -v ~/data/irap-eval:/irap-eval \
       -v /mnt/sdb1/datasets:/datasets:ro \
       irap-eval-server /irap-eval/server.toml
   # Ctrl-b d detaches, tmux attach -t irap-eval reattaches, Ctrl-C stops the app
   ```

2. First start only: register the first account (the admin) before Caddy makes the app public, over a tunnel from the local computer, at `http://localhost:8600/register`:

   ```bash
   ssh -L 8600:127.0.0.1:8600 strider.zemris.fer.hr
   ```

3. Start Caddy:

   ```bash
   sudo systemctl start caddy     # not enabled
   journalctl -u caddy -f         # first start: "certificate obtained successfully"
   ```

## Update and shutdown

- Update: `git pull`, rebuild the image, stop the app with Ctrl-C and run `podman run` again, or run:
```
git pull && \
    podman build -t irap-eval-server -f packages/irap_evaluation_server/deployment/Containerfile . && \
    podman run --rm -it --init -p 127.0.0.1:8600:8600 -v ~/data/irap-eval:/irap-eval -v /mnt/sdb1/datasets:/datasets:ro irap-eval-server /irap-eval/server.toml
```
- Shutdown: Ctrl-C in tmux, then `sudo systemctl stop caddy`.

## Dataset downloads (planned, not set up)

See [../../README.md#dataset-downloads](../../README.md#dataset-downloads). On strider, the downloads go to `/mnt/sdb1/irap-eval/downloads`, next to the datasets, since Caddy cannot enter `/home/igrubisic` (mode 700):

1. Create the directory, readable by Caddy but not by other users:

   ```bash
   mkdir -p -m 750 /mnt/sdb1/irap-eval/downloads && chmod 750 /mnt/sdb1/irap-eval
   sudo setfacl -m u:caddy:x /mnt/sdb1/irap-eval
   sudo setfacl -R -m u:caddy:rX,d:u:caddy:rX /mnt/sdb1/irap-eval/downloads
   ```

2. In `server.toml`, add `downloads_dir = "/downloads"` and a `download` table per offered dataset (`levels = ["full"]` for iRAP-BH). In the Caddyfile, set the `root` of the downloads to `/mnt/sdb1/irap-eval`.

3. Build each dataset in a one-off container with the downloads mounted writable (about 30 min per 100 GB):

   ```bash
   podman run --rm --init --entrypoint irap-eval-server-build-download \
       -v ~/data/irap-eval:/irap-eval -v /mnt/sdb1/datasets:/datasets:ro \
       -v /mnt/sdb1/irap-eval/downloads:/downloads \
       irap-eval-server /irap-eval/server.toml iRAP-Vietnam-2026-11-26
   ```

   iRAP-Vietnam-2026-10-09 has the leftover `.images.deleting-3496`, which the build refuses until it is removed.

4. Start the app with the downloads mounted read-only, `-v /mnt/sdb1/irap-eval/downloads:/downloads:ro`, in addition to the mounts above. The app reads the builds when it starts, so restart it after each build.
