# Test deployment on strider (2026-10-05, updated 2026-12-02)

A temporary public deployment of `irap_evaluation_server` at https://strider.zemris.fer.hr: the app in a rootless Podman container in tmux, Caddy on the host for HTTPS. Nothing restarts after a reboot.

## Layout on strider

- `~/projects/irap-tools`: the checkout.
- `~/data/irap-eval/server.toml`: the configuration. The data directory `~/data/irap-eval/data` is created at the first start.
- `/mnt/sdb1/datasets/<dataset>`: the dataset directories, named after the datasets, with the images and the metadata. `~/data/datasets` has a symlink of the same name to each. The container mounts `/mnt/sdb1/datasets` itself, since the absolute links do not resolve inside it.
- `/mnt/sdb1/datasets/IRAP_BIH_METADATA`: the original iRAP-BH metadata, kept for `seg_to_res/` (the input of the N-context filter), which `iRAP-BH` does not have.
- `/mnt/sdb1/irap-eval/downloads`: the builds of the [dataset downloads](../../README.md#dataset-downloads), outside `/home/igrubisic` (mode 700), so that Caddy can read them.

## Installation

```bash
cd ~/projects/irap-tools
podman build -t irap-eval-server -f packages/irap_evaluation_server/deployment/Containerfile .
sudo pacman -S --needed caddy
```

## Setup

1. Create `~/data/irap-eval/server.toml` (the paths are those inside the container):

   ```toml
   data_dir = "data"
   host = "0.0.0.0"               # inside the container; published only on the host's 127.0.0.1
   port = 8600
   is_served_over_https = true
   downloads_dir = "/downloads"

   [datasets.iRAP-Vietnam-2026-10-09]   # first: the dataset of pages without one in the link
   dataset_dir = "/datasets/iRAP-Vietnam-2026-10-09"

   [datasets.iRAP-Vietnam-2026-10-09.download]

   [datasets.iRAP-Vietnam-2026-11-26]
   dataset_dir = "/datasets/iRAP-Vietnam-2026-11-26"

   [datasets.iRAP-Vietnam-2026-11-26.download]

   [datasets.iRAP-BH]
   dataset_dir = "/datasets/iRAP-BH"

   [datasets.iRAP-BH.download]
   levels = ["full"]
   ```

2. Create the downloads directory, readable by Caddy but not by other users (the `setfacl` steps are not done yet, 2026-12-02):

   ```bash
   mkdir -p /mnt/sdb1/irap-eval/downloads && chmod 750 /mnt/sdb1/irap-eval /mnt/sdb1/irap-eval/downloads
   sudo setfacl -m u:caddy:x /mnt/sdb1/irap-eval
   sudo setfacl -R -m u:caddy:rX,d:u:caddy:rX /mnt/sdb1/irap-eval/downloads
   ```

3. Configure Caddy (not done yet for the downloads, 2026-12-02: `/etc/caddy/Caddyfile` is the version without them):

   ```bash
   sudo cp /etc/caddy/Caddyfile /etc/caddy/Caddyfile.$(date +%F).backup
   sudo cp ~/projects/irap-tools/packages/irap_evaluation_server/deployment/Caddyfile /etc/caddy/Caddyfile
   sudo sed -i -e 's/eval\.example\.org/strider.zemris.fer.hr/' \
       -e 's#root \* /srv/irap-eval#root * /mnt/sdb1/irap-eval#' /etc/caddy/Caddyfile
   caddy validate --config /etc/caddy/Caddyfile
   ```

## Starting

1. Start the app in tmux (window 0, pane `0:0.0`):

   ```bash
   tmux new -s irap-eval
   podman run --rm -it --init -p 127.0.0.1:8600:8600 \
       -v ~/data/irap-eval:/irap-eval \
       -v /mnt/sdb1/datasets:/datasets:ro \
       -v /mnt/sdb1/irap-eval/downloads:/downloads:ro \
       irap-eval-server /irap-eval/server.toml
   # Ctrl-b d detaches, tmux attach -t irap-eval reattaches, Ctrl-C stops the app
   ```

2. First start only: register the first account (the admin) before Caddy makes the app public, over a tunnel from the local computer, at `http://localhost:8600/register`:

   ```bash
   ssh -L 8600:127.0.0.1:8600 strider.zemris.fer.hr
   ```

3. Start Caddy, or reload it after a change of the Caddyfile:

   ```bash
   sudo systemctl start caddy     # not enabled, so not started after a reboot
   sudo systemctl reload caddy
   journalctl -u caddy -f         # first start: "certificate obtained successfully"
   ```

## Dataset downloads

Build each offered dataset in a one-off container with the downloads mounted writable, while the app runs (about 30 min per 100 GB):

```bash
nohup podman run --rm --init --entrypoint irap-eval-server-build-download \
    -v ~/data/irap-eval:/irap-eval -v /mnt/sdb1/datasets:/datasets:ro \
    -v /mnt/sdb1/irap-eval/downloads:/downloads \
    irap-eval-server /irap-eval/server.toml iRAP-Vietnam-2026-11-26 \
    > ~/build-iRAP-Vietnam-2026-11-26.log 2>&1 < /dev/null &
```

The app reads the builds when it starts, so restart it after a build. At start, it prints which offered datasets are not served and why, e.g. "It is not built yet.".

## Update and shutdown

- Update: tag the running image for a rollback, `git pull`, rebuild the image, stop the app with Ctrl-C and run `podman run` again:

  ```bash
  podman tag irap-eval-server:latest irap-eval-server:$(git rev-parse --short HEAD)
  git pull && podman build -t irap-eval-server -f packages/irap_evaluation_server/deployment/Containerfile .
  ```

  A new version may migrate the databases. They are backed up next to them first, and the score cache may be created again, which rescores all files in a few minutes.
- Shutdown: Ctrl-C in tmux, then `sudo systemctl stop caddy`.
