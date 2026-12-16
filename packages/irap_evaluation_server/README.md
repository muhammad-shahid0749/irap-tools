# iRAP evaluation server

A web app that stores model predictions, scores them, and compares, analyses and ensembles them. It is built with [NiceGUI](https://nicegui.io) on [`irap_evaluation`](../irap_evaluation/).

| Page | Path | Content |
|---|---|---|
| Scores | `/scores` (start page) | The methods of a dataset split, ranked by an attribute average or total or by a per-attribute metric, with intervals and differences from a reference method. |
| Models | `/models` | The models of each dataset by method, with their prediction files, a filter, the upload form, the [ensemble](#ensembles) form and the [baselines](#baselines) panel. |
| Model | `/models/<id>` | A model's prediction files, scores and coding-table export, and its actions for writers. |
| Method | `/methods?dataset=<dataset>&method=<method>` | A method's models, the scores of their mean and of each model, its display name and description, and the actions of its models. Method names in the tables link to it. |
| Analysis | `/analysis` | A model's predictions for one attribute, optionally compared with a second model: confusion matrix, class analysis, review curve, map, segment details, and candidate labeling errors with label reviews. |
| Methodology | `/methodology` | How prediction files are scored and how to read the score tables. The notes below the tables link to its sections. |
| Datasets | `/datasets` | The statistics of a dataset on the full set or the reference set: its splits, the labels of the attributes of a split, and the classes of an attribute in each split. The class statistics of a private split only for accounts with full access to the dataset. Below them, the [dataset download](#dataset-downloads) for signed-in accounts, their download tokens, and for admins the logs. |
| Action log | `/actions` | All changes, with the name of the user. Writers only. |
| Accounts | `/accounts` | The accounts, their permissions and their download grants. Admins only, in the Admin menu. |
| Shown metrics | `/shown-metrics` | The main metric, and the attribute averages and totals that the pages show. Admins only, in the Admin menu. |

Anyone who can open the app can view it and download prediction files, scores and coding tables. Changes need a signed-in [account](#accounts) with write permission.

## Installation and start

From the irap-tools checkout, install the packages and start the server with a [configuration file](#configuration):

```bash
uv pip install -e packages/irap_data -e packages/irap_evaluation -e packages/irap_evaluation_server
irap-eval-server server.toml
```

On its first start, the server downloads pinned libraries, checked by SHA-256, into `data_dir/vendor/`:

- MapLibre and deck.gl for the map of the Analysis page. MapLibre must be served by the server itself. Without them, the server starts without the map. The browser loads the basemap tiles from Carto.
- MathJax 3 (`tex-svg.js`) for the formulas of the Methodology page. Without it, the page shows them as TeX.

## Configuration

`server.toml` (relative paths are relative to its directory):

```toml
data_dir = "data"       # the archive
host = "127.0.0.1"      # optional, "0.0.0.0" to serve the lab network
port = 8600             # optional
is_served_over_https = false   # optional, true behind an HTTPS proxy, so the session cookie is sent only over HTTPS

[datasets.iRAP-Vietnam-2026-11-26]   # a key of irap_data.DATASET_PRESETS
dataset_dir = "/data/iRAP-Vietnam-2026-11-26"   # the metadata and the images (FRAMES/)
private_splits = ["test", "unlabeled_test"]   # optional, the default: the splits whose labels and images are kept unseen

[datasets.iRAP-BH]
dataset_dir = "/data/iRAP-BH"
```

The pages show the first dataset when a link names none. A dataset directory holds the metadata files and the images, e.g. one built by [`irap_vietnam_data_preparation`](../irap_vietnam_data_preparation/README.md#directory-layout). The image paths in the metadata (`segment_id_to_data_paths_rel.json`) are relative to it. The Analysis page shows JPEG previews of the images, at most 960 px on the longer side, and only of segments of public splits (see [Private splits](#private-splits)). Without the images, e.g. on a server with only the metadata files, it shows no images.

Each iRAP-Vietnam build is a dataset of its own, named by the date of its metadata, so that the files and scores of different builds are not mixed. The name in the header of an uploaded file must be a configured dataset, and the name is not checked against the files of `dataset_dir`. The archive of a server of schema version 4 or older, whose datasets were named `vietnam` and `bh`, is migrated to `iRAP-Vietnam-2026-10-09` and `iRAP-BH`, the stored files included. Their originals are kept in `data_dir/submissions.v4.<time>.backup/`. If the archive has models of a dataset that is not configured, the server warns at start, and these models are neither scored nor shown.

The data directory holds:

- `archive.sqlite3`: the index of models and prediction files, and the action log,
- `submissions/<id>/predictions.parquet`: the stored prediction files, removed when they are [deleted](#deletion) (if a file is open, e.g. on Windows, at a later deletion),
- `scores.sqlite3`: the [scores](#scoring). The server computes them again if the file is missing, so backups can leave it out.
- `uploads/`: uploaded files that are not stored yet, removed at start, and at the start of another upload if they are older than 24 h,
- `vendor/`: the map libraries and MathJax,
- `accounts.sqlite3`: the [accounts](#accounts), and the grants, tokens and logs of the [dataset downloads](#dataset-downloads),
- `display_settings.sqlite3`: the main metric and the [shown metrics](#shown-metrics),
- `label_reviews.sqlite3`: the [label reviews](#label-reviews),
- `nicegui_storage/` and `storage_secret.txt`: NiceGUI's per-browser storage, e.g. of the signed-in account, and the key of its session cookie. Deleting the key signs out all users.

Keep the data directory and its backups private.

Each database has a schema version. At start, the server migrates a database of an older version after copying it to a backup next to it, e.g. `archive.v1.2026-10-12T150000Z.backup.sqlite3`. It refuses a database of a newer version, or one whose tables differ from those of its version. A score cache of another version is created again, and all prediction files are scored again. This takes a few minutes, during which the Scores page lists the files that are being scored.

The migration to archive version 6 reads the other training datasets (`irap_evaluation.ModelInfo.other_training_datasets`) from the stored files, which are unknown in files of irap_evaluation 0.6.0 or older. They can be set on the Method page (see [Training data](#training-data)).

## Accounts

Users register and sign in with the links in the top bar. Each account has one permission:

| Permission | Can |
|---|---|
| view | View and download, like visitors without an account. |
| write | Also upload, replace and delete prediction files, delete models and methods, edit descriptions and method display names, create ensembles, add baselines, review labels, and see the action log. |
| admin | Also change the permissions of accounts and remove them on the Accounts page, grant [dataset downloads](#dataset-downloads) and download every offered dataset in full, choose the main metric and the [shown metrics](#shown-metrics), and see the per-class scores of [private splits](#private-splits). |

The first account to register is an admin, and later accounts get view permission. The app refuses to remove the last admin or to take away its admin permission.

- `accounts.sqlite3` stores scrypt hashes of the passwords.
- Account names are unique regardless of the case of ASCII letters.
- A permission change applies at once, also to signed-in accounts. The server checks every change when it is made, also from a page that was opened before a sign-out or a permission change.
- A session lasts until 14 days after the browser's first visit, also if it signed in later, or until the account is removed.

There is no password change. An admin can remove an account with a lost password, so that the user can register the name again. If no admin can sign in, stop the server and delete `accounts.sqlite3`. This removes all accounts, and the next account to register becomes the admin. The action log keeps the names.

The app does not limit registrations or sign-in attempts, so use long passwords, and serve it over HTTPS (see [Public deployment](#public-deployment)).

### Private splits

The `private_splits` of a dataset, by default `test` and `unlabeled_test` (those that the dataset has), keep their labels and images unseen. They must be whole split groups, e.g. `test` with `unlabeled_test`, so that the context frames of a public segment are public too. Their prediction files can be stored, and everyone sees their per-attribute and averaged scores and the number of labeled segments of each attribute (Example count, `metrics.per_attribute.n` in the scores JSON). But they are not on the Analysis page, which shows the public splits with labels, their images are not served, and only admins see:

- their per-class scores, confusion matrices and review curves, which are left out (`"classes": null`) of the scores JSON that others download,
- the Class count, Minority-class example count and Smallest-class example count columns in the per-attribute view of the Scores page.

This does not keep the labels secret from writers, since the scores of chosen predictions can reveal labels. Give write permission only to trusted users. The action log shows who stored which file.

## Dataset downloads

Accounts download the datasets that an admin grants them, from the Datasets page in a browser, or with command-line tools and a download token. Caddy serves the files from disk and asks the app before each request (`forward_auth`, see the [Caddyfile](deployment/Caddyfile)), so the app does not send them.

A dataset is offered at two levels:

| Level | Content |
|---|---|
| standard | The public splits: their frames, and the metadata without the segments of the [private splits](#private-splits) and without the roads and recordings that have no other segments. |
| full | All splits, with the metadata files as they are. |

Admins can download every offered dataset in full. iRAP-BH is offered only in full, since its roads cross the split boundaries.

Configuration, in `server.toml`:

```toml
downloads_dir = "/srv/irap-eval/downloads"

[datasets.iRAP-Vietnam-2026-11-26]
download_levels = ["standard", "full"]

[datasets.iRAP-BH]
download_levels = ["full"]
```

A dataset without `download_levels` is not offered.

**Builds.** `irap-eval-server-build-download server.toml <dataset>` packs a dataset directory into `<downloads_dir>/<dataset>/`: `.tar` files of the frames of each split (at most 32 GiB each), `metadata-full.tar`, `metadata-standard.tar`, `SHA256SUMS-standard`, `SHA256SUMS-full` and `manifest.json` (`download_builds`). The server need not stop. It takes about 30 min for 116 GB.

- Only frames that the metadata references are packed, so e.g. repeated images that the data preparation left out are not.
- The build refuses a dataset directory with a top-level entry other than the metadata files, the frame directories, `_raw/` and `_work/`, so that no file with labels is shipped by mistake.
- A build is written into `<downloads_dir>/.building/` and replaces the earlier build when it is complete. A build that fails removes its files and keeps the earlier build. A second build of the same dataset is refused while one runs, or after one was killed, until its directory in `.building/` is deleted.
- The server reads the builds when it starts, so restart it after a build. It serves a build only if it was made from the metadata files of the dataset directory, with the configured private splits and levels. Otherwise it says at start, and on the Datasets page, that the build is out of date.

**Grants.** An admin grants an account a level of a dataset on the Accounts page, with a note, e.g. the date of the iRAP-BH authors' approval. The Datasets page shows admins the log of the grants and of the downloads. Lowering or revoking a level also revokes the account's tokens.

**Tokens.** A token lets command-line tools download what its account may download, for 30 days. It is shown once, when it is created on the Datasets page, and `accounts.sqlite3` stores only its SHA-256. The page also shows the URL list and the commands, e.g.:

```bash
aria2c --header="Authorization: Bearer $TOKEN" -c -x4 -i urls-full.txt
sha256sum -c SHA256SUMS-full
```

**Log.** Every allowed request is logged with the account, the file, the method and the range, but not the IP address. A download in several parts, e.g. resumed, has several requests.

**Deployment.** With the [public deployment](#public-deployment):

```bash
sudo -u irap-eval mkdir -m 750 /srv/irap-eval/downloads
# Caddy may enter the home of irap-eval and read the downloads, also those built later.
sudo setfacl -m u:caddy:x /srv/irap-eval
sudo setfacl -R -m u:caddy:rX,d:u:caddy:rX /srv/irap-eval/downloads
sudo -u irap-eval /srv/irap-eval/venv/bin/irap-eval-server-build-download \
    /srv/irap-eval/server.toml iRAP-Vietnam-2026-11-26
```

The `root` of the downloads in the Caddyfile is the parent of the downloads directory, `/srv/irap-eval`. Caddy serves only the files under `/downloads/` that the app allows.

## Public deployment

On a server with a public DNS name, the app listens only on `127.0.0.1`, and [Caddy](https://caddyserver.com) serves it over HTTPS. The deployment files are in [`deployment/`](deployment/). The steps are for Arch Linux.

1. Install the packages, create a system user, and install the app in a virtual environment:

   ```bash
   sudo pacman -S --needed caddy git uv
   sudo useradd --system --create-home --home-dir /srv/irap-eval --shell /usr/bin/nologin irap-eval
   sudo -u irap-eval -H bash -c 'cd ~ && mkdir -p data \
       && git clone https://github.com/Ivan1248/irap-tools.git && uv venv venv \
       && VIRTUAL_ENV=~/venv uv pip install -e irap-tools/packages/irap_data \
          -e irap-tools/packages/irap_evaluation -e irap-tools/packages/irap_evaluation_server'
   ```

2. Copy [`deployment/server.toml`](deployment/server.toml) to `/srv/irap-eval/server.toml` and set the dataset directories in it:

   ```bash
   sudo -u irap-eval cp /srv/irap-eval/irap-tools/packages/irap_evaluation_server/deployment/server.toml /srv/irap-eval/
   ```

   The user `irap-eval` must be able to read the dataset directories. The service cannot read `/home` (`ProtectHome`), so put the datasets elsewhere, e.g. under `/data`.

3. Start the app as a service:

   ```bash
   sudo cp /srv/irap-eval/irap-tools/packages/irap_evaluation_server/deployment/irap-eval-server.service /etc/systemd/system/
   sudo systemctl enable --now irap-eval-server
   journalctl -u irap-eval-server -f   # the log
   ```

4. Before the app is public, register the first account, which becomes the admin. On your computer, forward a port to the app over SSH and open `http://localhost:8600/register`:

   ```bash
   ssh -L 8600:127.0.0.1:8600 <server>
   ```

   With `is_served_over_https = true`, the browser may not keep the sign-in over plain HTTP, but the account is registered.

5. Copy [`deployment/Caddyfile`](deployment/Caddyfile) to `/etc/caddy/Caddyfile`, set the server's name in it, and start Caddy:

   ```bash
   sudo cp /srv/irap-eval/irap-tools/packages/irap_evaluation_server/deployment/Caddyfile /etc/caddy/Caddyfile
   sudo systemctl enable --now caddy
   journalctl -u caddy -f   # shows whether the certificate was issued
   ```

   Caddy gets a Let's Encrypt certificate for the name, renews it, and redirects HTTP to HTTPS. Let's Encrypt must reach the server on port 80 or 443.

6. Open only SSH, HTTP and HTTPS in the firewall, e.g. with `ufw`:

   ```bash
   sudo pacman -S ufw
   sudo ufw allow ssh && sudo ufw allow http && sudo ufw allow https
   sudo ufw enable && sudo systemctl enable ufw
   ```

   A network firewall of the institution may also block incoming connections.

To update the app and its dependencies, e.g. for security fixes:

```bash
sudo -u irap-eval -H bash -c 'cd ~/irap-tools && git pull && cd ~ \
    && VIRTUAL_ENV=~/venv uv pip install --upgrade -e irap-tools/packages/irap_data \
       -e irap-tools/packages/irap_evaluation -e irap-tools/packages/irap_evaluation_server'
sudo systemctl restart irap-eval-server
```

Back up `/srv/irap-eval/data`, and keep the backups private.

## Models and files

A model, e.g. one trained network, is identified by the dataset, method name and seed in the header of its [prediction files](../irap_evaluation/docs/prediction_format.md). Unlike `irap_evaluation`, the app requires a seed also for the only model of a method, so that a second model can be added without changing the first. A model has at most one file per split. The pages call a stored file "file #<id>", and the code calls it a submission (`archive.Submission`).

A model has a Markdown description, e.g. of how it was trained. The tables show its first line, so that line should summarize the model. The Model page shows and edits the description. The Method page shows the description of the model with the lowest seed and edits it for all models of the method. The browser sanitizes the Markdown (DOMPurify), which removes scripts and event handlers.

A method on a dataset can have a display name, which the pages show instead of the method name, and which the Method filter of the Scores page and the Model filter of the Models page match. Uploads set it, and the Method page edits it. The action log records the edit on the method's first model. Files, URLs, download names and the action log keep the method name.

### Training data

The training data of a method is the training splits, the early stopping splits and the other training datasets of its files (`irap_evaluation.ModelInfo`), which all files of its models share. Writers edit it on the Method page, e.g. to state the pretraining datasets of a method whose files leave them unknown. The edit rewrites the headers of all files of the method, so that downloads carry it, and changes their SHA-256. The scores are kept, since the predictions do not change. The action log records the old and new training data on each model. An ensemble of the method's models keeps its own training data, which can be edited on its Method page.

An uploaded file that leaves its training splits or other training datasets unknown gets the method's, if its stored files state them, so that new seeds of an edited method are accepted. The file is then rewritten, and its notes in the action log say so.

### Uploads

A file is refused if:

- it is larger than 1 GiB, or the files of a `.zip` archive are larger than 1 GiB together,
- it is not a valid prediction file,
- it has no seed, neither in its header nor in the Seed field,
- its dataset is not configured, or its splits, attributes or iRAP codes are not those of the dataset,
- it has no context offsets and lacks segments of both the reference set and the full set,
- its output kind, context offsets, in-split offsets, or training data differ from those of the model's other files (after the method's training data is adopted, see [Training data](#training-data)),
- the method's models would not have distinct seeds or would differ in training data (`irap_evaluation.check_method_models`), since a method is one training recipe and its models are averaged.

Files of unlabeled splits are stored but not scored.

A file that lacks segments of its model-compatible set, e.g. one made with an older metadata build to which a newer build added segments, is accepted with a warning. Its missing segments are scored as invalid predictions ([missing segments](../irap_evaluation/docs/evaluation.md#missing-segments)), so all models are still scored on the same segments. The Model page lists them under the scores of each evaluation set, and the Scores page notes their number. Predicted segments that are in no evaluation set, e.g. ones that a newer build removed from the split, are noted and not scored.

The fields of the upload form:

- **Seed** replaces the seed in the header, e.g. to add another model of a method, or gives a seed to a file without one. The action log records the original seed.
- **Description**: a blank one keeps the model's description.
- **Method display name** replaces the method's display name, without changing the files. A blank one takes the display name from the files, which must then agree, or keeps the method's if they have none. After a file is chosen, the placeholder shows the display name that a blank field gives, also after the dataset or method name is edited in the header fields.
- **Header fields** (collapsed at first) edit the other fields of the JSON header: `dataset`, `context_offsets`, `in_split_offsets`, `model.method_name`, `model.training_splits`, `model.early_stopping_splits`, `model.other_training_datasets` and `model.details`. The inputs are filled from the uploaded file, and unchanged fields keep its values. Lists are comma-separated, `unknown` if unknown, empty for none. An edited file is copied with the changed header, which keeps header fields that the server does not know, and the action log records the original values and the SHA-256 of the uploaded file. The edits apply to all files of a `.zip` archive. If the files differ in a field, its input is empty and keeps each file's value, and `none` empties it in all.

A file of a split that the model already has replaces its file, which is deleted permanently with its scores. Before anything is stored, the user confirms the deletion of replaced files, the replacement of the description or the method display name, and the changes of the header fields (including the seed). If the model changes in the meantime, e.g. by another user, the upload is refused and can be retried.

A `.zip` archive uploads the files of one model on several splits at once. Every member must be a `.parquet` prediction file (others are refused, not skipped) of a distinct split. All members must have the same model, output kind, context offsets, in-split offsets, and training data (`archive.MODEL_FILE_FIELDS`), but their header `details` may differ. Either all files are stored, each as its own submission, or none. An archive that replaces all files of a model may change these fields.

### Deletion

Deletion is permanent and needs a confirmation. The Model page deletes a prediction file, or a whole model with all its files. The Method page deletes a whole method with all its models. Uploads and ensembles delete the files that they replace. A deleted file is removed with its scores and can only be uploaded again.

- The last file of a model is deleted only with the model, so every model has a file.
- Deleting the last model of a method also removes the method's display name.
- The action log keeps the actions on deleted models and files, and their ids are not reused.

To keep a copy, download the prediction files of a model, e.g. an ensemble, as one `.zip` archive from the Model page (`/api/models/<id>/predictions.zip`). It can be uploaded again.

## Scoring

A background thread scores each new prediction file on its evaluation sets, with the defaults of `irap-eval evaluate` and 1000 bootstrap resamples (`scoring.ScoringSettings`). Attributes and segments that a file does not predict count as invalid predictions (`--missing-attribute-policy invalid`, `--missing-segment-policy invalid`), so all models are scored on the same attributes and segments. Besides the default metrics of `irap-eval evaluate`, it scores `amF1_lp`, `amP_lp`, `amR_lp` and `aMRP90_lp` (over the classes that are labeled or predicted, as Kačan et al. and earlier versions of the server, for comparison with earlier results), `amF1_supp100`, `totnc_{R>0}` (the total over attributes of the number of classes with a recall above 0), `aminR` and, for probabilistic predictions, `aECE` (`scoring.ADDED_AGGREGATE_METRIC_NAMES`), which the pages hide by default ([shown metrics](#shown-metrics)). The tables of each attribute's scores show the per-attribute `_lp` metrics whose averages are shown.

`scores.sqlite3` stores the attribute averages and totals and their per-attribute values, and their values in each bootstrap resample of sequence blocks (`irap_evaluation.resample_model_metrics`), as float32: about 2.6 MB per file and evaluation set on Vietnam (18 aggregates and their values of 35 attributes, 1000 resamples). All files on an evaluation set share the resamples. So the pages compute means over models, intervals and paired comparisons of methods from the stored values, also over any subset of attributes, as `irap-eval evaluate` and `irap-eval compare` compute them (see [confidence intervals](../irap_evaluation/docs/evaluation.md#confidence-intervals)).

Resampling takes about 1.1 s per file and evaluation set on Vietnam val and 1.5 s on train. Most of it is for the [manual review proportion](../irap_evaluation/docs/evaluation.md#manual-review-proportion), whose statistics also take about 80 MB of memory while a train file is scored.

Stored scores are out of date when the scoring settings or the evaluation sets change, e.g. after a metadata update. To also catch changes of the scoring code, the settings fingerprint includes the scores and resampled values of random predictions on a small synthetic set (2 attributes, 3 classes, 24 segments), computed at start. A change of `irap_evaluation` or NumPy that changes these values, e.g. of the random generator, makes all scores out of date. A change that affects only cases outside the set, e.g. attributes with more classes, does not. After such a change, increase `scoring.SCORE_CACHE_VERSION`, or delete `scores.sqlite3` while the server is stopped.

At start, the server scores again the prediction files whose scores are out of date or failed with an unexpected error. A file that `irap_evaluation` refuses, e.g. one without context offsets that lacks segments of a new metadata build, is marked as failed, with the reason.

## Scores

The Scores page shows the means over each method's models, with their bootstrap intervals.

The Scores and Analysis pages show the full set unless a link names another set (`view_queries.DEFAULT_EVALUATION_SET`). A model that does not predict every segment of the full set, e.g. since it requires context frames, is not scored on it, so it is listed only on the reference set and its model-compatible set.

- **Highlights:** a value is bold if it is the best of its column (of its row, in the per-attribute view), or not significantly worse than the best: a one-sided paired bootstrap test at 5 %, whose 90 % interval of the difference from the best reaches 0 (`method_ranking.is_not_significantly_worse`). The test needs the methods on the same segments, so on the model-compatible sets, values are bold only if all shown methods are scored on the same set.
- **Model-compatible sets** show each method on its model's own set. The set of a model is selected by its context offsets and in-split offsets (`irap_evaluation.PredictionHeader`), which the Notes show. If they select the segments of the reference set or the full set, these are its scores on that set, and its Notes say so.
- **Used splits:** methods trained on the shown split are hidden by default, since their scores are not of held-out data. Methods that used the split for early stopping, or whose training splits are unknown, are marked.
- **`aMRP90`** is the mean over the attributes of the [manual review proportion](../irap_evaluation/docs/evaluation.md#manual-review-proportion) `MRP90`: the fraction of an attribute's labeled segments that have to be reviewed, least confident first, for its mF1 to reach 0.9. Like NLL and Brier, it needs probabilistic predictions, so methods of hard predictions have no value.
- **Label counts:** before the methods, the per-attribute view shows counts of each attribute's labels in the evaluation set (`label_counts`): Class count (the classes that occur as a label), Example count (the labeled segments), Minority-class example count (the labeled segments outside the most frequent class) and Smallest-class example count (the labeled segments of the rarest class). They are computed from the labels, since the counts of the scores (`n`, `support`) leave out invalid predictions under `null_policy='exclude'`. On the model-compatible sets, they are shown only if all shown methods are scored on the same set.
- **Sorting:** in the per-attribute view, a click on the header of a method or a label count, e.g. on the arrow below it, sorts the attributes by that column: worst first for a method, smallest first for a label count, and reversed after a second click. A click on Attribute restores the order. Hidden label counts cannot be sorted by, since the order would reveal them.
- **Method filter:** a case-insensitive regular expression that matches any part of the name, e.g. `foo`, or `^(foo|bar)$` for exactly these two.
- **Compare with** adds each method's difference from a reference method, with its interval, as `irap-eval compare` computes it. It is available on the reference set and the full set, which are the same for all files of a split. See [comparing methods](../irap_evaluation/docs/evaluation.md#comparing-methods) for how to read the differences.
- **`totnc_{R>0}`**, if admins show it, is the number of (attribute, class) pairs with a recall above 0, of the classes that occur as a label or a prediction. Like the other counts, it has no better direction in `irap_evaluation`. The pages sort and highlight it highest first, since more recalled classes are better. Counts have one decimal, since the means over models and the interval bounds need not be integers.
- **Attribute filter**, here and on the Method and Model pages, chooses the attributes that the averages and totals cover. The averages of a method over a new subset take about 12 ms on Vietnam (35 attributes). The pages compute them in a thread, so that a large table does not hold up the server, and the worker keeps them in memory (`scoring_worker.NUM_CACHED_METHOD_RESAMPLES`).

The URL keeps the view, so it can be shared as a link.

### Method and Model pages

A method name links to the Method page with the same split and attributes. It shows the attribute averages and totals of the method's mean and of each of its models, which are shaded but not tested against each other, and the per-attribute metrics of the mean.

The Model page shows the scores of a file on each evaluation set. It downloads them as the JSON document of `irap-eval evaluate`, without intervals (`/api/submissions/<id>/scores/<set>.json`).

Their per-attribute tables show mF1, mP, mR, MCC, the accuracy A, `MRP90` and the number of invalid predictions. A is next to `MRP90` because the manual review proportion follows the error rate 1 − A more closely than mF1. The columns sort as in the Scores page: worst first for a metric, largest first for the invalid predictions.

### Shown metrics

On the Shown metrics page, admins choose the main metric, amF1 by default (`method_ranking.DEFAULT_MAIN_METRIC`), from the attribute averages and totals. It is always shown, as the first column and the default sort of the Scores page (a link without `sort`), it orders the models on the Analysis page, and the Methodology page names it as the primary metric, so it should be chosen before methods are compared. Admins can show or hide the other attribute averages and totals. The default metrics of `irap-eval evaluate` are shown by default, and those that the server adds (`method_ranking.DEFAULT_HIDDEN_METRIC_NAMES`) are hidden. `display_settings.sqlite3` stores the choices of the admins, which override the defaults, also a choice equal to the default. Hiding an aggregate also hides its per-attribute metric, e.g. aBrier hides Brier. Hidden metrics are left out of the columns and the sort and View options of the Scores page, the tables of the Method and Model pages, and the metric list of the Methodology page. A link with a hidden metric (`sort` or `metric`) is refused. Files are scored as before, and the downloaded scores have all metrics, so a metric that is shown again appears at once. Open pages show a change after a reload.

## Analysis

The Analysis page shows the predictions of a model (A) for one attribute on an evaluation set of an analysis split, optionally compared with a second model (B). Tabs switch between the confusion matrix with its class table, the class analysis, the review curve and the labeling errors. The URL keeps the chosen tab.

- **Confusion matrix:** labels (rows) × predictions of A (columns), with a column of invalid predictions. Scores count an invalid prediction as the first class (`null_policy="first_class"`), i.e. they add the invalid column to the first.
- **Class table:** the support, precision, recall and F1 of each class, and how well A tells the class apart from the other classes of the attribute, one vs. rest, as stored with the scores (the `auroc` and `informedness` of the class reports of irap_evaluation): the AUROC of its predicted probability (one-hot for hard predictions) and the informedness J = TPR − FPR of its predicted classes. By chance, these are 0.5 and 0 at any class size. F1 is not: a predictor that ignores the image gets between p and 2p / (1 + p) for a class of proportion p. A high AUROC with J near 0 marks a class that A ranks well but rarely predicts.
- **Class analysis:** the classes with labeled segments of all selected attributes that A predicts (`class_analysis`), to find the classes that are hard for A. It shows their support, F1, AUROC and J, the number of their segments that are predicted as another class (Missed), and the class that most of these are predicted as. The classes with the lowest AUROC are first by default, and a click on a column header sorts by that column. A click on a class shows its attribute and selects its missed segments, like a click on its row label in the confusion matrix.
- **Review curve:** mF1 and accuracy of A, and of B, against the proportion of reviewed segments, least confident first, where a reviewed prediction is replaced by its label. It marks where mF1 reaches 0.9 (the manual review proportion `MRP90`). A tooltip shows the scores at each 5 % of the segments. Models of hard predictions have no curve.
- **Labeling errors:** the labels of all selected attributes that the shown models disagree with (`label_errors`). A model disagrees if its prediction is valid and is another class. With B, only the labels that both models disagree with are listed by default. The least probable labels come first: those with the lowest mean probability over the models with a valid prediction, the self-confidence of confident learning. For hard predictions, this is the proportion of the models that predict the label. Probabilities are not fully comparable between attributes with different numbers of classes. All labels are listed, in pages of 100, and the page follows the selected label. A click on a row shows its attribute and segment. The URL keeps both choices of the list.
- **Segments of a cell:** a click on a cell of the matrix lists its segments, most confident first, so that confident errors come first. A click on a row label of the matrix, or on a class of the class analysis, lists the missed segments of the class with their predicted classes, from the most confident errors to the invalid predictions. In the Labeling errors panel, the labeling errors take the place of this list.
- **Map:** segments coloured by outcome, or, with B, by which of A and B is correct. The listed segments are highlighted.
- **Segment details:** a click on a segment shows its context images (at A's context offsets, from `dataset_dir`), and, below the map, the classes of the attribute with its label and the distributions predicted by A and B. The arrows before the segment ID step to the previous and next segment of its road sequence in the evaluation set. The List buttons step through the labeling errors in their panel, also after the selected label was reviewed and hidden, and through the segments of the selected cell in the other panels, also those that are not listed.

The page keeps the 8 most recently used prediction files in memory. Reading and aligning a file takes about 0.06 s on Vietnam val and 0.3 s on train.

### Label reviews

Writers can correct the label of the selected segment for the shown attribute (`label_reviews`). Each class in the segment details has a button that stores it as the correct class, which can also be the class of the label. A correction can instead say that the class is unclear, and it can have a comment.

- Each label has one correction. A later correction replaces it, and it can be withdrawn.
- A page shows the corrections of other reviewers as they were when the page was loaded, when its Labeling errors panel was shown, or when it stored a correction.
- Reviewed labels are hidden from the labeling errors by default.
- A correction of a label that has changed since, e.g. after a metadata update, is marked as one of the old label and counts as unreviewed.
- Corrections do not change the labels that files are scored with.

The reviewed labels of a split can be downloaded as a hard prediction file of the method `label-review`. It has the segments and attributes with corrections, with the class of the correction, and null for unclear and unreviewed labels. The header's model lists the unclear labels in `details["label_review"]["unclear"]`, and the corrections whose attribute or class is no longer in the vocabulary, which are left out, in `details["label_review"]["skipped"]`.

## Ensembles

The "Create an ensemble" form of the Models page creates the weighted mean of the distributions of stored models of a dataset, as `irap-eval ensemble` does (`irap_evaluation.ensemble_predictions`). A hard prediction counts as a one-hot distribution. The members are the models selected with the checkboxes of the tables, also those that the filter hides. The form lists them with their weights.

- The ensemble is a model with the given method name, display name and seed (0 in a new form). A blank method name is made of the sorted method names of the members with their seeds, e.g. `strong-probs_seeds1-3` (`irap_evaluation.make_ensemble_method_name`). A blank display name keeps the method's.
- It gets a prediction file for each split on which every member has one. These replace all files of an existing model of that name, so that all its files are of the same members.
- Its training splits are the union of its members', and its early stopping splits are its members' early stopping splits that are not among its training splits (`irap_evaluation.make_composite_model_info`). Its other training datasets are the union of its members', or unknown if a member's are.
- Members that predict different segments or attributes are refused by default. The form can instead combine the segments and attributes that every member predicts, or all that any member predicts, where one that a member does not predict counts as invalid (`irap_evaluation.MemberCombination`). Members with different context offsets or in-split offsets predict different segments. With all attributes, an attribute that only one member predicts is that member's prediction.
- Its files are checked, confirmed and scored like uploads. The action log records the members, weights and combinations of segments and attributes. If a member's file changes before the ensemble is stored, the ensemble is refused and can be created again.

## Baselines

The "Add baselines" panel of the Models page adds the uninformed baselines of a dataset (`baseline_models`), which `irap-eval baselines` writes as files ([`irap_evaluation` docs](../irap_evaluation/docs/evaluation.md#baselines)). They are made from the class frequencies of the `train` split, with the class pseudo count 1:

- `Prior/seed0` predicts the frequencies as the distribution of every segment. Its predictions do not depend on the seed.
- `PriorRandom/seed0` to `seed9` each predict a class drawn from the frequencies for every segment.

Each model has a file for the full set of every labeled split but `train`. They are stored together, with the action "add baseline", and scored like uploads. Adding them again, e.g. after the labels have changed, replaces all their files after a confirmation. The score tables mark the methods `Prior` and `PriorRandom` as baselines, also those of uploaded files.

## Coding tables

The Model page downloads the prediction files of the chosen splits as one iRAP coding table (`.xlsx` or `.csv`), as `irap-eval export-coding-table` does, with a coder name (default: the shown method name) and a coding date. An `.xlsx` table of probabilistic predictions has the probability of each exported code on a second sheet.

Tables are made one at a time in a separate process (NiceGUI's `run.cpu_bound`, started with "spawn"). An `.xlsx` table of large splits takes tens of seconds, which in a thread delays the server's other pages until browsers lose the connection. The file is written to `<data_dir>/uploads` and sent once over HTTP. File names are cut to 160 bytes, since Excel does not open a file whose path is longer than 218 characters.

## Development

```
irap_evaluation_server/
├─ config.py                ServerConfig, DatasetConfig, load_server_config
├─ datasets.py              DatasetContext: the metadata of a dataset, its private splits and evaluation sets
├─ image_previews.py        The reduced JPEG previews of the segment images
├─ database.py              Connections to the SQLite databases and the migrations of their schemas
├─ archive.py               ModelArchive: models, their prediction files, the SQLite index and action log
├─ accounts.py              AccountStore: the accounts, their permissions and password hashes
├─ download_access.py       DownloadAccessStore: the download grants, tokens and logs
├─ download_builds.py       The builds of the dataset downloads: tar files, checksums and manifest
├─ download_catalog.py      DownloadCatalog: the served builds, and the checks of a download request
├─ build_download.py        The irap-eval-server-build-download command
├─ display_settings.py      The main metric and the shown metrics, which admins choose
├─ uploads.py               The checks of uploaded files and .zip archives, and their planned updates
├─ header_fields.py         The editable header fields of an upload: their inputs, edits and changes
├─ model_listing.py         The models of the Models and Method pages, grouped by method
├─ scoring.py               Scoring settings and the score cache
├─ method_scores.py         Means over the models of a method and their resampled values
├─ scoring_worker.py        The background thread that scores, and the resampled values in memory
├─ method_ranking.py        The rows of the method table, their order, highlights and marks of used splits
├─ method_comparison.py     Comparisons with a reference method
├─ label_counts.py          Counts of the labels of attributes in an evaluation set
├─ methodology.py           The text of the Methodology page, with the values of the settings
├─ prediction_analysis.py   Loaded models, outcomes of segments, confusion matrices, segment details
├─ class_analysis.py        The classes of a model's attributes with their scores and confusions
├─ label_errors.py          Candidate labeling errors, ranked by the models' mean probability of the label
├─ label_reviews.py         LabelReviewStore: corrections of labels, and their export as a prediction file
├─ vendor_libraries.py      The download of the libraries of the map and of MathJax
├─ ensembles.py             Ensembles of stored models
├─ baseline_models.py       The uninformed baselines of a dataset, stored as models
├─ coding_table_export.py   The coding table of the prediction files of a model
├─ components/              Parts of the pages, e.g. the page frame, form controls, tables and the map
├─ pages/                   One module per page
└─ server.py                The irap-eval-server command
```

The logic modules (all but `components`, `pages` and `server`) do not import NiceGUI and are tested with pytest:

```bash
uv run --project packages/irap_evaluation_server --extra test python -m pytest packages/irap_evaluation_server/tests
```

A data directory has been in production since 2026-10-12, so a change of a database schema needs a new schema version and a migration from the previous one: `SCHEMA_VERSION` and `_MIGRATIONS` in `archive.py`, `accounts.py`, `display_settings.py` and `label_reviews.py` (see `database.initialize_schema`). A change of the score cache tables needs only a new `scoring.SCORE_CACHE_VERSION`. The server refuses tables that differ from those of their version, so a forgotten version change shows at the next start.

[`scripts/add_synthetic_predictions.py`](scripts/add_synthetic_predictions.py) fills an archive with synthetic Vietnam predictions and an ensemble of them, e.g. to try the pages:

```bash
python packages/irap_evaluation_server/scripts/add_synthetic_predictions.py server.toml
```
