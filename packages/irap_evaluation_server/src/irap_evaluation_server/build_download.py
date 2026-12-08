"""The command that builds the download of a dataset (`download_builds.build_download`):

    irap-eval-server-build-download server.toml iRAP-Vietnam-2026-11-26

Run it as a user that can write the downloads directory, e.g. in a one-off container of the
server image with the downloads directory mounted writable. The server does not need to stop.
"""

import argparse
import sys

from .config import load_server_config
from .datasets import load_dataset_contexts
from .download_builds import build_download


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="The server configuration (server.toml).")
    parser.add_argument("dataset", help="A dataset of the configuration with a download table.")
    args = parser.parse_args(argv)
    try:
        config = load_server_config(args.config)
        if config.downloads_dir is None:
            raise ValueError(f"{args.config} has no downloads_dir.")
        if args.dataset not in config.datasets:
            raise ValueError(f"{args.config} has no dataset {args.dataset!r}.")
        dataset_config = config.datasets[args.dataset]
        if not dataset_config.download_levels:
            raise ValueError(f"The dataset {args.dataset!r} has no download table in"
                             f" {args.config}, so it is not offered.")
        context = load_dataset_contexts({args.dataset: dataset_config})[args.dataset]
        build_download(dataset_config.dataset_dir, config.downloads_dir, args.dataset,
                       context.private_splits, dataset_config.download_levels)
    except (ValueError, FileExistsError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
