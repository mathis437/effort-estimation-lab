# Data notice

This repository does **not** contain the project data.

The six datasets (Desharnais, Maxwell, Miyazaki94, NASA93, China, Kitchenham) are public software-effort datasets donated by their original authors to research repositories. I use the copies in the public repository `danrodgar/DASE`, whose own licence is CC0. I could not verify the terms under which each dataset was originally donated, so I do not redistribute them.

`python -m effortlab fetch` downloads the files from that repository, pinned to a specific commit, into `data/cache/` (git-ignored), and refuses to continue unless each file matches the SHA-256 recorded in `data/UPSTREAM.json`.

Everything committed here is code, the analysis plan, the lock, the access log, and aggregate results. No project-level rows are committed. The demo data contains only the absolute log errors of predictions, sorted and detached from any project.
