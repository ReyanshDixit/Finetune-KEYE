# Portfolio case-study rename

I verified the portfolio repository metadata and tree through the authenticated
GitHub connection: `ReyanshDixit/rriyansh-portfolio`, main at
`d9706319ad3173e54e4935066272f95b4ef66b09`. The case-study definition in
`src/data/projectCaseStudies.ts:19,35–54` still uses
`assistant-finetune`, `/case-studies/assistant-finetune`, the previous repository
URL, and two image paths. I found the two SVG assets in the tree.

The local CLI returned exit 4 without authentication, and a direct HTTPS
clone returned exit 128. The local full-repository dry run is blocked.
I did not edit the portfolio remotely or change the repository name.

Run `PORTFOLIO_REPO=ReyanshDixit/rriyansh-portfolio python3 scripts/portfolio_rename.py --dry-run`
on an authenticated host. Alternatively pass `--checkout /path/to/portfolio`
to inspect an existing checkout. The default is read-only. The optional
`--apply --checkout` requires a clean full Git checkout and changes only
local files; it neither commits nor pushes. Review the diff and create a
portfolio PR separately. Do not alter historical measurements.

Before promotion, implement and test permanent redirects from
`/case-studies/assistant-finetune` to `/case-studies/finetune-keye` and
the two old case-study asset URLs to their renamed SVGs. Check localized
routes, sitemap, canonical metadata, generated pages, navigation, any
existing redirect precedence, repository badges, and external inbound
links. Preserve the old route rather than relying on GitHub repository
redirects for website slugs. Confirm both old URLs return 301 and resolve
to a 200 destination on a preview. Roll back via a dedicated PR.

I additionally ran a read-only partial snapshot dry run using the
authenticated connector's exact tree revision. It returned exit 0,
three edited paths (the case-study definition and both SVGs), two
asset renames and three redirect mappings. The script marked
`full_git_checkout: false`; that is not proof that the remaining
portfolio routes, generated files or links are correct. The full
dry run still returns exit 1 without local authentication.

## Authenticated full-tree dry run

The authenticated repository UI downloaded the ZIP for exact source
revision `d9706319ad3173e54e4935066272f95b4ef66b09`. I verified all
310 file byte lengths and Git blob SHAs against the complete
non-truncated tree, with no extra or missing file, and recreated an
isolated local Git index. Its `git write-tree` exactly matched
`4312adf5511cff45ef6af528127b2160b2f180cf`.

Running `python scripts/portfolio_rename.py --dry-run --checkout <verified-tree>`
returned exit 0 with `full_git_checkout: true`: five edited paths
(including the two SVGs and two additional build/SEO references),
two asset moves and three redirect proposals. This was an authenticated
complete source snapshot, not a clone of Git history. The dry run made
no writes to the portfolio repository; the original CLI authentication
limitation remains only for the separate no-argument clone path.

The same full snapshot is supported by setting
`PORTFOLIO_CHECKOUT=<verified-tree>` for the exact
`python scripts/portfolio_rename.py --dry-run` command. I verified
that form also returned exit 0. The environment variable is used
only for read-only dry runs; apply still requires an explicit checkout.
