# README status regeneration

Run `python3 scripts/update_readme.py --dry-run` to inspect whether a
regeneration is needed, and run without the flag to update only the
paired AUTO:STATUS markers. The script fails if either marker is absent,
duplicated or out of order. Status is read from the versioned dataset
manifest and recorded evaluation status, not inferred from a successful
unit test or from the presence of a model file.

The workflow runs for changes to source evidence on main and on manual
dispatch. It always opens a pull request, even if branch protection is
not enabled, and never pushes to main. It refuses to overwrite an
existing branch or open duplicate PR. There is no README-only push
trigger, and the workflow intentionally does not use skip-ci to evade
checks. On a later run, it enables auto-merge only if the existing PR has a
nonempty required-check set and every check reports SUCCESS, with the
exact head lease. Otherwise it leaves the PR open. Default GitHub token
policy may suppress workflows from generated PRs; a maintainer may need
to trigger CI or provide an approved narrowly scoped credential. No
workflow claims promotion or training completion.
