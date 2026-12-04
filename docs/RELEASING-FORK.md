# Releasing work on the ronald337k/TensorFold fork

This is the process for publishing the `looped-adapter` branch to
[ronald337k/TensorFold](https://github.com/ronald337k/TensorFold) and for
keeping that branch documented the same way each time.

Automation: [`scripts/fork-release.sh`](../scripts/fork-release.sh). Read this
page before running it. The script will not push unless you pass `--push`, and
it will never push to `origin` or open a pull request.

## Identity and privacy

Every commit you publish must be signed:

- name: `ronald337k`
- email: `364610667+ronald337k@users.noreply.github.com`

Set both at the repo (or global) level *before* you make commits:

```sh
git config user.name ronald337k
git config user.email 364610667+ronald337k@users.noreply.github.com
```

`scripts/fork-release.sh` fails if any commit on the fork branch since the
upstream merge-base has a different author or committer, or if the unpublished placeholder mailbox (user `ronald` on host `local`)
appears in a commit message or in a tracked file. It
also fails unless `git config user.name` / `user.email` match the values
above. That is the whole point: a failed check is cheaper than a public
rewrite.

Do not push the local tag `pre-rewrite`. It only exists as a safety pin for a
history rewrite and is not part of the published series.

## Version scheme

**Use `looped-adapter-vX.Y[.Z][-rcN]`.** This is already the local series
(v0.1, v0.2, v0.3, v0.3.1, v0.3.2, v0.4-rc1, v0.4, v0.5-rc1, v0.5,
v0.6-rc1, v0.6). The annotated tag message and `docs/looped-adapter-CHANGELOG.md`
must also name the exact upstream base, for example:

```
looped-adapter-v0.6

upstream-base: f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0
upstream-describe: v1.3.6-1480-gf38491ee6
```

An alternative like `v1.3.6-looped.1` looks tidy but is misleading today: the
branch is 1480 commits after `v1.3.6`, and upstream already has `v1.3.7` and
`v1.3.8` without this work. After a future rebase onto a release tag, that
scheme can be reconsidered. Until then, keep the `looped-adapter-v*` names.

Release candidates keep the `-rcN` suffix. Promote to `looped-adapter-vX.Y`
only after the GPU kit (when the change can affect tokens or speed) has a
passing or explicitly waived result recorded in the changelog.

Older local tags on the unpublished history must not be pushed. Create new
annotated tags only on a branch whose commits already pass the identity check
(for example `release/looped-adapter-v0.6`).

## Before every push

Run this from a clean `looped-adapter` worktree, or from `release/looped-adapter-v*`. The script accepts either name:

1. `git fetch origin` and `git fetch fork`.
2. Confirm `user.name` / `user.email` as above.
3. Confirm every commit in `$(git merge-base HEAD origin/main)..HEAD` uses
   that identity, and that no tracked file contains that unpublished placeholder mailbox.
4. Confirm the changelog has a section for the version you are tagging, and
   that Unreleased is not pretending the work is already released.
5. Confirm `docs/looped-deps.pins` matches `scripts/fetch-looped-deps.sh` and
   that `docs/looped-deps.sha256` is the file the fetch script verifies.
6. Run the host tests:

   ```sh
   zig build test-flashnext-loop-adapter-host
   zig build test-flashnext-loop-snap-host
   zig build test-flashnext-loop-graphs-host
   zig build test-flashnext-loop-refusal-host
   ```

   After v0.6, also run the Flash Next penalty and rank-lifetime host tests if
   those steps exist in the tree. GPU kits (`tools/looped/spark_v*_test.sh`)
   stay manual: they need a free GPU and a long window.
7. Create an annotated tag `looped-adapter-vX.Y…` (the script does this unless
   `--dry-run`).
8. Push **only** to the `fork` remote:

   ```sh
   git push fork looped-adapter
   git push fork "looped-adapter-vX.Y…"
   ```

   Never `git push origin`. Never `gh pr create` from this script.

```sh
# typical dry run (prints actions, changes nothing)
scripts/fork-release.sh --version looped-adapter-v0.6 --dry-run

# create the local annotated tag after checks, still no push
scripts/fork-release.sh --version looped-adapter-v0.6

# same, then push branch + tag to fork
scripts/fork-release.sh --version looped-adapter-v0.6 --push
```

`--skip-tests` exists for a docs-only dry run or when a GPU kit is already
using the machine; do not use it for a real release.

## First time you use this process (history notice)

On 2026-12-03 the published branch `fork/looped-adapter` was
`f373014ee091dd7be9ffe7f7d35a4fab4b234fc5` (v0.5-rc1), with 13 commits from
`f38491ee6` authored as `ronald337k`. A local checkout can still be on a
parallel history whose trees match through v0.5-rc1 but whose commits use a
placeholder identity, plus later work (v0.5 default binary, rank-lifetime
fixture, penalties, v0.6-rc1 kit).

Those later commits must be replayed on top of `fork/looped-adapter` with the
GitHub identity *before* this script will pass or any of that work is pushed.
Do not force-push the already-published 13 commits. Do not push `pre-rewrite`.
The script refuses a push that would require `--force` unless you also pass
`--allow-force`, which is reserved for a coordinated identity rewrite and
should stay unused for ordinary releases.

## Syncing from upstream

Do this on a dedicated worktree or branch, then re-run the tests.

```sh
git fetch origin
git checkout looped-adapter
# prefer rebase to keep a linear fork series; use merge if a rebase would
# rewrite commits already on the public fork and other people may have pulled
git rebase origin/main
# fix conflicts, then:
zig build test-flashnext-loop-adapter-host
zig build test-flashnext-loop-snap-host
zig build test-flashnext-loop-graphs-host
zig build test-flashnext-loop-refusal-host
# update docs/looped-adapter-CHANGELOG.md with the new upstream-base SHA
# and any conflict resolutions that changed behavior
scripts/fork-release.sh --version looped-adapter-vX.Y --dry-run
```

If `origin/main` has moved and you have not rebased yet, say so in the
changelog (`upstream-base` still names the parent you actually built on).
After a successful rebase, change `upstream-base` to the new merge-base and
add a changelog note. Re-run a GPU kit if the conflict resolved in engine
code, not only in docs.

## Documentation that must travel with the code

Each release that users will check out should keep these in the tree:

- The README fork notice (see the draft `README.fork-section.md`)
- `docs/looped-adapter.md` (behavior, flags, pins, results, known limits)
- `docs/looped-adapter-CHANGELOG.md` (an entry for that version)
- `docs/looped-deps.pins` and `docs/looped-deps.sha256`
- `scripts/fetch-looped-deps.sh` and `scripts/fork-release.sh`
- The pointer at the top of `CHANGELOG.md`

Measured numbers in `docs/looped-adapter.md` must come from a completed kit
log (`summary.txt` or equivalent). Do not paste partial runs. Record the date
in America/Denver, the hardware (DGX Spark GB10 for the current series), the
binary or commit, and the flags.

When a dependency revision changes, update the pins, recompute the SHA-256
file from the new checkout, and mention the change in the changelog.

## Opening a pull request to ashhart/TensorFold

Out of scope for the release script. A PR is a separate, explicit decision.
If one is opened, the commits on it must still use the GitHub identity above,
and the public docs here can be reused as the PR body.
