#!/usr/bin/env bash
# Release checks and (optionally) a tag + push for the looped-adapter fork.
# Never pushes to origin. Never opens a pull request.
#
# Usage:
#   scripts/fork-release.sh --version looped-adapter-vX.Y --dry-run
#   scripts/fork-release.sh --version looped-adapter-vX.Y
#   scripts/fork-release.sh --version looped-adapter-vX.Y --push
#   scripts/fork-release.sh --version looped-adapter-vX.Y --repo /path/to/TensorFold --dry-run --skip-tests
#   --allow-pr-findings: release even if lean_check/pr_check fail (recorded in the tag; not a PR candidate)
#
# Every run scans all outgoing history for private info and AI trailers, and runs the upstream
# lean_check.py and pr_check.py. Local deny list: $TF_FORK_PRIVATE_PATTERNS
# (default ~/.config/tensorfold-fork/private-patterns, one ERE per line, never committed).
# See docs/RELEASING-FORK.md, docs/recipes/SKILL.md, docs/pr/SKILL.md and docs/atc/SKILL.md.
set -euo pipefail

REQUIRED_NAME=ronald337k
REQUIRED_EMAIL=364610667+ronald337k@users.noreply.github.com
PLACEHOLDER_EMAIL="ronald@$(printf %s local)"
BRANCH=looped-adapter
FORK_REMOTE=fork
UPSTREAM_REMOTE=origin
FORBIDDEN_TAG=pre-rewrite

VERSION=""
REPO=""
DRY_RUN=0
DO_PUSH=0
SKIP_TESTS=0
ALLOW_FORCE=0
ALLOW_PR_FINDINGS=0
PRIVATE_FILE=${TF_FORK_PRIVATE_PATTERNS:-$HOME/.config/tensorfold-fork/private-patterns}

usage() {
  sed -n '2,17p' "$0" | sed 's/^# \?//'
}

log() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case $1 in
    --version) VERSION=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --push) DO_PUSH=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --allow-force) ALLOW_FORCE=1; shift ;;
    --allow-pr-findings) ALLOW_PR_FINDINGS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

if [ -z "$VERSION" ]; then
  die "pass --version looped-adapter-vX.Y[.Z][-rcN]"
fi
case $VERSION in
  looped-adapter-v*) ;;
  *) die "--version must look like looped-adapter-vX.Y (got $VERSION)" ;;
esac
if [ "$DO_PUSH" = 1 ] && [ "$DRY_RUN" = 1 ]; then
  die "do not combine --push and --dry-run"
fi

here() {
  local src=${BASH_SOURCE[0]}
  cd "$(dirname "$src")"
  pwd
}

if [ -n "$REPO" ]; then
  REPO=$(cd "$REPO" && pwd)
else
  SCRIPT_DIR=$(here)
  REPO=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null) \
    || die "not inside a TensorFold checkout; pass --repo /path/to/TensorFold"
fi

cd "$REPO"
[ -d .git ] || [ -f .git ] || die "$REPO is not a git checkout"

log "repo: $REPO"
log "version: $VERSION"
log "head: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short=12 HEAD)"
log "dry-run: $DRY_RUN  push: $DO_PUSH  skip-tests: $SKIP_TESTS"

# --- identity of this checkout ---
cfg_name=$(git config --get user.name || true)
cfg_email=$(git config --get user.email || true)
if [ "$cfg_name" != "$REQUIRED_NAME" ] || [ "$cfg_email" != "$REQUIRED_EMAIL" ]; then
  die "git user.name/user.email must be '$REQUIRED_NAME' <$REQUIRED_EMAIL> (got '${cfg_name:-unset}' <${cfg_email:-unset}>)"
fi
log "ok: git identity $cfg_name <$cfg_email>"

# --- branch ---
cur=$(git rev-parse --abbrev-ref HEAD)
case $cur in
  looped-adapter|release/looped-adapter-v*) ;;
  *) die "check out $BRANCH or release/looped-adapter-v* first (currently $cur)" ;;
esac
# Push the current branch name (a release/* branch is published under that name).
PUSH_BRANCH=$cur

# --- remotes ---
git remote get-url "$FORK_REMOTE" >/dev/null || die "remote '$FORK_REMOTE' is missing"
fork_url=$(git remote get-url "$FORK_REMOTE")
case $fork_url in
  *ronald337k/TensorFold*) ;;
  *) die "remote '$FORK_REMOTE' should be ronald337k/TensorFold (got $fork_url)" ;;
esac
if git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1; then
  upstream_url=$(git remote get-url "$UPSTREAM_REMOTE")
  case $upstream_url in
    *ashhart/TensorFold*) ;;
    *) warn "remote '$UPSTREAM_REMOTE' is $upstream_url (expected ashhart/TensorFold)" ;;
  esac
else
  die "remote '$UPSTREAM_REMOTE' is missing; it is needed for the merge-base"
fi
if [ "$(git remote get-url "$FORK_REMOTE")" = "$(git remote get-url "$UPSTREAM_REMOTE")" ]; then
  die "fork and origin remotes must not be the same URL"
fi
log "ok: remotes  $FORK_REMOTE=$fork_url  $UPSTREAM_REMOTE=$(git remote get-url "$UPSTREAM_REMOTE")"

# --- dirty tree ---
if [ -n "$(git status --porcelain)" ]; then
  die "worktree is dirty; commit or stash first"
fi

# --- commit identity since upstream merge-base ---
if ! git rev-parse --verify "$UPSTREAM_REMOTE/main" >/dev/null 2>&1; then
  die "need $UPSTREAM_REMOTE/main (git fetch $UPSTREAM_REMOTE)"
fi
BASE=$(git merge-base HEAD "$UPSTREAM_REMOTE/main")
log "upstream merge-base: $BASE ($(git describe --tags --always "$BASE" 2>/dev/null || echo untagged))"

bad_identity=0
while IFS=$'\t' read -r hash an ae cn ce; do
  if [ "$an" != "$REQUIRED_NAME" ] || [ "$ae" != "$REQUIRED_EMAIL" ] \
     || [ "$cn" != "$REQUIRED_NAME" ] || [ "$ce" != "$REQUIRED_EMAIL" ]; then
    log "identity fail: $hash  author email=$ae  committer email=$ce  (name must be $REQUIRED_NAME, email must be $REQUIRED_EMAIL)"
    bad_identity=1
  fi
done < <(git log --format='%H%x09%an%x09%ae%x09%cn%x09%ce' "$BASE"..HEAD)

placeholder_hits=$(git log --format='%an %ae %cn %ce %s %b' "$BASE"..HEAD | grep -c -F "$PLACEHOLDER_EMAIL" || true)
if [ "$placeholder_hits" != 0 ]; then
  log "identity fail: $PLACEHOLDER_EMAIL appears in $placeholder_hits commit(s) since $BASE"
  bad_identity=1
fi
if [ "$bad_identity" != 0 ]; then
  die "one or more commits on $BRANCH since the upstream base are not $REQUIRED_NAME <$REQUIRED_EMAIL>. Replay them with the GitHub identity before tagging or pushing. See docs/RELEASING-FORK.md."
fi
log "ok: $(git rev-list --count "$BASE"..HEAD) commit(s) since upstream base use $REQUIRED_NAME"

# --- AI co-author and "Generated with" trailers ---
ai_re='^[^:]+: *(co-authored-by:.*(claude|anthropic|copilot|openai|chatgpt|gpt-?[0-9]|codex|cursor|grok|gemini|devin|aider|noreply@|\[bot\])|(🤖 *)?generated (with|by) )'
ai_hits=$( { git log --format='@@ %h%n%B' "$BASE"..HEAD; \
  git for-each-ref --format='@@ %(refname:short)%n%(contents)' 'refs/tags/looped-adapter-*'; } \
  | awk '/^@@ /{c=$2; next} {print c": "$0}' | grep -iE "$ai_re" || true)
if [ -n "$ai_hits" ]; then
  printf '%s\n' "$ai_hits"
  die "AI co-author or 'Generated with' trailer in outgoing commits or tags; reword them before publishing"
fi
log "ok: no AI co-author or 'Generated with' trailers"

# --- private info in all outgoing history (every commit's message and added lines, plus tag messages) ---
outgoing=$(mktemp)
private_tmp=$(mktemp)
trap 'rm -f "$outgoing" "$private_tmp"' EXIT
git log -p -U0 --no-color --no-ext-diff --no-textconv --format='@@commit %h%n%B' "$BASE"..HEAD -- \
  | awk '/^@@commit /{c=$2; d=0; next} /^diff --git /{d=1; next}
         d && /^\+\+\+ /{f=substr($0,7); next}
         d && /^\+/{print c" "f": "substr($0,2); next} !d && NF {print c" message: "$0}' > "$outgoing"
git for-each-ref --format='@@tag %(refname:short)%n%(contents)' 'refs/tags/looped-adapter-*' \
  | awk '/^@@tag /{c=$2; next} NF {print c" tag: "$0}' >> "$outgoing"
generic_re='/(home|Users)/[A-Za-z0-9._-]+|/root(/|$)|\b[A-Za-z0-9-]+\.(local|lan|internal|home\.arpa)\b'
generic_re+='|(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}'
generic_re+='|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3})\.[0-9]{1,3}([^0-9.]|$)'
generic_re+='|BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}'
generic_re+='|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}'
email_ok='users\.noreply\.github\.com$|@example\.(com|org|net)$'
private_fail=0
if grep -nE "$generic_re" "$outgoing"; then private_fail=1; fi
if grep -oE '^[^ ]+ [^:]+: |[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' "$outgoing" \
     | awk '/: $/{w=$0; next} {print w $0}' | grep -vE "$email_ok"; then private_fail=1; fi
if [ -f "$PRIVATE_FILE" ]; then
  grep -vE '^[[:space:]]*(#|$)' "$PRIVATE_FILE" > "$private_tmp" || true
  if [ -s "$private_tmp" ] && grep -nE -f "$private_tmp" "$outgoing"; then private_fail=1; fi
  log "local deny list: $(wc -l < "$private_tmp") pattern(s) from $PRIVATE_FILE"
else
  warn "no local deny list at $PRIVATE_FILE; add your machine names, user names and LAN hosts there"
fi
if [ "$private_fail" != 0 ]; then
  die "private info in outgoing history (lines above). Use \$HOME, \${TF_HOST:-localhost} or documentation addresses, and rewrite before publishing."
fi
log "ok: no private info in $(git rev-list --count "$BASE"..HEAD) outgoing commit(s), their messages or looped tags"

# --- upstream contributor checks: lean_check (base vs head, same checker) and pr_check ---
pr_findings=""
for t in tools/zig/lean_check.py tools/zig/lean_new.py tools/pr_check.py; do
  [ -f "$t" ] || die "missing $t; sync from upstream before releasing"
done
lean_dir=$(mktemp -d)
git worktree add -q --detach "$lean_dir/base" "$BASE"
cp tools/zig/lean_check.py "$lean_dir/base/tools/zig/lean_check.py"
(cd "$lean_dir/base" && python3 tools/zig/lean_check.py > "$lean_dir/base.txt" 2>&1 || true)
python3 tools/zig/lean_check.py > "$lean_dir/head.txt" 2>&1 || true
lean_rc=0
lean_out=$(python3 tools/zig/lean_new.py "$lean_dir/base.txt" "$lean_dir/head.txt") || lean_rc=$?
git worktree remove --force "$lean_dir/base"
rm -rf "$lean_dir"
printf '%s\n' "$lean_out"
pr_rc=0
python3 tools/pr_check.py --base "$UPSTREAM_REMOTE/main" || pr_rc=$?
if [ "$lean_rc" != 0 ] || [ "$pr_rc" != 0 ]; then
  pr_findings="$(printf '%s\n' "$lean_out" | tail -1); pr_check exit $pr_rc"
  if [ "$ALLOW_PR_FINDINGS" = 1 ]; then
    warn "lean/pr_check findings recorded in the tag (--allow-pr-findings): $pr_findings"
  else
    die "lean_check or pr_check failed ($pr_findings). Fix them, or pass --allow-pr-findings to record them in a fork-only release."
  fi
else
  log "ok: lean_check zero new findings and pr_check passed"
fi

# --- tracked files ---
if git grep -I -q -F "$PLACEHOLDER_EMAIL" HEAD -- .; then
  log "tracked-file fail: $PLACEHOLDER_EMAIL is present in:"
  git grep -I -l -F "$PLACEHOLDER_EMAIL" HEAD -- . || true
  die "remove $PLACEHOLDER_EMAIL from tracked files before a release"
fi
log "ok: no $PLACEHOLDER_EMAIL in tracked files"

# --- changelog ---
CHANGELOG=docs/looped-adapter-CHANGELOG.md
[ -f "$CHANGELOG" ] || die "missing $CHANGELOG"
if ! grep -q "^## \[$VERSION\]" "$CHANGELOG"; then
  die "$CHANGELOG has no heading '## [$VERSION]'. Add the entry before tagging."
fi
log "ok: $CHANGELOG has ## [$VERSION]"

# --- dependency pins vs fetch script ---
PINS=docs/looped-deps.pins
FETCH=scripts/fetch-looped-deps.sh
SUMS=docs/looped-deps.sha256
[ -f "$PINS" ] && [ -f "$FETCH" ] && [ -f "$SUMS" ] || die "missing $PINS, $FETCH, or $SUMS"

pin_val() { awk -v k="$1" -v f="$2" '$1==k { if(f=="repo")print $2; else if(f=="rev")print $3 }' "$PINS"; }
script_val() {
  # EXPECTED_ADAPTER_REPO=... etc, no spaces around =
  local key=$1
  awk -F= -v k="$key" '$1==k { print $2; found=1 } END { if(!found) exit 1 }' "$FETCH"
}
for pair in ADAPTER_REPO:EXPECTED_ADAPTER_REPO ADAPTER_REV:EXPECTED_ADAPTER_REV BASE_REPO:EXPECTED_BASE_REPO BASE_REV:EXPECTED_BASE_REV; do
  kind_field=${pair%%:*}
  script_key=${pair##*:}
  case $kind_field in
    ADAPTER_REPO) got=$(pin_val adapter repo) ;;
    ADAPTER_REV) got=$(pin_val adapter rev) ;;
    BASE_REPO) got=$(pin_val base repo) ;;
    BASE_REV) got=$(pin_val base rev) ;;
  esac
  want=$(script_val "$script_key") || die "could not read $script_key from $FETCH"
  if [ "$got" != "$want" ]; then
    die "pin mismatch: $kind_field  pins='$got'  $FETCH $script_key='$want'"
  fi
done
# docs/looped-adapter.md should mention both full revisions
for rev in "$(pin_val adapter rev)" "$(pin_val base rev)"; do
  if ! grep -q "$rev" docs/looped-adapter.md; then
    die "docs/looped-adapter.md does not mention pinned revision $rev"
  fi
done
log "ok: dependency pins match $FETCH and are cited in docs/looped-adapter.md"

# --- host tests ---
TESTS=(
  test-flashnext-loop-adapter-host
  test-flashnext-loop-snap-host
  test-flashnext-loop-graphs-host
  test-flashnext-loop-refusal-host
)
# Optional steps, run when present in this checkout.
if [ -f zig/src/families/flashnext/cuda_penalties_test.zig ]; then
  # The exact zig step name may vary; print it if we can find it.
  if grep -q 'test-flashnext-.*penalt' zig/build/*.zig build.zig 2>/dev/null; then
    while IFS= read -r step; do
      TESTS+=("$step")
    done < <(grep -oh 'test-flashnext-[a-z0-9-]*penalt[a-z0-9-]*' zig/build/*.zig build.zig 2>/dev/null | sort -u)
  fi
fi

if [ "$SKIP_TESTS" = 1 ]; then
  warn "skipping host tests (--skip-tests). Would have run:"
  for t in "${TESTS[@]}"; do log "  zig build $t"; done
elif [ "$DRY_RUN" = 1 ]; then
  log "dry-run: not running host tests. Would have run:"
  for t in "${TESTS[@]}"; do log "  zig build $t"; done
  log "Pass --skip-tests on a dry run to hide this list. On a real (non-dry-run) release, tests run unless --skip-tests is set."
else
  command -v zig >/dev/null || die "zig is not on PATH"
  for t in "${TESTS[@]}"; do
    log "running: zig build $t"
    zig build "$t"
  done
  log "ok: host tests passed"
fi

# --- forbidden tag ---
if [ "$VERSION" = "$FORBIDDEN_TAG" ]; then
  die "refusing to create or push the $FORBIDDEN_TAG tag"
fi

# --- would this push be a fast-forward? ---
need_force=0
if git rev-parse --verify "$FORK_REMOTE/$PUSH_BRANCH" >/dev/null 2>&1; then
  if ! git merge-base --is-ancestor "$FORK_REMOTE/$PUSH_BRANCH" HEAD; then
    need_force=1
    log "fork/$PUSH_BRANCH ($(git rev-parse --short=12 "$FORK_REMOTE/$PUSH_BRANCH")) is not an ancestor of HEAD"
    log "a push would require a force update. That is refused unless --allow-force."
  fi
fi
if [ "$need_force" = 1 ] && [ "$ALLOW_FORCE" != 1 ] && [ "$DO_PUSH" = 1 ]; then
  die "refusing a non-fast-forward push to $FORK_REMOTE. Replay new work on top of $FORK_REMOTE/$PUSH_BRANCH, or pass --allow-force only for a coordinated rewrite."
fi
if [ "$need_force" = 1 ] && [ "$ALLOW_FORCE" != 1 ]; then
  warn "this HEAD cannot fast-forward $FORK_REMOTE/$PUSH_BRANCH; --push would be refused"
fi

# --- tag ---
tag_msg="looped-adapter release $VERSION

upstream-base: $BASE
upstream-describe: $(git describe --tags --always "$BASE")
${pr_findings:+pr-checks: $pr_findings (fork-only release, not a PR candidate)
}"
if git rev-parse --verify "refs/tags/$VERSION" >/dev/null 2>&1; then
  existing=$(git rev-parse "$VERSION^{}")
  if [ "$existing" != "$(git rev-parse HEAD)" ]; then
    die "tag $VERSION already exists and points at $existing, not HEAD"
  fi
  log "ok: tag $VERSION already points at HEAD"
  tag_exists=1
else
  tag_exists=0
fi

if [ "$DRY_RUN" = 1 ]; then
  log "dry-run: would create annotated tag $VERSION on $(git rev-parse HEAD) with:"
  printf '%s' "$tag_msg" | sed 's/^/  /'
  if [ "$DO_PUSH" = 1 ]; then
    log "dry-run: would push $PUSH_BRANCH and $VERSION to $FORK_REMOTE only"
  else
    log "dry-run: no push (pass --push on a real run, after the tag exists)"
  fi
  log "ok: dry-run checks finished"
  exit 0
fi

if [ "$tag_exists" = 0 ]; then
  git tag -a "$VERSION" -m "$tag_msg"
  log "created annotated tag $VERSION"
fi

if [ "$DO_PUSH" != 1 ]; then
  log "tag is local only. Re-run with --push to publish $PUSH_BRANCH and $VERSION to $FORK_REMOTE."
  exit 0
fi

# --- push (fork only) ---
log "pushing $PUSH_BRANCH to $FORK_REMOTE (not $UPSTREAM_REMOTE, no pull request)"
if [ "$need_force" = 1 ]; then
  if [ "$ALLOW_FORCE" != 1 ]; then
    die "internal: force push blocked"
  fi
  warn "force-pushing $PUSH_BRANCH to $FORK_REMOTE because --allow-force was set"
  git push --force-with-lease "$FORK_REMOTE" "$PUSH_BRANCH"
else
  git push "$FORK_REMOTE" "$PUSH_BRANCH"
fi
git push "$FORK_REMOTE" "$VERSION"
log "ok: published $PUSH_BRANCH and $VERSION to $FORK_REMOTE"
