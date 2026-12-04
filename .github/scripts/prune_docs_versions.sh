#!/usr/bin/env bash
# =============================================================================
#  prune_docs_versions.sh: keep the documentation of the latest versions only
#  on the gh-pages branch. Run by the Documentation workflow after a deployment.
#
#      prune_docs_versions.sh [KEEP]          # KEEP defaults to 3
#
#  DocumenterVitepress writes one full copy of the site per minor version
#  (v0.4, v0.5, …) beside `dev` and `stable`. GitHub Pages deploys the whole
#  branch within ten minutes; past about a gigabyte the deployment times out
#  and the site stays on its previous state.
#
#  The script keeps `dev`, `stable` and the KEEP highest `vX.Y` folders, removes
#  the others and their lines of `versions.js`, and pushes with the deploy key
#  of the documentation (DOCUMENTER_KEY), or with GITHUB_TOKEN when there is
#  none. The clone is sparse and without blobs: only `versions.js` is fetched.
#
#  PRUNE_DRY_RUN=1 prints what would be removed and pushes nothing. A push that
#  another deployment overtook is retried; a failure is reported as a warning,
#  since the next run prunes again.
# =============================================================================
set -euo pipefail

keep=${1:-3}
repo=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is not set}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [[ -n ${DOCUMENTER_KEY:-} ]]; then
    echo "$DOCUMENTER_KEY" | base64 --decode > "$work/key"
    chmod 600 "$work/key"
    export GIT_SSH_COMMAND="ssh -i $work/key -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
    url=git@github.com:$repo.git
elif [[ -n ${GITHUB_TOKEN:-} ]]; then
    url=https://x-access-token:$GITHUB_TOKEN@github.com/$repo.git
else
    url=https://github.com/$repo.git
fi

prune() {
    rm -rf "$work/pages"
    git clone -q --depth 1 --filter=blob:none --sparse --branch gh-pages "$url" "$work/pages"
    cd "$work/pages"
    local versions total remove
    mapfile -t versions < <(git ls-tree -d --name-only HEAD | grep -E '^v[0-9]+\.[0-9]+$' | sort -t. -k1.2,1n -k2,2n)
    total=${#versions[@]}
    if ((total <= keep)); then
        echo "$total version folders, nothing to remove (keeping $keep)"
        return 0
    fi
    remove=("${versions[@]:0:total-keep}")
    echo "keeping ${versions[*]:total-keep}"
    echo "removing ${remove[*]}"
    [[ -n ${PRUNE_DRY_RUN:-} ]] && return 0
    git rm -rq --sparse "${remove[@]}"
    for v in "${remove[@]}"; do
        sed -i "/\"${v//./\\.}\",/d" versions.js
    done
    git add versions.js
    git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
        commit -q -m "Keep the documentation of the latest $keep versions"
    git push -q origin gh-pages
}

# The subshell is not the condition of an `if`, so that `set -e` stops it at
# the first command that fails.
for attempt in 1 2 3; do
    set +e
    (set -e; prune)
    status=$?
    set -e
    ((status == 0)) && exit 0
    echo "attempt $attempt failed"
    sleep 10
done
echo "::warning::the old documentation versions were not removed from gh-pages; the next run tries again"
