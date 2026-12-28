# shellcheck shell=bash
# Sourced by standalone_helpers.sh. Downloads, checksums and cross-process locks.


# ---------------------------------------------------------------------------
# proto_download_gdrive <file_id> <dest>
#
# Download a Google Drive file by ID to <dest>, handling the >100MB
# confirm interstitial (re-submits the hidden-field form to
# drive.usercontent.google.com with cookies preserved). Uses only the standard
# library so it works inside setup.sh subprocesses where
# proto_tools is not on PYTHONPATH.
#
# Example:
#   proto_download_gdrive 1YbTxkn9KuJP2D7U1-6kL1Yimu_4RqSl1 "$CAS_ID_DIR/HMM_sets.tar.gz"
# ---------------------------------------------------------------------------
proto_download_gdrive() {
    python3 -c "
import http.cookiejar, re, sys, urllib.parse, urllib.request

file_id, dest = sys.argv[1], sys.argv[2]
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
response = opener.open(f'https://drive.google.com/uc?export=download&id={file_id}', timeout=30)

if 'text/html' in response.headers.get('Content-Type', ''):
    html = response.read().decode('utf-8', errors='replace')
    action = re.search(r'<form[^>]*action=\"([^\"]+)\"', html)
    fields = dict(re.findall(r'<input type=\"hidden\" name=\"([^\"]+)\" value=\"([^\"]*)\"', html))
    if not action or 'id' not in fields:
        sys.exit(f'Google Drive interstitial for {file_id!r} had no confirm form')
    response = opener.open(f'{action.group(1)}?{urllib.parse.urlencode(fields)}', timeout=30)
    if 'text/html' in response.headers.get('Content-Type', ''):
        sys.exit(f'Google Drive still returning HTML after submitting confirm form for {file_id!r}')

with open(dest, 'wb') as f:
    while True:
        chunk = response.read(8192)
        if not chunk:
            break
        f.write(chunk)
" "$1" "$2"
}


# ---------------------------------------------------------------------------
# proto_sha256 <path>
#
# Print the SHA-256 of a file, or nothing when it is missing. Uses sha256sum on
# Linux and shasum on macOS.
# ---------------------------------------------------------------------------
proto_sha256() {
    [ -f "$1" ] || return 0
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}


# ---------------------------------------------------------------------------
# proto_with_lock [--progress <path>] <lock_file> <command> [args...]
#
# Run <command> (a program or shell function) while holding an exclusive flock on
# <lock_file>, so setup scripts that share a model cache take turns on a download
# instead of writing the same files at once. This works across processes and, on
# the shared filesystems tested (Lustre $SCRATCH and Oak, NFS $HOME), across
# nodes. Returns <command>'s exit status.
#
# Waiting for another holder:
# - With --progress, the waiter watches <path> (a file, directory, or glob, such as
#   the holder's temp file) and keeps waiting while it grows, however long a big
#   download takes. It gives up only after $PROTO_LOCK_STALL_SECONDS (default 600)
#   without any growth, naming the stalled path. The download helpers abort a
#   transfer only once it has received nothing for PROTO_DOWNLOAD_STALL_SECONDS
#   (default 300), never a slow one that is still receiving data, so a stuck holder
#   normally releases the lock before its waiters give up.
# - Without --progress, it waits until the lock is free.
# - $PROTO_LOCK_TIMEOUT_SECONDS (default 0, off) caps the total wait either way.
# - The lock is checked every $PROTO_LOCK_POLL_SECONDS (default 60) at most; it is
#   taken the moment the holder releases it.
#
# Other behavior:
# - The kernel drops the lock when the holder exits, even on kill -9, so a crashed
#   run leaves no stale lock. The 0-byte lock file is kept: deleting it would let
#   two processes lock different inodes.
# - Re-entrant: a <command> that takes the same <lock_file> again (a helper calling
#   a helper) runs without waiting on itself. Different lock files nest normally.
# - <command> runs in a subshell, so variables it sets do not reach the caller.
# - Without flock(1) (macOS), <command> runs unlocked, as before locking existed.
#
# Name lock files like standalone_helpers' Python ones, ".<file>.download.lock"
# beside a file or ".<dir>.extract.lock" beside a directory, so bash and Python
# callers for the same target wait for each other.
#
# Example:
#   proto_with_lock --progress "${WEIGHTS_DIR}/params" \
#       "${WEIGHTS_DIR}/.params.extract.lock" _fetch_params
# ---------------------------------------------------------------------------
proto_with_lock() {
    local progress=""
    if [ "${1:-}" = "--progress" ]; then
        progress="$2"
        shift 2
    fi
    local lock="$1"
    shift
    case ":${_PROTO_HELD_LOCKS:-}:" in
        *":${lock}:"*)
            "$@"
            return
            ;;
    esac
    mkdir -p "$(dirname "$lock")"
    if ! command -v flock >/dev/null 2>&1; then
        "$@"
        return
    fi
    # fd 199 rather than a low number a setup.sh might already use; each nested
    # call's subshell gets its own, so an outer lock stays held
    (
        _proto_wait_for_lock 199 "$lock" "$progress" || exit 1
        export _PROTO_HELD_LOCKS="${_PROTO_HELD_LOCKS:+${_PROTO_HELD_LOCKS}:}${lock}"
        "$@"
    ) 199>>"$lock"
}


# Take the flock on <fd> (open on <lock>), waiting as proto_with_lock describes.
_proto_wait_for_lock() {
    local fd="$1" lock="$2" progress="$3"
    local poll="${PROTO_LOCK_POLL_SECONDS:-60}" stall="${PROTO_LOCK_STALL_SECONDS:-600}"
    local cap="${PROTO_LOCK_TIMEOUT_SECONDS:-0}"
    local waited=0 idle=0 chunk last="" now

    flock -x -n "$fd" && return 0
    echo "Waiting for another process to finish with $(basename "$lock")..."
    while :; do
        chunk="$poll"
        if [ "$cap" -gt 0 ] && [ $((cap - waited)) -lt "$chunk" ]; then
            chunk=$((cap - waited))
        fi
        if [ "$chunk" -gt 0 ] && flock -x -w "$chunk" "$fd"; then
            return 0
        fi
        waited=$((waited + chunk))
        if [ "$cap" -gt 0 ] && [ "$waited" -ge "$cap" ]; then
            echo "ERROR: timed out after ${waited}s waiting for lock ${lock}" >&2
            return 1
        fi
        [ -n "$progress" ] || continue
        now="$(_proto_progress_size "$progress")"
        if [ "$now" != "$last" ]; then
            last="$now"
            idle=0
        else
            idle=$((idle + chunk))
        fi
        if [ "$idle" -ge "$stall" ]; then
            echo "ERROR: gave up waiting for lock ${lock}: ${progress} made no progress for ${idle}s" \
                "(the holder may be stuck; raise PROTO_LOCK_STALL_SECONDS to wait longer)" >&2
            return 1
        fi
    done
}


# Print the total size of whatever <pattern> (a file, directory, or glob) matches,
# so a waiter can tell whether the lock holder is still writing.
_proto_progress_size() {
    local path total=0 size
    while IFS= read -r path; do
        if [ -d "$path" ]; then
            size="$(du -sk "$path" 2>/dev/null | cut -f1)"
        else
            size="$(wc -c < "$path" 2>/dev/null)"
        fi
        total=$((total + ${size:-0}))
    done < <(compgen -G "$1")
    echo "$total"
}


# Remove temp files a killed earlier download of <dest> left behind. Only call it
# while holding <dest>'s lock: no other downloader of <dest> can be running then.
_proto_remove_stale_temps() {
    local dest="$1" stale
    for stale in "$(dirname "$dest")/.$(basename "$dest")".*.tmp; do
        [ -e "$stale" ] && rm -f "$stale"
    done
    return 0
}


# ---------------------------------------------------------------------------
# proto_download_verified <url> <dest> <sha256>
#
# Download <url> to <dest>, verifying against <sha256>. A file already at <dest>
# is kept only when its digest matches, so a truncated or altered download is
# re-fetched instead of being trusted for merely existing. The transfer lands in
# a temp file of this process's own that is moved into place only once it
# matches, so an interrupted run never leaves something that looks finished.
# Concurrent callers for the same <dest> (two setups sharing a model cache) take
# turns under proto_with_lock, so one downloads and the rest find it verified.
# Returns nonzero if the freshly downloaded file does not match, which aborts a
# `set -e` setup.sh.
#
# Example:
#   proto_download_verified "$URL" "$WEIGHTS_DIR/model.pth" "$MODEL_SHA256"
#
# Reference: tools/structure_scoring/metal3d/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_download_verified() {
    local dest="$2" expected="$3"
    # A verified file needs no lock, so read-only caches keep working
    if [ "$(proto_sha256 "$dest")" = "$expected" ]; then
        echo "$(basename "$dest") already present and verified."
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    proto_with_lock --progress "$(dirname "$dest")/.$(basename "$dest").*.tmp" \
        "$(dirname "$dest")/.$(basename "$dest").download.lock" _proto_download_verified_locked "$@"
}

_proto_download_verified_locked() {
    local url="$1" dest="$2" expected="$3"
    local actual tmp

    actual="$(proto_sha256 "$dest")"
    if [ "$actual" = "$expected" ]; then
        echo "$(basename "$dest") already present and verified."
        return 0
    fi
    if [ -n "$actual" ]; then
        echo "$(basename "$dest") failed checksum verification; re-downloading."
    fi

    echo "Downloading $(basename "$dest")..."
    _proto_remove_stale_temps "$dest"
    tmp="$(mktemp "$(dirname "$dest")/.$(basename "$dest").XXXXXX.tmp")"
    # Retry transient failures: some upstream CDNs drop large transfers intermittently
    if ! curl -fsSL --retry 5 --retry-delay 10 --retry-all-errors \
        --speed-limit 1 --speed-time "${PROTO_DOWNLOAD_STALL_SECONDS:-300}" -o "$tmp" "$url"; then
        rm -f "$tmp"
        echo "ERROR: failed to download ${url}" >&2
        return 1
    fi
    actual="$(proto_sha256 "$tmp")"
    if [ "$actual" != "$expected" ]; then
        rm -f "$tmp"
        echo "ERROR: checksum mismatch for ${url} (expected ${expected}, got ${actual})" >&2
        return 1
    fi
    mv -f "$tmp" "$dest"
}

# ---------------------------------------------------------------------------
# proto_is_truncated_zip <path>
#
# Succeed when <path> starts like a zip archive but has no end-of-central-directory
# record, i.e. the download was cut off (torch reports this at load time as
# "failed finding central directory"). Torch checkpoints (.pt, .ckpt) and .npz
# files are zip archives; other formats (legacy torch pickles, tarballs) never
# match, so they are not mistaken for truncated files.
# ---------------------------------------------------------------------------
proto_is_truncated_zip() {
    python3 -c "
import sys, zipfile
with open(sys.argv[1], 'rb') as f:
    looks_like_zip = f.read(4) == b'PK\x03\x04'
sys.exit(0 if looks_like_zip and not zipfile.is_zipfile(sys.argv[1]) else 1)
" "$1"
}


# ---------------------------------------------------------------------------
# proto_download <url> <dest>
#
# Download <url> to <dest> when no checksum is published (prefer
# proto_download_verified when one is). The transfer lands in a temp file of this
# process's own that is moved into place only once curl succeeds, so an
# interrupted run never leaves something that looks finished. An existing <dest>
# is kept unless it is empty or a truncated zip-format checkpoint (see
# proto_is_truncated_zip), which is re-downloaded. Concurrent callers for the same
# <dest> take turns under proto_with_lock. A failed transfer is retried 5 times;
# each retry rewrites the temp file from the start. Returns nonzero on a failed
# download, which aborts a `set -e` setup.sh.
#
# Example:
#   proto_download "${REPO_BASE}/fampnn_0_3.pt" "${WEIGHTS_DIR}/fampnn_0_3.pt"
# ---------------------------------------------------------------------------
proto_download() {
    local dest="$2"
    # A complete file needs no lock, so read-only caches keep working
    if [ -s "$dest" ] && ! proto_is_truncated_zip "$dest"; then
        echo "$(basename "$dest") already present."
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    proto_with_lock --progress "$(dirname "$dest")/.$(basename "$dest").*.tmp" \
        "$(dirname "$dest")/.$(basename "$dest").download.lock" _proto_download_locked "$@"
}

_proto_download_locked() {
    local url="$1" dest="$2"
    local tmp

    if [ -s "$dest" ] && ! proto_is_truncated_zip "$dest"; then
        echo "$(basename "$dest") already present."
        return 0
    fi
    if [ -e "$dest" ]; then
        echo "$(basename "$dest") is incomplete; re-downloading."
    fi

    echo "Downloading $(basename "$dest")..."
    _proto_remove_stale_temps "$dest"
    tmp="$(mktemp "$(dirname "$dest")/.$(basename "$dest").XXXXXX.tmp")"
    if ! curl -fsSL --retry "${_PROTO_DOWNLOAD_RETRIES:-5}" --retry-delay "${_PROTO_DOWNLOAD_RETRY_DELAY:-10}" \
        --retry-all-errors --speed-limit 1 --speed-time "${PROTO_DOWNLOAD_STALL_SECONDS:-300}" -o "$tmp" "$url"; then
        rm -f "$tmp"
        echo "ERROR: failed to download ${url}" >&2
        return 1
    fi
    mv -f "$tmp" "$dest"
}


# ---------------------------------------------------------------------------
# proto_record_files <dir> [marker]
# proto_recorded_files_complete <dir> [marker]
#
# Mark <dir> complete by listing the files it holds in <dir>/<marker> (default
# .proto_complete), and check that every listed file is still there. A marker
# that only says "done" outlives the files a scratch purge deletes; this one is
# trusted only alongside them. Same format and the same files as Python
# record_files / missing_recorded_files in standalone_helpers.completeness:
# dotfiles, dot-directories, and in-progress downloads (*.incomplete, *.lock,
# *.tmp) are not recorded. A <dir> with no files to record (a download that
# fetched nothing) fails proto_record_files and gets no marker.
#
# Example:
#   proto_recorded_files_complete "$DEST" || { build "$DEST" && proto_record_files "$DEST"; }
# ---------------------------------------------------------------------------
proto_record_files() {
    local dir="$1" marker="${2:-.proto_complete}"
    (cd "$dir" && find . -type f ! -path '*/.*' ! -name '*.incomplete' ! -name '*.lock' ! -name '*.tmp' \
        | sed 's|^\./||' | sort) > "${dir}/${marker}.tmp"
    if [ ! -s "${dir}/${marker}.tmp" ]; then
        rm -f "${dir}/${marker}.tmp"
        echo "ERROR: ${dir} holds no files to record" >&2
        return 1
    fi
    mv -f "${dir}/${marker}.tmp" "${dir}/${marker}"
}

proto_recorded_files_complete() {
    local dir="$1" marker="${2:-.proto_complete}" path
    [ -s "${dir}/${marker}" ] || return 1
    while IFS= read -r path; do
        [ -z "$path" ] || [ -e "${dir}/${path}" ] || return 1
    done < "${dir}/${marker}"
}


# ---------------------------------------------------------------------------
# proto_download_archive <url> <dest_dir> [tar_flags...]
#
# Stream the tar archive at <url> into <dest_dir> and record its files with
# proto_record_files, which happens only after curl and tar both succeed and
# the extraction holds files; one that holds none counts as a failed attempt. An
# extraction that is partial, or lost files since (a scratch purge), is
# extracted again from scratch. Concurrent callers for the same <dest_dir> take
# turns under proto_with_lock, so one extracts and the rest find it complete. A
# failed attempt is retried 5 times, each from an emptied <dest_dir>, since curl
# cannot retry mid-stream without feeding tar a restarted archive. Extra
# arguments go to tar (e.g. -z for .tar.gz).
#
# Example:
#   proto_download_archive "$AF2_PARAMS_URL" "${WEIGHTS_DIR}/params"
# ---------------------------------------------------------------------------
proto_download_archive() {
    local dest_dir="$2"
    # A completed extraction needs no lock, so read-only caches keep working
    if proto_recorded_files_complete "$dest_dir"; then
        echo "$(basename "$dest_dir") already present."
        return 0
    fi
    mkdir -p "$(dirname "$dest_dir")"
    proto_with_lock --progress "$dest_dir" \
        "$(dirname "$dest_dir")/.$(basename "$dest_dir").extract.lock" _proto_download_archive_locked "$@"
}

_proto_download_archive_locked() {
    local url="$1" dest_dir="$2"
    shift 2

    if proto_recorded_files_complete "$dest_dir"; then
        echo "$(basename "$dest_dir") already present."
        return 0
    fi

    local attempt retries="${_PROTO_DOWNLOAD_RETRIES:-5}"
    for ((attempt = 0; attempt <= retries; attempt++)); do
        echo "Downloading and extracting $(basename "$url")..."
        # Whatever is there is a partial or purged earlier extraction
        rm -rf "$dest_dir"
        mkdir -p "$dest_dir"
        if (set -o pipefail; curl -fsSL --speed-limit 1 --speed-time "${PROTO_DOWNLOAD_STALL_SECONDS:-300}" "$url" | tar -x -C "$dest_dir" "$@") \
            && proto_record_files "$dest_dir"; then
            return 0
        fi
        if [ "$attempt" -lt "$retries" ]; then
            echo "Download or extraction of ${url} failed; retrying ($((attempt + 1))/${retries})..." >&2
            sleep "${_PROTO_DOWNLOAD_RETRY_DELAY:-10}"
        fi
    done
    echo "ERROR: failed to download or extract ${url}" >&2
    return 1
}
