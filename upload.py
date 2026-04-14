"""
High-performance async Box uploader.

Uploads files from a local directory tree to Box using multiple app users
for parallel rate-limited throughput.

Rate limit strategy:
  - Box limit: 4 uploads/sec/user. We use 3.5/sec/user with headroom.
  - Each app user gets its own JWTAuth + Client (separate rate-limit buckets).
  - Interval-based dispatch paces actual network requests, not task scheduling.
  - Chunked upload for files >= 20 MB; simple upload_stream otherwise.

Prerequisites:
    pip install 'boxsdk[jwt]' aiohttp tqdm
    Run create_app_users.py first to produce app_users.json.
"""

import os
import json
import time
import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

try:
    from boxsdk import Client, JWTAuth
    from boxsdk.exception import BoxAPIException
    from boxsdk.object.collaboration import CollaborationRole
    from tqdm import tqdm
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    print("Missing packages! Run: pip install 'boxsdk[jwt]' aiohttp tqdm")
    exit(1)

# Patch requests connection pool size to handle concurrent uploads.
# Default urllib3 pool (10 connections) causes "Connection pool is full"
# warnings under high concurrency.
_POOL_CONNECTIONS = 100
_POOL_MAXSIZE     = 100

_orig_session_init = requests.Session.__init__

def _patched_session_init(self, *args, **kwargs):
    _orig_session_init(self, *args, **kwargs)
    adapter = HTTPAdapter(pool_connections=_POOL_CONNECTIONS, pool_maxsize=_POOL_MAXSIZE)
    self.mount('https://', adapter)
    self.mount('http://', adapter)

requests.Session.__init__ = _patched_session_init

# Rate limit approach: token-bucket paces task STARTS, but Box counts request
# ARRIVALS. With high latency, many tokens issue at once and all hit Box
# within ~1s, triggering 429s. Solution: interval-based dispatch that paces
# actual network requests per user.

# ========================= CONFIGURATION =========================
CONFIG_PATH    = "config.json"
APP_USERS_PATH = "app_users.json"
FOLDER_ID      = "0"                      # Replace with your Box folder ID
BASE_DIR       = "/data/sample_dataset"    # Replace with your local dataset root

# Rate: uploads dispatched per second, per user (Box limit is 4/sec).
UPLOADS_PER_USER_PER_SEC = 3.5
DISPATCH_INTERVAL        = 1.0 / UPLOADS_PER_USER_PER_SEC

# Concurrency: in-flight uploads per user. High concurrency causes TCP
# congestion on HPC networks; keep moderate to maintain low latency.
MAX_CONCURRENT_PER_USER  = 6

UPLOAD_BATCH_SIZE        = 500   # Process in batches to avoid scheduler flood
RETRY_ATTEMPTS           = 5
BOX_PAGE_SIZE            = 1000
CHUNKED_THRESHOLD_BYTES  = 20 * 1024 * 1024   # 20 MB - Box recommended minimum

DATASETS = [
    "sample_dataset_2024",
]
# =================================================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)
# Silence noisy libraries - only our logs + warnings from others
logging.getLogger('boxsdk').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)
logging.getLogger('requests').setLevel(logging.WARNING)


# -- Per-user client with independent JWTAuth and rate-limit dispatch ----------

class AppUserClient:
    """Wraps a Box Client with interval-based upload dispatch.

    Each instance gets its own JWTAuth with user= set, giving Box separate
    per-user rate-limit buckets. JWTAuth construction is offline (lazy token
    fetch on first API call), so pool construction has zero network activity.

    Why not as_user(): shares the service account's OAuth token, so all calls
    share one rate-limit bucket, defeating the multi-user pool.

    Why not authenticate_user() at init: makes an eager network call that
    fails on HPC nodes with restricted outbound connectivity at job start.
    """

    def __init__(self, user_info: dict, config_path: str):
        self.user_id = user_info["id"]
        self.name    = user_info["name"]
        self.login   = user_info["login"]

        # Read config (file I/O only, no network)
        with open(config_path) as f:
            settings = json.load(f)
        box_s    = settings['boxAppSettings']
        auth_cfg = box_s['appAuth']

        # Build a service client to get a User proxy (constructors make no API calls)
        _svc_auth   = JWTAuth.from_settings_file(config_path)
        _svc_client = Client(_svc_auth)
        user_proxy  = _svc_client.user(user_id=self.user_id)

        # Per-user JWTAuth with user= set. Token is minted lazily on first API call.
        user_auth = JWTAuth(
            client_id                  = box_s['clientID'],
            client_secret              = box_s['clientSecret'],
            enterprise_id              = settings['enterpriseID'],
            user                       = user_proxy,
            jwt_key_id                 = auth_cfg['publicKeyID'],
            rsa_private_key_data       = auth_cfg['privateKey'].encode(),
            rsa_private_key_passphrase = auth_cfg['passphrase'].encode(),
        )
        # Do not call authenticate_user() here -- eager network call fails on HPC.

        self.client = Client(user_auth)
        self.sem = asyncio.Semaphore(MAX_CONCURRENT_PER_USER)
        self._dispatch_lock    = asyncio.Lock()
        self._last_dispatch    = 0.0
        self._consecutive_429s = 0

    async def wait_for_dispatch_slot(self):
        """Wait until DISPATCH_INTERVAL has elapsed since the last upload dispatch."""
        async with self._dispatch_lock:
            now = time.monotonic()
            elapsed = now - self._last_dispatch
            if elapsed < DISPATCH_INTERVAL:
                await asyncio.sleep(DISPATCH_INTERVAL - elapsed)
            self._last_dispatch = time.monotonic()


def build_user_pool(config_path: str, app_users_path: str) -> list:
    with open(app_users_path) as f:
        app_users = json.load(f)
    if not app_users:
        raise RuntimeError(f"No app users in {app_users_path}. Run create_app_users.py first.")

    pool = []
    print(f"Building client pool from {len(app_users)} app users:")
    print(f"  Connection pool: {_POOL_CONNECTIONS} connections, {_POOL_MAXSIZE} per host")
    print(f"  Auth: per-user JWTAuth (lazy token fetch - no network at startup)")
    for u in app_users:
        auc = AppUserClient(u, config_path)
        pool.append(auc)
        print(f"  [OK] {u['name']}  id={u['id']}")
    return pool


# -- Folder helpers (sync, run in executor) -----------------------------------

def _create_or_get_subfolder_sync(client, parent_folder, name: str):
    try:
        return parent_folder.create_subfolder(name)
    except BoxAPIException as e:
        if e.status == 409:
            for item in parent_folder.get_items(limit=1000, fields=["name", "type", "id"]):
                if item.type == "folder" and item.name == name:
                    # Re-wrap with client.folder() to ensure proper auth session
                    return client.folder(item.object_id)
        raise


class FolderCache:
    """Thread-safe cache of Box folder IDs, keyed by path.

    Stores IDs rather than folder objects so any client can re-wrap them,
    ensuring each user's API calls use their own auth and rate-limit bucket.
    """

    def __init__(self):
        self._cache: dict = {}   # path_key -> folder_id (str)
        self._lock = threading.Lock()

    def get(self, key) -> Optional[str]:
        return self._cache.get(key)

    def set(self, key, folder_id: str):
        with self._lock:
            self._cache[key] = folder_id

    def get_or_create_sync(self, client, parent_folder, parts: list, base_key: str = ""):
        current_folder = parent_folder
        current_key    = base_key
        for part in parts:
            next_key  = f"{current_key}/{part}" if current_key else part
            cached_id = self.get(next_key)
            if cached_id:
                current_folder = client.folder(cached_id)
                current_key    = next_key
                continue
            with self._lock:
                cached_id = self._cache.get(next_key)
                if cached_id:
                    current_folder = client.folder(cached_id)
                    current_key    = next_key
                    continue
                folder = _create_or_get_subfolder_sync(client, current_folder, part)
                self._cache[next_key] = folder.object_id
                current_folder = folder
                current_key    = next_key
        return current_folder


# -- Prefetch existing Box files ---------------------------------------------

def prefetch_existing_files(client, dataset_folder, folder_cache: FolderCache, base_key: str) -> dict:
    result: dict = {}

    def _walk(folder, rel_path: str):
        files = set()
        subfolders = []
        offset = 0
        while True:
            items = list(folder.get_items(
                limit=BOX_PAGE_SIZE, offset=offset, fields=["name", "type", "id"]
            ))
            if not items:
                break
            for item in items:
                if item.type == "file":
                    files.add(item.name)
                elif item.type == "folder":
                    subfolders.append(item)
            if len(items) < BOX_PAGE_SIZE:
                break
            offset += BOX_PAGE_SIZE

        result[rel_path or "."] = files
        for sub in subfolders:
            child_path = f"{rel_path}/{sub.name}" if rel_path else sub.name
            cache_key  = f"{base_key}/{child_path}" if base_key else child_path
            folder_cache.set(cache_key, sub.object_id)
            child_folder = client.folder(sub.id)
            _walk(child_folder, child_path)

    _walk(dataset_folder, "")
    return result


# -- Upload a single file (async, runs sync Box SDK in executor) --------------

async def upload_one_file(
    auc: AppUserClient,
    target_folder,
    file_path: str,
    file_name: str,
    loop: asyncio.AbstractEventLoop,
    executor: ThreadPoolExecutor,
) -> bool:
    """Upload one file. Chunked upload for >= 20 MB, stream upload otherwise.

    Runs the blocking Box SDK call in a thread pool to keep the event loop free.
    """
    file_size = os.path.getsize(file_path)

    def _do_upload():
        if file_size >= CHUNKED_THRESHOLD_BYTES:
            # Chunked upload: Box SDK handles parallel part uploads internally
            uploader = target_folder.get_chunked_uploader(file_path, file_name=file_name)
            try:
                uploader.start()
            except Exception:
                uploader.resume()
        else:
            with open(file_path, "rb") as f:
                target_folder.upload_stream(f, file_name)

    delay = 2.0
    for attempt in range(RETRY_ATTEMPTS):
        try:
            async with auc.sem:
                await auc.wait_for_dispatch_slot()
                await loop.run_in_executor(executor, _do_upload)
            auc._consecutive_429s = 0
            return True
        except BoxAPIException as e:
            if e.status == 409:
                return True
            if e.status == 429:
                auc._consecutive_429s += 1
                retry_after = float(e.headers.get("retry-after", delay))
                if auc._consecutive_429s > 3:
                    retry_after = max(retry_after, 10.0)
                logger.warning(f"[429] {file_name} user={auc.name} "
                               f"attempt={attempt+1}/{RETRY_ATTEMPTS} "
                               f"consecutive_429s={auc._consecutive_429s} "
                               f"retry_after={retry_after:.1f}s")
                await asyncio.sleep(retry_after)
                delay = min(delay * 2, 60)
            elif e.status >= 500:
                logger.warning(f"[5xx] {file_name} user={auc.name} "
                               f"status={e.status} attempt={attempt+1}/{RETRY_ATTEMPTS}")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
            else:
                logger.error(f"[FAIL] {file_name} user={auc.name} "
                             f"status={e.status}: {e.message}")
                return False
        except Exception as e:
            logger.warning(f"[EXC] {file_name} user={auc.name} "
                           f"attempt={attempt+1}/{RETRY_ATTEMPTS}: {type(e).__name__}: {e}")
            if attempt < RETRY_ATTEMPTS - 1:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
            else:
                logger.error(f"[GAVEUP] {file_name} user={auc.name}: {e}")
                return False

    return False


# -- Process one dataset ------------------------------------------------------

async def process_dataset(
    dataset_name: str,
    box_folder,
    primary_client,
    user_pool: list,
    loop: asyncio.AbstractEventLoop,
    executor: ThreadPoolExecutor,
):
    local_upload_dir = os.path.join(BASE_DIR, dataset_name)
    if not os.path.exists(local_upload_dir):
        print(f"\n[SKIP] {local_upload_dir} not found")
        return

    print(f"\n{'='*60}\nProcessing: {dataset_name}\n{'='*60}")

    # Phase 1: get/create dataset folder
    print("[Phase 1] Setting up Box subfolder...")
    dataset_folder = await loop.run_in_executor(
        executor,
        lambda: _create_or_get_subfolder_sync(primary_client, box_folder, dataset_name)
    )
    base_key = dataset_name

    # Phase 2: scan local
    print("[Phase 2] Scanning local directory...")
    t0 = time.time()
    all_files = []
    for root, _, filenames in os.walk(local_upload_dir):
        for fn in filenames:
            fp = os.path.join(root, fn)
            rp = os.path.relpath(fp, local_upload_dir)
            all_files.append((fp, rp))
    print(f"  {len(all_files)} files found in {time.time()-t0:.1f}s")
    if not all_files:
        print("  Nothing to upload.")
        return

    # Phase 3: prefetch existing Box files
    print("[Phase 3] Prefetching existing Box files...")
    t0 = time.time()
    folder_cache = FolderCache()
    folder_cache.set(base_key, dataset_folder.object_id)
    existing = await loop.run_in_executor(
        executor,
        lambda: prefetch_existing_files(primary_client, dataset_folder, folder_cache, base_key)
    )
    total_existing = sum(len(v) for v in existing.values())
    print(f"  {total_existing} existing files indexed in {time.time()-t0:.1f}s")

    # Phase 4: filter already-uploaded
    to_upload = [
        (fp, rp) for fp, rp in all_files
        if os.path.basename(fp) not in existing.get(os.path.dirname(rp) or ".", set())
    ]
    print(f"  Skipping {len(all_files)-len(to_upload)} already uploaded, "
          f"{len(to_upload)} new files to upload")
    if not to_upload:
        print(f"All files already uploaded for {dataset_name}")
        return

    # Phase 5: pre-create subdirectories (serial, once)
    print("[Phase 5] Pre-creating missing Box subfolders...")
    needed_dirs = sorted(set(
        os.path.dirname(rp).replace("\\", "/")
        for _, rp in to_upload
        if os.path.dirname(rp)
    ))
    for rel_dir in needed_dirs:
        parts = rel_dir.split("/")
        await loop.run_in_executor(
            executor,
            lambda p=parts: folder_cache.get_or_create_sync(
                primary_client, dataset_folder, p, base_key
            )
        )
    print(f"  {len(needed_dirs)} subdirectories ready")

    # Phase 6: async parallel upload
    n_users = len(user_pool)
    print(f"[Phase 6] Uploading {len(to_upload)} files | "
          f"{n_users} app users x {UPLOADS_PER_USER_PER_SEC} uploads/sec "
          f"= theoretical {n_users * UPLOADS_PER_USER_PER_SEC} uploads/sec ceiling")

    t0 = time.time()
    success = failed = 0
    pbar = tqdm(total=len(to_upload), unit="file", dynamic_ncols=True, desc=dataset_name)

    async def _upload_task(idx: int, fp: str, rp: str):
        nonlocal success, failed
        auc = user_pool[idx % n_users]
        rel_dir = os.path.dirname(rp).replace("\\", "/")
        file_name = os.path.basename(fp)

        # Resolve target folder from cache (already pre-created in Phase 5)
        if rel_dir:
            parts = rel_dir.split("/")
            target_folder = await loop.run_in_executor(
                executor,
                lambda p=parts: folder_cache.get_or_create_sync(
                    auc.client, dataset_folder, p, base_key
                )
            )
        else:
            target_folder = dataset_folder

        ok = await upload_one_file(auc, target_folder, fp, file_name, loop, executor)
        if ok:
            success += 1
        else:
            failed += 1
        pbar.update(1)

    # Batched scheduling: creating many tasks at once overwhelms the
    # event loop scheduler. Process in batches of UPLOAD_BATCH_SIZE.
    for batch_start in range(0, len(to_upload), UPLOAD_BATCH_SIZE):
        batch = to_upload[batch_start : batch_start + UPLOAD_BATCH_SIZE]
        tasks = [
            asyncio.ensure_future(_upload_task(batch_start + i, fp, rp))
            for i, (fp, rp) in enumerate(batch)
        ]
        await asyncio.gather(*tasks)
    pbar.close()

    elapsed = time.time() - t0
    rate = len(to_upload) / elapsed if elapsed > 0 else 0
    print(f"Done: {success} uploaded, {failed} failed -- "
          f"{rate:.1f} files/sec ({elapsed:.0f}s)")


# -- Collaboration setup -----------------------------------------------------

def setup_collaborations(primary_client, box_folder, user_pool: list):
    """Grant each app user EDITOR access to the root Box folder.

    App users are separate Box identities with no visibility into service
    account content by default. Adding a collaboration grants write access
    and cascades to all subfolders. Idempotent across re-runs.
    """
    print(f"\n[Setup] Granting EDITOR collaboration to {len(user_pool)} app users "
          f"on folder {box_folder.object_id}...")
    for auc in user_pool:
        try:
            user = primary_client.user(user_id=auc.user_id)
            box_folder.collaborate(user, CollaborationRole.EDITOR)
            print(f"  [OK] Collaborated: {auc.name}")
        except BoxAPIException as e:
            if e.status in (400, 409) and 'already_collaborator' in (e.code or ''):
                print(f"  [OK] Already collaborator: {auc.name} (skipping)")
            else:
                logger.error(f"  [FAIL] Failed to collaborate {auc.name}: "
                             f"status={e.status} message={e.message}")
                raise
    print("[Setup] Collaboration setup complete.\n")


# -- Main ---------------------------------------------------------------------

async def async_main():
    print("=" * 60)
    print("Box Parallel Upload  (async + multi-app-user)")
    print("=" * 60)

    for path in (CONFIG_PATH, APP_USERS_PATH):
        if not os.path.exists(path):
            print(f"ERROR: '{path}' not found!")
            exit(1)

    user_pool = build_user_pool(CONFIG_PATH, APP_USERS_PATH)
    print(f"\n{len(user_pool)} independent app-user clients ready\n")

    # Service account client for folder setup and prefetch
    primary_auth   = JWTAuth.from_settings_file(CONFIG_PATH)
    primary_client = Client(primary_auth)

    try:
        box_folder = primary_client.folder(FOLDER_ID)
        box_folder.get()
    except BoxAPIException as e:
        print(f"Error accessing Box folder {FOLDER_ID}: {e}")
        exit(1)

    setup_collaborations(primary_client, box_folder, user_pool)

    loop = asyncio.get_event_loop()
    max_threads = len(user_pool) * MAX_CONCURRENT_PER_USER + 4
    executor = ThreadPoolExecutor(max_workers=max_threads)

    for dataset_name in DATASETS:
        await process_dataset(
            dataset_name, box_folder, primary_client,
            user_pool, loop, executor
        )

    print("\n" + "=" * 60)
    print("All upload operations complete.")
    print("=" * 60)
    executor.shutdown(wait=False)


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()