# HPC to Box Uploader

High-performance async uploader that transfers files from HPC storage to Box using multiple app users for parallel rate-limited throughput.

## How It Works

- Creates independent Box clients per app user, each with its own JWTAuth and rate-limit bucket
- Uses interval-based dispatch to pace actual network requests (not task scheduling)
- Chunked upload for files >= 20 MB, stream upload otherwise
- Prefetches existing Box files to skip already-uploaded content
- Handles 429 rate-limit responses with exponential backoff

## Prerequisites

```bash
pip install 'boxsdk[jwt]' aiohttp tqdm
```

You also need:
- A Box JWT app with `config.json` in the project root
- App users created via `create_app_users.py` producing `app_users.json`

## Configuration

Edit the values at the top of `upload.py`:

| Variable | Description |
|----------|-------------|
| `FOLDER_ID` | Target Box folder ID |
| `BASE_DIR` | Local dataset root directory |
| `DATASETS` | List of dataset directory names to upload |
| `UPLOADS_PER_USER_PER_SEC` | Upload rate per user (default: 3.5, Box limit: 4) |
| `MAX_CONCURRENT_PER_USER` | Concurrent uploads per user (default: 6) |

## Usage

```bash
python upload.py
```
