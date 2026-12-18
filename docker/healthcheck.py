import os
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def main() -> int:
    token_file = os.environ.get("LRE_API_AUTH_TOKEN_FILE")
    if not token_file:
        return 1
    try:
        token = Path(token_file).read_text(encoding="utf-8").strip()
        request = Request(
            "http://127.0.0.1:8000/health",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urlopen(request, timeout=3) as response:
            return 0 if response.status == 200 else 1
    except (OSError, URLError, ValueError):
        return 1


if __name__ == "__main__":
    sys.exit(main())
