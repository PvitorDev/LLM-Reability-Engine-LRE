import argparse
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    parser = argparse.ArgumentParser(description="Call a running LRE Standalone API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    path = "/generate/stream" if args.stream else "/generate"
    payload: dict[str, object] = {
        "provider": args.provider,
        "messages": [{"role": "user", "content": args.prompt}],
    }
    if args.model:
        payload["model"] = args.model

    headers = {"Content-Type": "application/json"}
    api_token = os.environ.get("LRE_API_AUTH_TOKEN")
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    request = Request(
        f"{args.base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(request, timeout=60) as response:
            if args.stream:
                for line in response:
                    decoded = line.decode("utf-8").strip()
                    if decoded.startswith("data: "):
                        event = json.loads(decoded[6:])
                        content = event.get("content")
                        if isinstance(content, str):
                            print(content, end="", flush=True)
                        elif event.get("detail"):
                            print("\nGeneration failed.", file=sys.stderr)
                            return 1
                print()
            else:
                print(response.read().decode("utf-8"))
    except HTTPError as error:
        print(f"API request failed with HTTP {error.code}.", file=sys.stderr)
        return 1
    except URLError:
        print("Could not reach the LRE API.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
