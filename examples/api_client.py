import argparse
import json
import os
import sys
from collections.abc import Iterable
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def read_stream(response: Iterable[bytes]) -> None:
    completed = False
    event = ""
    data: list[str] = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith(":"):
            continue
        if line.startswith("event:") and not event:
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif line:
            raise ValueError("Invalid SSE field")
        elif event or data:
            payload = json.loads("\n".join(data))
            if completed or not isinstance(payload, dict) or payload.get("event_type") != event:
                raise ValueError("Invalid SSE sequence")
            if event == "chunk" and isinstance(payload.get("content"), str) and payload["content"]:
                print(payload["content"], end="", flush=True)
            elif event == "completed" and isinstance(payload.get("usage"), dict):
                completed = True
            else:
                raise ValueError("Unexpected event")
            event = ""
            data.clear()
    if not completed or event or data:
        raise ValueError("Incomplete SSE response")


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
                try:
                    read_stream(response)
                except (ValueError, OSError, HTTPException):
                    print("\nGeneration failed or incomplete.", file=sys.stderr)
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
