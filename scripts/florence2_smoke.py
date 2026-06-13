"""Small HTTP smoke helper for a running Florence-2 runner."""

from __future__ import annotations

import argparse
import json
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--image", default="https://media.roboflow.com/dog.jpeg")
    parser.add_argument("--prompt", default="<CAPTION>")
    args = parser.parse_args()

    payload = json.dumps(
        {
            "image": args.image,
            "prompt": args.prompt,
            "model": "florence-2-large",
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{args.url.rstrip('/')}/v1/vision/analyze",
        data=payload,
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        print(response.read().decode("utf-8"))


if __name__ == "__main__":
    main()

