"""Small standalone Gemini API connectivity test.

The API key is read from GEMINI_API_KEY and is never stored in this file.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

from dotenv import load_dotenv


MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def main() -> int:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set.")
        print("PowerShell: $env:GEMINI_API_KEY = 'your-key'")
        return 1

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": "Reply only with: GEMINI API WORKING"},
                ]
            }
        ]
    }
    request = urllib.request.Request(
        (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{MODEL}:generateContent?key={api_key}"
        ),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))
    except TimeoutError:
        print("Gemini API request timed out after 60 seconds.")
        print("Check your internet connection or try again later.")
        return 1
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        print(f"Gemini API request failed with HTTP {error.code}: {details}")
        return 1
    except urllib.error.URLError as error:
        print(f"Gemini API connection failed: {error.reason}")
        return 1

    try:
        text = result["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        print("Gemini returned an unexpected response:")
        print(json.dumps(result, indent=2))
        return 1

    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
