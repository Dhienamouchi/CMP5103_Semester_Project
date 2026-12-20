"""python -m tot_game24.web [--port 8000]  (from the repository root)"""
import argparse
import sys
from pathlib import Path

import uvicorn

from tot_game24.web.app import create_app


def main() -> int:
    ap = argparse.ArgumentParser(prog="tot_game24.web")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if not Path("configs/api.yaml").exists():
        print("run this from the repository root (configs/ not found)", file=sys.stderr)
        return 2
    print(f"ToT Lab: http://127.0.0.1:{a.port}")
    uvicorn.run(create_app(), host="127.0.0.1", port=a.port, log_level="warning")  # localhost only
    return 0


if __name__ == "__main__":
    sys.exit(main())
