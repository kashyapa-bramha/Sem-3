"""Entry point.

  python run.py              start the web app (http://127.0.0.1:5000)
  python run.py --cli        chat in the terminal
  python run.py --reset-db   drop and re-seed the SQLite database
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from film_assistant.app import build_services, create_app  # noqa: E402
from film_assistant.config import load_settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Film location & permit assistant")
    parser.add_argument("--cli", action="store_true", help="terminal chat instead of the web app")
    parser.add_argument("--reset-db", action="store_true", help="drop and re-seed the database, then exit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    if args.reset_db:
        svc = build_services(load_settings())
        svc.db.reset()
        print(f"Database re-seeded at {svc.settings.db_path}")
        return
    if args.cli:
        from film_assistant.cli import main as cli_main

        cli_main()
        return
    create_app(build_services(load_settings())).run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
