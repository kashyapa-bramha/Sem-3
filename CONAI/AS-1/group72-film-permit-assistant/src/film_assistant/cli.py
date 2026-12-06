"""Terminal chat client: python run.py --cli"""
from __future__ import annotations

import uuid

from .app import build_services


def main() -> None:
    svc = build_services()
    session = f"cli-{uuid.uuid4().hex[:8]}"
    print("Film location & permit assistant (type /quit to exit, /reset to start over)")
    print(f"Reference date: {svc.settings.today().isoformat()}   session: {session}\n")
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip() == "/quit":
            break
        message = "reset" if line.strip() == "/reset" else line
        reply = svc.dialogue.handle(session, message)
        print(f"bot> {reply.text}\n")


if __name__ == "__main__":
    main()
