"""Terminal chat.  python cli.py [--jd job_description.txt]"""
import argparse

from matching_agent import Session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jd", help="JD file inside data/, e.g. job_description.txt")
    args = parser.parse_args()
    session = Session()
    print("Resume matcher. Paste a one-line query or type a JD file name. 'done' to quit.")
    if args.jd:
        print(session.send(args.jd))
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        reply = session.send(message)
        print("\n" + reply)
        if reply.startswith("Session ended"):
            break


if __name__ == "__main__":
    main()
