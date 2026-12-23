import argparse
import json


def count(text):
    return len(text.splitlines()), len(text.split()), len(text)


def main():
    parser = argparse.ArgumentParser(description="Count lines, words and characters.")
    parser.add_argument("file")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args()
    with open(args.file) as f:
        lines, words, chars = count(f.read())
    if args.json:
        print(json.dumps({"lines": lines, "words": words, "chars": chars}))
    else:
        print(f"{lines} {words} {chars} {args.file}")


if __name__ == "__main__":
    main()
