import argparse


def count(text):
    return len(text.splitlines()), len(text.split()), len(text)


def main():
    parser = argparse.ArgumentParser(description="Count lines, words and characters.")
    parser.add_argument("file")
    args = parser.parse_args()
    with open(args.file) as f:
        lines, words, chars = count(f.read())
    print(f"{lines} {words} {chars} {args.file}")


if __name__ == "__main__":
    main()
