from loader import load_users


def main():
    for user in load_users("users.json"):
        print(f"{user['name']} <{user['email'].lower()}>")


if __name__ == "__main__":
    main()
