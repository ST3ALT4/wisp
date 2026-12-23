import configparser


def load(path):
    """Read an INI file into {section: {key: value}}."""
    parser = configparser.ConfigParser()
    parser.read(path)
    return {name: dict(parser[name]) for name in parser.sections()}
