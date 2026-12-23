import configparser
import os


def load(path):
    """Read an INI file into {section: {key: value}}, with APP_<SECTION>_<KEY> overrides."""
    parser = configparser.ConfigParser()
    parser.read(path)
    return {
        name: {
            key: os.environ.get(f"APP_{name}_{key}".upper(), value)
            for key, value in parser[name].items()
        }
        for name in parser.sections()
    }
