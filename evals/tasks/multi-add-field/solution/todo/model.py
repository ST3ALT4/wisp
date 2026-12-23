from dataclasses import dataclass


@dataclass
class Item:
    title: str
    done: bool = False
    due: str | None = None
