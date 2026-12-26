from enum import Enum, StrEnum, auto


class ExecutionMode(StrEnum):
    """Identify the scope of positions managed by a process's execution models.

    SIGNAL manages one position per signal key. CONTRACT pursues the total
    per specification or one target per user-managed contract.
    """

    SIGNAL = "SIGNAL"
    CONTRACT = "CONTRACT"


class ActiveNext(Enum):
    """Select ACTIVE for current data or NEXT for early entry.

    PREVIOUS is available only through the selector and registry.
    """

    ACTIVE = auto()
    NEXT = auto()
    PREVIOUS = auto()

    def __str__(self) -> str:
        return self.name
