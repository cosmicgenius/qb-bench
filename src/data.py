import dataclasses

@dataclasses.dataclass(frozen=True, kw_only=True)
class Question:
    id: str
    text: str
    answer_schema: list[tuple[str, ...]]
