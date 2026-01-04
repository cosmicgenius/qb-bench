import dataclasses
import json
import re
import unicodedata
from data import Question
from models import LLMPlayer

@dataclasses.dataclass(frozen=True, kw_only=True)
class GameResult:
    rollout_index: int
    question_id: str
    is_correct: bool
    answer_predicted: str
    words_revealed: int
    total_words: int
    tool_calls: int

def play_game(
    player: LLMPlayer,
    question: Question,
    rollout_index: int,
) -> GameResult:
    words = question.text.split()
    max_words = len(words)

    predicted_answer = ""
    is_correct = False
    tool_calls = 0

    revealed_count = 0

    tool_response = None

    while True:
        tool_calls += 1
        
        # Get action from player
        try:
            tool, args = player.next_action(tool_response)
        except Exception as e:
            # Failure in model call
            print(f"Error calling model: {e}")
            break

        try:
            args_dict = json.loads(args)
        except json.JSONDecodeError as e:
            print(f"Error parsing args: {e}")
            break
            
        match tool:
            case "submit_answer":
                try:
                    predicted_answer = args_dict["answer"]
                except KeyError:
                    predicted_answer = ""
                is_correct = _check_answer(predicted_answer, question.answer_schema)
                break
            case "fetch_more":
                try:
                    n = args_dict["n"]
                except KeyError:
                    n = 1
                new_revealed_count = min(revealed_count + n, max_words)
                tool_response = {
                    "revealed_words": " ".join(words[revealed_count:new_revealed_count])
                }
                revealed_count = new_revealed_count
            case _:
                print(f"Unknown tool: {tool}")
                break
        
        # Fail-safe break
        if tool_calls > max_words:
            predicted_answer = "<Max turns reached>"
            break
    
    return GameResult(
        rollout_index=rollout_index,
        question_id=question.id,
        is_correct=is_correct,
        answer_predicted=predicted_answer,
        words_revealed=revealed_count,
        total_words=max_words,
        tool_calls=tool_calls,
    )

def _normalize(text: str) -> str:
    # NFKD decomposition splits characters into base + combining marks
    # e.g., "Wǔ Zétiān" -> "Wu Zetian" (diacritics become separate chars)
    text = unicodedata.normalize("NFKD", text)
    # Remove combining marks (diacritics)
    text = "".join(c for c in text if not unicodedata.combining(c))
    # Lowercase and strip
    text = text.lower().strip()
    # Remove all non-alphanumeric except spaces
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text

def _check_answer(predicted: str, answer_schema: list[tuple[str, ...]]) -> bool:
    pred_norm = _normalize(predicted)
    
    return any(
        all(_normalize(part) in pred_norm for part in possible_answer)
        for possible_answer in answer_schema
    )
