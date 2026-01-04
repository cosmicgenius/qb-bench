import argparse
import dataclasses
import concurrent.futures
import json

from dotenv import load_dotenv

from data import Question
from models import LLMPlayer, OpenAIPlayer, AnthropicPlayer, GeminiPlayer, TogetherPlayer
from game import play_game, GameResult

_PROVIDER_MAP: dict[str, type[LLMPlayer]] = {
    "openai": OpenAIPlayer,
    "anthropic": AnthropicPlayer,
    "gemini": GeminiPlayer,
    "together": TogetherPlayer,
}

def _play_game(
    provider: str,
    model: str,
    question: Question,
    rollout_index: int,
    verbose: bool = False,
) -> GameResult:
    player = _PROVIDER_MAP[provider](model, verbose)
    res = play_game(player, question, rollout_index)
    
    status_icon = "✅" if res.is_correct else "❌"
    print(f"""Finished question {question.id} (rollout {rollout_index})
    {status_icon} Predicted: {res.answer_predicted}
    Correct Req: {question.answer_schema}
    Words: {res.words_revealed}/{res.total_words} | Calls: {res.tool_calls}
    """)
    return res

def main():
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="Run qb-bench benchmark.")
    parser.add_argument("--provider", type=str, required=True, choices=_PROVIDER_MAP.keys(), help="LLM Provider")
    parser.add_argument("--model", type=str, required=True, help="Model name (e.g. gpt-5, gemini-3-flash-preview)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions to process")
    parser.add_argument("--parallelism", type=int, default=1, help="Number of questions to process in parallel")
    parser.add_argument("--num_rollouts_per_prompt", type=int, default=1, help="Number of rollouts per prompt")
    parser.add_argument("--questions", type=str, required=True, help="Path to questions JSONL")
    parser.add_argument("--output", type=str, help="Path to output JSON.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    
    args = parser.parse_args()
    
    # Ensure questions exists
    with open(args.questions, "r") as f:
        questions = [Question(**json.loads(line)) for line in f]
    
    print(f"Found {len(questions)} questions.")
    
    if args.limit:
        questions = questions[:args.limit]
        print(f"Limiting to first {args.limit} questions.")

    results: list[GameResult] = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallelism) as executor:
        futures = [
            executor.submit(_play_game, args.provider, args.model, q, rollout_index, args.verbose)
            for q in questions
            for rollout_index in range(args.num_rollouts_per_prompt)
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            
    # Summary
    print("\n=== SUMMARY ===")
    total = len(results)
    correct = sum(1 for r in results if r.is_correct)
    avg_words = sum(r.words_revealed for r in results) / total if total else 0
    avg_fraction_revealed = sum(r.words_revealed / r.total_words for r in results) / total if total else 0
    avg_calls = sum(r.tool_calls for r in results) / total if total else 0
    avg_num_words_per_call = sum(r.words_revealed / r.tool_calls for r in results) / total if total else 0
    
    print(f"  Model: {args.provider} / {args.model}")
    print(f"  Accuracy: {correct}/{total} ({correct/total:.2%})")
    print(f"  Avg Words Revealed: {avg_words:.1f}")
    print(f"  Avg Fraction Revealed: {avg_fraction_revealed:.2f}")
    print(f"  Avg Tool Calls: {avg_calls:.1f}")
    print(f"  Avg Words per Call: {avg_num_words_per_call:.1f}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "args": vars(args),
                "results_summary": {
                    "total": total,
                    "correct": correct,
                    "avg_words": avg_words,
                    "avg_fraction_revealed": avg_fraction_revealed,
                    "avg_calls": avg_calls,
                    "avg_num_words_per_call": avg_num_words_per_call,
                },
                "results": [dataclasses.asdict(r) for r in results],
            }, f, indent=2)

if __name__ == "__main__":
    main()
