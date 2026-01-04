import argparse
import io
import requests
import pdfplumber
import json
import dataclasses

from data import Question

_ANSWER_KEYWORD = "ANSWER:"

def parse_packet(packet_name: str, pdf_url: str) -> list[Question]:
    """
    Parses a quizbowl packet PDF from a URL. Assumes ACF style packet.
    """
    questions = []
    
    response = requests.get(pdf_url)
    response.raise_for_status()
    with pdfplumber.open(io.BytesIO(response.content)) as pdf:
        text = ""
        words = []
        for page in pdf.pages:
            # Extract words with font info
            text += "\n" + page.extract_text()
            words.extend(page.extract_words(extra_attrs=["fontname", "size"]))

    lines = text.splitlines()
    qid = 1
    while True:
        # Try to find "{qid}." at the start of a line
        start_idx = -1
        for i, line in enumerate(lines):
            # If we see "Bonuses", we've passed the tossups
            if line.strip() == "Bonuses":
                break
            if line.startswith(f"{qid}."):
                start_idx = i
                break
        
        if start_idx == -1:
            break

        # Try to find "ANSWER:" in the lines after the start index
        answer_idx = -1
        for i, line in enumerate(lines[start_idx+1:], start_idx+1):
            if _ANSWER_KEYWORD in line:
                answer_idx = i
                break

        if answer_idx == -1:
            break

        # Extract the question text
        question_text = " ".join(lines[start_idx:answer_idx])

        assert question_text.startswith(f"{qid}.")
        question_text = question_text[len(f"{qid}."):].strip()

        # Try to find the keyword "ANSWER:" in the words
        answer_keyword_idx = -1
        for i, word in enumerate(words):
            if _ANSWER_KEYWORD in word['text']:
                answer_keyword_idx = i
                break

        if answer_keyword_idx == -1:
            break

        # Extract the answer required words (bolded)
        answer_schema: set[tuple[str, ...]] = set()
        curr_answer_required_words: list[str] = []
        for word in words[answer_keyword_idx+1:]:
            # Likely indicates new possible answer
            if (
                word['text'].endswith(';')
                or word['text'].startswith('[')
                or word['text'] == 'or'
            ):
                if curr_answer_required_words:
                    answer_schema.add(tuple(curr_answer_required_words))
                    curr_answer_required_words = []
            
            # Bolded word is required
            if "Bold" in word["fontname"] or "Bd" in word["fontname"]:
                assert isinstance(word['text'], str)
                curr_answer_required_words.append(word['text'].lower())

            # Hit category marker. End of answer
            if '<' in word['text']:
                break

        if curr_answer_required_words:
            answer_schema.add(tuple(curr_answer_required_words))

        questions.append(Question(
            id=f"{packet_name}_{qid}",
            text=question_text,
            answer_schema=list(answer_schema),
        ))

        qid += 1
        lines = lines[answer_idx+1:]
        words = words[answer_keyword_idx+1:]

    return questions

def main():
    parser = argparse.ArgumentParser(description="Run qb-bench benchmark.")
    parser.add_argument("--packets", type=str, default="raw_data/packets.json", help="Path to packets PDF JSON")
    parser.add_argument("--outfile", type=str, default="data/questions.jsonl", help="Output file for parsed questions. Writes JSONL.")
    
    args = parser.parse_args()

    assert isinstance(args.packets, str)
    assert isinstance(args.outfile, str)
    
    questions = []
    with open(args.packets, "r") as f:
        packets = json.load(f)

    for packet_name, pdf_path in packets.items():
        assert isinstance(pdf_path, str)
        questions.extend(parse_packet(packet_name, pdf_path))
    
    with open(args.outfile, "w") as f:
        for q in questions:
            json.dump(dataclasses.asdict(q), f)
            f.write("\n")

    

if __name__ == "__main__":
    main()
