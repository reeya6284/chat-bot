"""Interactive command-line interface for the NovaCloud FAQ Chatbot."""

from __future__ import annotations

import argparse
from pathlib import Path

from chatbot import FAQChatbot

DEFAULT_FAQ_PATH = Path(__file__).resolve().parent / "data" / "faqs.json"


def print_faqs(bot: FAQChatbot) -> None:
    """Print all available FAQs grouped by category."""
    print(f"\n=== {bot.product_name} FAQs ===")
    for category, items in bot.get_categories().items():
        print(f"\n[{category}]")
        for item in items:
            print(f"  - {item.question}")
    print()


def run_cli(faq_path: Path, show_nlp: bool = False) -> None:
    """Run an interactive REPL loop in the terminal."""
    bot = FAQChatbot(faq_path)
    print(f"========================================")
    print(f"  {bot.product_name} FAQ Chatbot (NLTK + TF-IDF)")
    print(f"========================================")
    print("Commands: 'faqs' to list topics, 'quit' or 'exit' to leave.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye! Feel free to return anytime.")
            break
        if user_input.lower() in {"faqs", "/faqs", "topics"}:
            print_faqs(bot)
            continue

        result = bot.answer(user_input)
        print(f"\nBot: {result.reply}")

        if result.matched_faq is not None:
            pct = int(round(result.confidence * 100))
            print(f"     [Matched: \"{result.matched_faq.question}\" | Category: {result.matched_faq.category} | Confidence: {pct}%]")

        if show_nlp and result.processed_tokens:
            print(f"     [NLP Tokens: {result.processed_tokens}]")

        if result.suggestions:
            print("     Related questions:")
            for suggestion in result.suggestions:
                print(f"       * {suggestion.question}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive FAQ Chatbot CLI")
    parser.add_argument("--faqs", type=Path, default=DEFAULT_FAQ_PATH, help="Path to FAQ JSON file")
    parser.add_argument("--debug", action="store_true", help="Display preprocessed NLTK tokens")
    args = parser.parse_args()
    run_cli(args.faqs, show_nlp=args.debug)


if __name__ == "__main__":
    main()
