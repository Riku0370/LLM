from functools import cache

from transformers import pipeline


@cache
def _load_generator():
    generator = pipeline("text-generation", model="rinna/japanese-gpt2-small")
    generator.tokenizer.truncation_side = "left"
    return generator


def generate_continuations(prompt: str) -> list[str]:
    generate = _load_generator()
    max_new_tokens = 64
    max_prompt_tokens = generate.model.config.max_position_embeddings - max_new_tokens
    results = generate(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.12,
        no_repeat_ngram_size=4,
        stop_sequence=["。", "！", "？", "!", "?"],
        tokenizer_encode_kwargs={"truncation": True, "max_length": max_prompt_tokens},
        return_full_text=False,
    )
    return [result["generated_text"] for result in results]


def main() -> None:
    print("日本語の文章補完。書き出しを入力してください。空欄で終了します。")
    try:
        while True:
            prompt = input("\n書き出し> ")
            if not prompt.strip():
                return

            for number, text in enumerate(generate_continuations(prompt), start=1):
                print(f"{number}. {text.strip() or '（続きなし）'}")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
