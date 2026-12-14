"""TinyStories の取得と train・val・test への分割・保存。"""

from datasets import Dataset, load_dataset

from config import DATASET_NAME, DATA_DIR, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, SPLIT_SEED


def collect_unique_stories(rows, count, seen, split_name):
    selected = []
    skipped = 0
    for row in rows:
        text = row["text"]
        if text in seen:
            skipped += 1
            continue

        seen.add(text)
        selected.append(row)
        if len(selected) == count:
            break

    if len(selected) != count:
        raise ValueError(f"{split_name}: only {len(selected)} unique stories available; requested {count}")

    print(f"{split_name}: selected {len(selected)} unique stories, skipped {skipped} duplicates")
    return Dataset.from_list(selected)


def prepare_dataset():
    if min(TRAIN_SIZE, VAL_SIZE, TEST_SIZE) < 1:
        raise ValueError("Dataset sizes must be positive")

    source = load_dataset(DATASET_NAME, streaming=True)

    # 評価データを先に確保し、同じ文章が学習データに混入しないようにする。
    seen = set()
    evaluation_data = collect_unique_stories(
        source["validation"], VAL_SIZE + TEST_SIZE, seen, "evaluation"
    )
    train_data = collect_unique_stories(source["train"], TRAIN_SIZE, seen, "train")

    evaluation_split = evaluation_data.train_test_split(
        test_size=TEST_SIZE, seed=SPLIT_SEED
    )
    splits = {
        "train": train_data,
        "val": evaluation_split["train"],
        "test": evaluation_split["test"],
    }
    texts = [row["text"] for split in splits.values() for row in split]
    if len(set(texts)) != len(texts):
        raise ValueError("Duplicate stories found in the selected data")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        split.to_json(DATA_DIR / f"{name}.jsonl")
        print(f"{name}: {len(split)} stories")

    return splits


if __name__ == "__main__":
    prepare_dataset()
