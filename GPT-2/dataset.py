"""TinyStories の取得と train・val・test への分割・保存。"""

from datasets import Dataset, load_dataset

from config import DATASET_NAME, DATA_DIR, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, SPLIT_SEED


def prepare_dataset():
    source = load_dataset(DATASET_NAME, streaming=True)

    train_data = Dataset.from_list(list(source["train"].take(TRAIN_SIZE)))
    evaluation_data = Dataset.from_list(
        list(source["validation"].take(VAL_SIZE + TEST_SIZE))
    )
    if len(train_data) != TRAIN_SIZE or len(evaluation_data) != VAL_SIZE + TEST_SIZE:
        raise ValueError("TinyStories did not provide the requested number of stories")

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
