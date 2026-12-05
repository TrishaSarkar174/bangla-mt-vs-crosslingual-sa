import pandas as pd
from datasets import load_dataset


def load_sentnob_data(cfg):
    hf_name = cfg["dataset"]["hf_name"]
    seed = cfg["project"]["seed"]
    sample_size = cfg["project"]["sample_size"]

    print(f"Loading {hf_name} dataset...")
    raw_dataset = load_dataset(hf_name)
    available_splits = list(raw_dataset.keys())

    if "test" in available_splits:
        train_split = raw_dataset["train"]
        test_split = raw_dataset["test"]
    elif "validation" in available_splits:
        train_split = raw_dataset["train"]
        test_split = raw_dataset["validation"]
    else:
        print("No test split found — creating an 80/20 split from 'train'.")
        split_dataset = raw_dataset["train"].train_test_split(test_size=0.2, seed=seed)
        train_split = split_dataset["train"]
        test_split = split_dataset["test"]

    train_df = pd.DataFrame(train_split)
    test_df = pd.DataFrame(test_split)

    col_map = {}
    if "Data" in train_df.columns:
        col_map["Data"] = "text"
    if "Label" in train_df.columns:
        col_map["Label"] = "label"
    if col_map:
        train_df = train_df.rename(columns=col_map)
        test_df = test_df.rename(columns=col_map)

    sample_df = (
        train_df.groupby("label", group_keys=False)
        .apply(lambda x: x.sample(min(len(x), sample_size // 3), random_state=seed))
        .reset_index(drop=True)
    )

    eval_df = test_df.copy()
    print(f"Using {len(sample_df)} training samples and {len(eval_df)} test samples.")
    return sample_df, eval_df