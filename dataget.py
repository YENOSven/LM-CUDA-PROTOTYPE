import os
import random
import pyarrow.parquet as pq
from tqdm import tqdm

def parquet_files_in_dir(directory):
    return [
        os.path.join(directory, fn)
        for fn in os.listdir(directory)
        if fn.endswith(".parquet")
    ]

def process_parquet_files(files, output_file):
    vocab = set()
    open(output_file, "w", encoding="utf-8").close()

    for file_path in tqdm(files):
        pf = pq.ParquetFile(file_path)

        for rg in range(pf.num_row_groups):
            table = pf.read_row_group(rg, columns=["text"])
            texts = table.column("text").to_pylist()

            with open(output_file, "a", encoding="utf-8") as out:
                for t in texts:
                    if t is None:
                        continue
                    out.write(t + "\n")
                    vocab.update(t)

    return vocab

def main():
    folder_path = "plain_text"  # folder with train-xxxxx.parquet
    output_train = "output_train.txt"
    output_val = "output_val.txt"
    vocab_file = "vocab.txt"

    files = parquet_files_in_dir(folder_path)
    print("Parquet files found:", len(files))

    random.shuffle(files)
    split = int(0.9 * len(files))
    files_train = files[:split]
    files_val = files[split:]

    # use 1.0 for ALL data, 0.01 for testing
    sample_rate = 1.00

    def sample(lst):
        if not lst:
            return []
        k = max(1, int(len(lst) * sample_rate))
        return random.sample(lst, min(len(lst), k))

    vocab_train = process_parquet_files(sample(files_train), output_train)
    vocab_val = process_parquet_files(sample(files_val), output_val)

    vocab = vocab_train | vocab_val
    with open(vocab_file, "w", encoding="utf-8") as f:
        for ch in sorted(vocab):
            f.write(ch + "\n")

    print("Train size (MB):", os.path.getsize(output_train) / 1e6)
    print("Val size (MB):", os.path.getsize(output_val) / 1e6)
    print("Vocab size:", len(vocab))

if __name__ == "__main__":
    main()

