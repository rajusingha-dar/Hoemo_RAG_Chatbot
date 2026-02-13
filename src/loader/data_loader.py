from src.config import DATA_PATH


class DataLoader:
    def __init__(self):
        self.file_path = DATA_PATH

    def load(self) -> str:
        print("📂 Loading raw data...")

        with open(self.file_path, "r", encoding="utf-8") as f:
            text = f.read()

        print("✅ Data loaded successfully.")
        return text
