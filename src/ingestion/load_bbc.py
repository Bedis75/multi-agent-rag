"""Load the Kaggle BBC News articles into our common article format."""

import csv
from pathlib import Path

BBC_FILES = ["BBC News Train.csv", "BBC News Test.csv"]


def load_bbc_file(csv_path: Path) -> list[dict]:
    """Read one BBC CSV file and return one article dictionary per row."""
    articles = []
    with open(csv_path, encoding="utf-8", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            articles.append({
                "doc_id": f"bbc-{row['ArticleId']}",
                "title": "",
                "source": "BBC News",
                "date": "",
                # The Kaggle test file has no Category column.
                "category": row.get("Category", ""),
                "url": "",
                "text": row["Text"],
            })
    return articles


def load_bbc_articles(bbc_dir: Path) -> list[dict]:
    """Read the train and test CSV files and return all BBC articles."""
    articles = []
    for file_name in BBC_FILES:
        articles.extend(load_bbc_file(bbc_dir / file_name))
    return articles
