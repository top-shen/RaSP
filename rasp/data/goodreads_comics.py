"""Build the Goodreads Comics & Graphic tables from the UCSD Book Graph files.

    python -m rasp.data.goodreads_comics --raw_dir data/goodreads_comics/raw --output_dir data

Interactions: only rated records are kept (rating 1-5; 0 means shelved without
a rating). The time is date_updated, the last modification of the record
(date_added contains impossible values such as 1977). Users with fewer than 20
ratings are removed, as in MovieLens.

Items: title, authors with roles, publication year, genre names, and
description. average_rating, ratings_count, text_reviews_count,
popular_shelves, and similar_books summarize all users at crawl time,
including test ratings, so they are not used; reviews are not used either.
"""

import argparse
import gzip
import json
import os
import re

import numpy as np
import pandas as pd

MIN_USER_RATINGS = 20
MAX_AUTHORS = 5      # some comics list a dozen colorists, letterers, ...


def parse_args():
    parser = argparse.ArgumentParser(description="Build the Goodreads Comics & Graphic tables.")
    parser.add_argument("--raw_dir", default="data/goodreads_comics/raw")
    parser.add_argument("--output_dir", default="data")
    return parser.parse_args()


def clean(text):
    """Remove control characters and collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", text)).strip()


def read_ratings(raw_dir):
    columns = {"uid": [], "iid": [], "rating": [], "date_updated": []}
    total = 0
    path = os.path.join(raw_dir, "goodreads_interactions_comics_graphic.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            total += 1
            if record["rating"] > 0:
                columns["uid"].append(record["user_id"])
                columns["iid"].append(record["book_id"])
                columns["rating"].append(record["rating"])
                columns["date_updated"].append(record["date_updated"])
    ratings = pd.DataFrame(columns)
    time = pd.to_datetime(ratings.pop("date_updated"), format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    # Convert to seconds; astype("int64") would follow pandas' parsing unit (nanoseconds or microseconds)
    ratings["timestamp"] = (time - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    print(f"{total} records, {len(ratings)} rated, {time.isna().sum()} with unparsable time")
    ratings = ratings[time.notna().to_numpy()]
    duplicated = ratings.duplicated(["uid", "iid"]).sum()
    if duplicated:
        raise ValueError(f"{duplicated} duplicated (user, book) pairs")
    counts = ratings["uid"].map(ratings["uid"].value_counts())
    ratings = ratings[counts.to_numpy() >= MIN_USER_RATINGS].reset_index(drop=True)
    ratings["label"] = np.sign(ratings["rating"] - 3)
    return ratings


def read_items(raw_dir, book_ids):
    books = {}
    author_ids = set()
    with gzip.open(os.path.join(raw_dir, "goodreads_books_comics_graphic.json.gz"), "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["book_id"] in book_ids:
                books[record["book_id"]] = record
                author_ids.update(author["author_id"] for author in record["authors"])
    missing = book_ids - set(books)
    if missing:
        raise ValueError(f"{len(missing)} books have no metadata")
    names = {}
    with gzip.open(os.path.join(raw_dir, "goodreads_book_authors.json.gz"), "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["author_id"] in author_ids:
                names[record["author_id"]] = clean(record["name"])
    genres = {}
    with gzip.open(os.path.join(raw_dir, "goodreads_book_genres_initial.json.gz"), "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if record["book_id"] in book_ids:
                # Genre names only, ordered by the number of shelvings (the counts are not used)
                genres[record["book_id"]] = "|".join(
                    name for name, _ in sorted(record["genres"].items(), key=lambda pair: (-pair[1], pair[0])))
    return books, names, genres


def authors_of(book, names):
    """As Goodreads shows them, e.g. "Alan Moore, Dave Gibbons (Illustrator)"; deduplicated, at most MAX_AUTHORS."""
    shown = []
    for author in book["authors"]:
        name = names.get(author["author_id"], "")
        if name == "":
            continue
        role = clean(author["role"])
        entry = f"{name} ({role})" if role else name
        if entry not in shown:
            shown.append(entry)
    return ", ".join(shown[:MAX_AUTHORS])


def item_text(row):
    parts = ["The book has the following attributes."]
    for label, value in [("Title", row["title"]), ("Authors", row["authors"]), ("Publication year", row["year"]),
                         ("Genres", "; ".join(row["genres"].split("|")) if row["genres"] else "")]:
        if value:
            parts.append(f"{label}: {value}.")
    if row["description"]:
        parts.append(f"Description: {row['description']}")
    return " ".join(parts)


def main():
    args = parse_args()
    ratings = read_ratings(args.raw_dir)
    order = ratings["iid"].drop_duplicates().tolist()
    books, names, genres = read_items(args.raw_dir, set(order))
    items = pd.DataFrame({
        "iid": order,
        "title": [clean(books[iid]["title"]) for iid in order],
        "authors": [authors_of(books[iid], names) for iid in order],
        "year": [books[iid]["publication_year"] for iid in order],
        "genres": [genres.get(iid, "") for iid in order],
        "description": [clean(books[iid]["description"]) for iid in order],
    })
    items["text"] = items.apply(item_text, axis=1)
    os.makedirs(args.output_dir, exist_ok=True)
    ratings[["uid", "iid", "rating", "timestamp", "label"]].to_csv(
        os.path.join(args.output_dir, "goodreads_comics_clean.csv"), index=False)
    items.to_csv(os.path.join(args.output_dir, "goodreads_comics_items.csv"), index=False)

    shares = ratings["label"].value_counts(normalize=True)
    print(f"{len(ratings)} ratings, {ratings['uid'].nunique()} users, {len(items)} books; "
          f"label -1 / 0 / 1: {100 * shares.get(-1, 0):.1f}% / {100 * shares.get(0, 0):.1f}% / "
          f"{100 * shares.get(1, 0):.1f}%")


if __name__ == "__main__":
    main()
