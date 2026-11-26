# Data Preparation

Raw and processed datasets are not included. RaSP supports ML-1M, Goodreads
Comics, and Amazon Video Games, matching the paper. Every dataset provides two
tables under `data/`, plus a user-attribute table for ML-1M.

## Common Columns

`<dataset>_clean.csv` holds one row per rating:

- `uid`, `iid`: original user and item ids.
- `rating`: integer score from 1 to 5.
- `timestamp`: seconds; it orders each user's ratings for the split.
- `label`: sign of `rating - 3`, i.e. -1, 0, or 1. Ratings of 4 and 5 are
  positive; ratings of 1 to 3 are negative.

`<dataset>_items.csv` holds one row per rated item. Its row order defines the
item index and the row order of the semantic vectors. The `text` column is the
input of `rasp.cli.encode`; it contains item attributes only, joined by a fixed
template, and missing fields are omitted. Categories are separated by `|`.

## ML-1M (`ml_1m`)

Source: MovieLens 1M from GroupLens (`ratings.dat`, `movies.dat`,
`users.dat`). All 1,000,209 ratings are kept: 6,040 users and 3,706 movies.

- `ml_1m_items.csv`: `iid`, `title`, `year`, `genre`, `text`.
- `ml_1m_users.csv`: `uid`, `gender`, `age`, `occupation` (the original codes).

```text
The movie has the following attributes. Title: {title}. Genres: {genres joined by ", "}.
```

## Goodreads Comics (`goodreads_comics`)

Source: the Comics & Graphic genre of the UCSD Book Graph. Place
`goodreads_interactions_comics_graphic.json.gz`,
`goodreads_books_comics_graphic.json.gz`, `goodreads_book_authors.json.gz`,
and `goodreads_book_genres_initial.json.gz` under
`data/goodreads_comics/raw/`, then run:

```bash
python -m rasp.data.goodreads_comics --raw_dir data/goodreads_comics/raw --output_dir data
```

Only rated records are kept, the time is `date_updated`, and users with fewer
than 20 ratings are removed: 3,679,076 ratings, 41,932 users, and 87,565 books.

- `goodreads_comics_items.csv`: `iid`, `title`, `authors`, `year`, `genres`,
  `description`, `text`.

```text
The book has the following attributes. Title: {title}. Authors: {authors}. Publication year: {year}. Genres: {genres joined by "; "}. Description: {description}
```

## Amazon Video Games (`amazon_games`)

Source: the `Video_Games` category of Amazon Reviews 2023 (McAuley Lab): the
official 5-core rating file and the item metadata. All 814,586 ratings are
kept: 94,762 users and 25,612 items. The timestamp is converted from
milliseconds to seconds.

- `amazon_games_items.csv`: `iid` (`parent_asin`), `title`, `store`,
  `categories` (category path without the root "Video Games"), `features`,
  `description`, `text`.

```text
The product has the following attributes. Title: {title}. Store: {store}. Categories: {categories joined by ", "}. Features: {features} Description: {description}
```

## Fields Not Used

Fields that summarize the behavior of all users, including test users, would
leak labels and are not used: `average_rating`, `ratings_count`,
`text_reviews_count`, `popular_shelves`, and `similar_books` in Goodreads, and
`average_rating`, `rating_number`, `details`, and `bought_together` in Amazon.
Reviews are not used either.
