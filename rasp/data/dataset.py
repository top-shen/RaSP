"""Load a dataset into tensors: ids, labels, categories, semantic vectors, user attributes, and the split.

The task is binary: ratings of 4 and 5 are recommendations, ratings of 1 to 3
are not. All ratings are used for training and evaluation. See data/README.md
for the expected tables.
"""

import os

import numpy as np
import pandas as pd
import torch

from rasp.data.split import save_split, split_path, split_ratings

# Item-table column that holds the categories of an item, separated by |
CATEGORY_COLUMN = {
    "ml_1m": "genre",
    "goodreads_comics": "genres",
    "amazon_games": "categories",
}

# Datasets with user attributes, and the columns used from <dataset>_users.csv
USER_ATTRIBUTES = {
    "ml_1m": ["gender", "age", "occupation"],
}


class RatingData:
    """Everything training and evaluation need from one dataset."""

    def __init__(self):
        self.num_users = 0
        self.num_items = 0
        self.num_categories = 0
        self.num_classes = 2
        self.users = None              # user index of every rating, shape (ratings,)
        self.items = None              # item index of every rating
        self.labels = None             # 0 = not recommended, 1 = recommended
        self.ratings = None            # rating standardized with the training mean and std (rating regression)
        self.raw_ratings = None        # original rating (to remove the target item from the user history)
        self.text_mean = None          # mean semantic vector over all items (this and the next four: preference)
        self.user_centered_sum = None  # per user: sum of the centered semantic vectors of rated items
        self.user_rated_sum = None     # per user: the same sum weighted by the raw rating
        self.user_rating_total = None  # per user: sum of training ratings
        self.user_rating_count = None  # per user: number of training ratings
        self.item_categories = None    # multi-hot categories, shape (items, categories)
        self.text_vectors = None       # semantic vectors, shape (items, D); None without the text branch
        self.user_attributes = None    # attribute value index per user, shape (users, attributes); None if absent
        self.attribute_names = []      # attribute names, in the column order of user_attributes
        self.attribute_sizes = []      # number of values of each attribute
        self.train_index = None        # row numbers of the training ratings
        self.valid_index = None
        self.test_index = None


def read_tables(args):
    """Read the interaction table and the item table."""
    ratings = pd.read_csv(os.path.join(args.data_dir, args.dataset + "_clean.csv"))
    items = pd.read_csv(os.path.join(args.data_dir, args.dataset + "_items.csv"))
    return ratings, items


def build_category_matrix(items, column):
    """Turn the categories of every item (e.g. "Action|Comedy") into a multi-hot matrix."""
    category_lists = []
    for value in items[column].fillna(""):
        names = [name for name in str(value).split("|") if name != ""]
        category_lists.append(names)

    vocabulary = sorted(set(name for names in category_lists for name in names))
    position = {name: k for k, name in enumerate(vocabulary)}

    matrix = np.zeros((len(items), len(vocabulary)), dtype=np.float32)
    for row, names in enumerate(category_lists):
        for name in names:
            matrix[row, position[name]] = 1.0
    return matrix


def load_or_create_split(ratings, args):
    """Read the saved split, or create and save it, so that all runs share one split."""
    path = split_path(args.split_dir, args.dataset)
    if os.path.exists(path):
        saved = np.load(path)
        return saved["train"], saved["valid"], saved["test"]
    train, valid, test = split_ratings(ratings)
    save_split(path, train, valid, test)
    return train, valid, test


def load_text_vectors(items, args):
    """Read the semantic vectors from rasp.cli.encode, check the item order, and L2-normalize them."""
    path = os.path.join(args.embedding_dir, args.dataset + "_" + args.encoder + ".npz")
    saved = np.load(path, allow_pickle=True)
    if not (saved["iid"].astype(str) == items["iid"].astype(str).to_numpy()).all():
        raise ValueError("The item order of the semantic vectors differs from the item table: " + path)
    vectors = torch.tensor(saved["vectors"], dtype=torch.float32)
    return torch.nn.functional.normalize(vectors, dim=1)


def load_user_attributes(data, user_ids, args):
    """Re-index every attribute to 0..K-1; rows follow the user index."""
    names = USER_ATTRIBUTES[args.dataset]
    users = pd.read_csv(os.path.join(args.data_dir, args.dataset + "_users.csv")).set_index("uid")
    table = users.loc[user_ids]
    columns = [pd.factorize(table[name], sort=True)[0] for name in names]
    data.user_attributes = torch.tensor(np.stack(columns, axis=1), dtype=torch.long)
    data.attribute_names = names
    data.attribute_sizes = [int(table[name].nunique()) for name in names]


def build_preference_sums(data):
    """Per-user sums over the training history, used by the preference vector.

    Storing the sums lets the model remove any single rating from a user's
    history in O(1) and then form the rating-deviation-weighted sum.
    """
    rows = data.users[data.train_index]
    cols = data.items[data.train_index]
    history_ratings = data.raw_ratings[data.train_index]
    matrix = torch.sparse_coo_tensor(torch.stack([rows, cols]), torch.ones(len(rows)),
                                     (data.num_users, data.num_items))
    rated_matrix = torch.sparse_coo_tensor(torch.stack([rows, cols]), history_ratings,
                                           (data.num_users, data.num_items))
    data.text_mean = data.text_vectors.mean(dim=0)
    centered = torch.nn.functional.normalize(data.text_vectors - data.text_mean, dim=1)
    data.user_centered_sum = torch.sparse.mm(matrix, centered)
    data.user_rated_sum = torch.sparse.mm(rated_matrix, centered)
    data.user_rating_total = torch.zeros(data.num_users).index_add_(0, rows, history_ratings)
    data.user_rating_count = torch.bincount(rows, minlength=data.num_users).float()


def load_data(args):
    """Read one dataset and return a RatingData."""
    ratings, items = read_tables(args)
    data = RatingData()

    # Map the original ids to 0..N-1 for nn.Embedding. Users follow their first appearance;
    # items follow the rows of the item table, which is also the row order of the semantic vectors.
    user_number = {uid: k for k, uid in enumerate(ratings["uid"].drop_duplicates())}
    item_number = {iid: k for k, iid in enumerate(items["iid"])}
    if not ratings["iid"].isin(list(item_number.keys())).all():
        raise ValueError("Some rated items are missing from the item table.")

    data.num_users = len(user_number)
    data.num_items = len(item_number)
    data.users = torch.tensor(ratings["uid"].map(user_number).to_numpy(), dtype=torch.long)
    data.items = torch.tensor(ratings["iid"].map(item_number).to_numpy(), dtype=torch.long)
    data.labels = torch.tensor((ratings["label"].to_numpy() > 0).astype(np.int64))

    category_matrix = build_category_matrix(items, CATEGORY_COLUMN[args.dataset])
    data.item_categories = torch.tensor(category_matrix)
    data.num_categories = category_matrix.shape[1]

    if args.use_text:
        data.text_vectors = load_text_vectors(items, args)
    if args.dataset in USER_ATTRIBUTES:
        load_user_attributes(data, list(user_number.keys()), args)

    train, valid, test = load_or_create_split(ratings, args)
    data.train_index = torch.tensor(train, dtype=torch.long)
    data.valid_index = torch.tensor(valid, dtype=torch.long)
    data.test_index = torch.tensor(test, dtype=torch.long)

    # Standardize the ratings with the training mean and std only
    rating = ratings["rating"].to_numpy().astype(np.float32)
    data.ratings = torch.tensor((rating - rating[train].mean()) / rating[train].std())
    data.raw_ratings = torch.tensor(rating)

    if args.use_profile:
        build_preference_sums(data)
    return data


def move_to_device(data, device):
    """Move the per-rating tensors to the device. The data are small enough to stay in GPU memory."""
    data.users = data.users.to(device)
    data.items = data.items.to(device)
    data.labels = data.labels.to(device)
    data.ratings = data.ratings.to(device)
    data.raw_ratings = data.raw_ratings.to(device)
    data.train_index = data.train_index.to(device)
    data.valid_index = data.valid_index.to(device)
    data.test_index = data.test_index.to(device)
    return data
