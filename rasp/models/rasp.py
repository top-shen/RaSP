"""RaSP: rating-aware semantic preference modeling for CTR prediction.

Five branches (user ID, item ID, category, text, profile) each give a
d-dimensional vector and pass their own LayerNorm. They are concatenated with
the match score and fed to an MLP, which has a classification head and a
rating regression head.

User ID, item ID, and category are always used. The other parts follow the
arguments (all on by default; turning one off is an ablation):
- use_text: the text branch. The frozen semantic vector passes the Adapter.
- alpha: semantic-ID alignment, a symmetric InfoNCE between the text branch and
  the item ID branch of batch_size items sampled uniformly from all items.
- use_profile: the profile branch and the match score. The preference vector is
  q = sum_j (r_j - user mean rating) * centered semantic vector of j.
  Items rated above the user's mean pull q towards them; items below push it
  away. The profile is the normalized q passed through the same Adapter. The
  match score is the inner product of q and the centered semantic vector of the
  target item, divided by (history size + lambda) and scaled by its training std.
  For a training sample, the target item's own rating is removed from the sums
  and from the mean (self_ratings); otherwise the label would leak into the input.
- rating_loss_weight (beta): the rating head regresses the standardized rating.
- id_init = semantic: the ID tables start from the semantic vectors (semantic_init).

On datasets with user attributes (USER_ATTRIBUTES in rasp/data/dataset.py),
each attribute has a trainable table whose vector is added to the profile
branch after the Adapter and before the LayerNorm.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rasp.models.adapter import Adapter


def semantic_init(data, dim):
    """Initial ID vectors from the semantic vectors, returned as (user, item).

    An item takes the d semantic dimensions with the largest variance; a user
    takes the mean initial vector of the items it rated in the training set.
    """
    text = data.text_vectors
    chosen = torch.argsort(text.var(dim=0), descending=True)[:dim]
    item_init = text[:, chosen]
    users, items = data.users[data.train_index].cpu(), data.items[data.train_index].cpu()
    user_sum = torch.zeros(data.num_users, dim).index_add_(0, users, item_init[items])
    user_count = torch.bincount(users, minlength=data.num_users).clamp(min=1).unsqueeze(1)
    return user_sum / user_count, item_init


class RaSP(nn.Module):

    def __init__(self, data, args):
        super().__init__()
        dim = args.dim
        # Branches in concatenation order
        self.branches = ["user", "item", "category"]
        if args.use_text:
            self.branches.append("text")

        # Fixed inputs are buffers: they move with model.to(device) but are not trained,
        # and persistent=False keeps them out of the checkpoint.
        self.register_buffer("item_categories", data.item_categories, persistent=False)
        if "text" in self.branches:
            self.register_buffer("text_vectors", data.text_vectors, persistent=False)
        self.use_profile = args.use_profile
        self.shrinkage = args.shrinkage
        if self.use_profile:
            if "text" not in self.branches:
                raise ValueError("The profile branch needs use_text.")
            for name in ["text_mean", "user_centered_sum", "user_rated_sum", "user_rating_total", "user_rating_count"]:
                self.register_buffer(name, getattr(data, name), persistent=False)
            self.branches.append("profile")
            # Scale of the match score: std over an evenly spaced sample of the training set (no random numbers)
            sample = data.train_index[::max(len(data.train_index) // 100000, 1)].cpu()
            users, items = data.users[sample].cpu(), data.items[sample].cpu()
            values = self.match_score(users, items, data.raw_ratings[sample].cpu())
            self.register_buffer("match_scale", values.std(), persistent=False)

        # 1) User ID and item ID tables
        self.user_embedding = nn.Embedding(data.num_users, dim)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        self.item_embedding = nn.Embedding(data.num_items, dim)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        if args.id_init == "semantic":
            # Overwrite the random values. The random initialization above still runs so that
            # every other parameter gets the same initial values as with id_init = random.
            if "text" not in self.branches:
                raise ValueError("Semantic ID initialization needs use_text.")
            user_init, item_init = semantic_init(data, dim)
            with torch.no_grad():
                self.user_embedding.weight.copy_(user_init)
                self.item_embedding.weight.copy_(item_init)

        # User attributes: one table per attribute, added to the profile branch
        self.attribute_names = list(data.attribute_names)
        if self.attribute_names:
            self.register_buffer("user_attributes", data.user_attributes, persistent=False)
            self.attribute_embeddings = nn.ModuleDict()
            for name, size in zip(data.attribute_names, data.attribute_sizes):
                self.attribute_embeddings[name] = nn.Embedding(size, dim)
                nn.init.normal_(self.attribute_embeddings[name].weight, std=0.01)
            if "profile" not in self.branches:
                self.branches.append("profile")

        # 2) Category: multi-hot times a matrix, i.e. the sum of the item's category vectors
        self.category_projection = nn.Linear(data.num_categories, dim, bias=False)

        # 3) Text: the Adapter projects the semantic vector to d dimensions (the profile shares it)
        if "text" in self.branches:
            text_dim = data.text_vectors.shape[1]
            self.adapter = Adapter(text_dim, args.adapter_hidden, dim, args.adapter_dropout)

        # One LayerNorm per branch keeps the branches on a similar scale
        self.norms = nn.ModuleDict()
        for name in self.branches:
            self.norms[name] = nn.LayerNorm(dim)

        # 4) MLP and classification head over the concatenation (plus the match score)
        self.classifier = nn.Sequential(
            nn.Linear(len(self.branches) * dim + (1 if self.use_profile else 0), args.mlp_hidden_1),
            nn.ReLU(),
            nn.Dropout(args.mlp_dropout),
            nn.Linear(args.mlp_hidden_1, args.mlp_hidden_2),
            nn.ReLU(),
            nn.Dropout(args.mlp_dropout),
            nn.Linear(args.mlp_hidden_2, data.num_classes),
        )

        # 5) Rating head of the auxiliary regression
        if args.rating_loss_weight > 0:
            self.rating_head = nn.Linear(args.mlp_hidden_2, 1)

    def semantic_vectors(self, items):
        """Semantic view of items for alignment: the text branch (Adapter, then LayerNorm)."""
        return self.norms["text"](self.adapter(self.text_vectors[items]))

    def collaborative_vectors(self, items):
        """Collaborative view of items for alignment: the item ID branch (ID vector, then LayerNorm)."""
        return self.norms["item"](self.item_embedding(items))

    def preference_sum(self, users, items, self_ratings):
        """q = sum (r - user mean rating) * centered semantic vector.

        If self_ratings is given, the target item's rating is removed from the
        sums and from the mean. Returns (q, centered target vector, history size).
        """
        target = F.normalize(self.text_vectors[items] - self.text_mean, dim=1)
        rated, centered = self.user_rated_sum[users], self.user_centered_sum[users]
        total, count = self.user_rating_total[users], self.user_rating_count[users]
        if self_ratings is not None:
            rated = rated - self_ratings.unsqueeze(1) * target
            centered = centered - target
            total = total - self_ratings
            count = count - 1
        mean = total / count.clamp(min=1)
        return rated - mean.unsqueeze(1) * centered, target, count

    def match_score(self, users, items, self_ratings):
        """Unscaled match score: inner product of q and the centered target vector,
        divided by (history size + lambda)."""
        vector, target, count = self.preference_sum(users, items, self_ratings)
        return (vector * target).sum(dim=1) / (count + self.shrinkage)

    def user_profile(self, users, items, self_ratings):
        """q normalized to unit length (the Adapter is applied in branch_vectors)."""
        vector = self.preference_sum(users, items, self_ratings)[0]
        # With no other ratings, or all ratings equal, the true q is 0 and only rounding error is left;
        # do not normalize that error to a unit vector.
        norm = vector.norm(dim=1, keepdim=True)
        return torch.where(norm > 1e-2, vector / norm.clamp(min=1e-2), torch.zeros_like(vector))

    def branch_vectors(self, users, items, self_ratings):
        """Every branch after its LayerNorm, in the order of self.branches."""
        vectors = []
        for name in self.branches:
            if name == "user":
                vector = self.user_embedding(users)
            elif name == "item":
                vector = self.item_embedding(items)
            elif name == "category":
                vector = self.category_projection(self.item_categories[items])
            elif name == "text":
                vector = self.adapter(self.text_vectors[items])
            elif name == "profile":
                vector = self.adapter(self.user_profile(users, items, self_ratings)) if self.use_profile else 0
                for column, attribute in enumerate(self.attribute_names):
                    vector = vector + self.attribute_embeddings[attribute](self.user_attributes[users, column])
            vectors.append(self.norms[name](vector))
        return vectors

    def hidden(self, users, items, self_ratings=None):
        """Last hidden layer of the MLP, shared by both heads.

        self_ratings: the raw ratings of training samples, used to remove the
        target item from the history. Validation and test targets are not in
        the history, so they need none.
        """
        vectors = self.branch_vectors(users, items, self_ratings)
        if self.use_profile:   # the match score skips LayerNorm so that its magnitude is kept
            vectors.append((self.match_score(users, items, self_ratings) / self.match_scale).unsqueeze(1))
        return self.classifier[:-1](torch.cat(vectors, dim=1))

    def forward(self, users, items, self_ratings=None):
        """Logits of (not recommended, recommended) for a batch of (user, item) pairs."""
        return self.classifier[-1](self.hidden(users, items, self_ratings))


def alignment_loss(semantic, collaborative, temperature):
    """Symmetric InfoNCE. Row k of both views is the same item (items are distinct).

    The two views of one item form the positive pair; the other sampled items
    are the negatives.
    """
    semantic = F.normalize(semantic, dim=1)
    collaborative = F.normalize(collaborative, dim=1)
    similarity = semantic @ collaborative.T / temperature   # (items, items), positives on the diagonal
    target = torch.arange(len(semantic), device=semantic.device)
    semantic_to_collaborative = F.cross_entropy(similarity, target)
    collaborative_to_semantic = F.cross_entropy(similarity.T, target)
    return (semantic_to_collaborative + collaborative_to_semantic) / 2
