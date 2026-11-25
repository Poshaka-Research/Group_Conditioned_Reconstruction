import torch
import random
from sklearn.model_selection import train_test_split
from torch_sparse import SparseTensor, matmul
from torch_geometric.utils import structured_negative_sampling
from tqdm import tqdm
from min_norm_solvers import MinNormSolver, gradient_normalizers
from sklearn.metrics import jaccard_score
from torch.nn.functional import cosine_similarity
import torch_geometric

from utils import *
from ranking_metrics import binary_metrics_from_hits, distinct_relevance_counts


def read_graph_data(path='../processed_data/benchmark_for_recsys.pt'):
    graph = torch.load(path, weights_only=False)

    edge_index = graph['user', 'eats', 'food'].edge_index
    user_tags = torch.tensor(graph['user'].tag, dtype=torch.int32)
    food_tags = torch.tensor(graph['food'].tag, dtype=torch.int32)

    mask = []
    for edge in tqdm(edge_index.T):
        src, tgt = edge
        common_ones = user_tags[src] & food_tags[tgt]
        equal_tags = common_ones.sum().item()
        if equal_tags > 0:
            mask.append(True)
        else:
            mask.append(False)
    mask = torch.tensor(mask)
    edge_index = edge_index.T[mask].T

    num_users = graph['user'].x.shape[0]
    num_foods = graph['food'].x.shape[0]

    return num_users, num_foods, edge_index


def split_data(edge_index, test_size=0.2, val_size=0.25, seed=42):
    # Split 6-2-2
    edges = edge_index.numpy().T
    train_edges, test_edges = train_test_split(edges, test_size=test_size, random_state=seed)
    train_edges, val_edges = train_test_split(train_edges, test_size=val_size, random_state=seed)

    return train_edges, val_edges, test_edges

# J11e: the unit the 6-2-2 split operates on. "edge" is the incumbent. "pair" splits on
# DISTINCT (user, food) pairs and keeps every repeat of a pair inside one split. Set via
# main.py --split_unit.
SPLIT_UNIT = 'edge'


def split_data_new(edge_index, edge_label_index, test_size=0.2, val_size=0.25, seed=42):
    # Split 6-2-2
    edges = edge_index.numpy().T

    # ---- J11e, 2026-08-30. LEAKAGE BY DUPLICATION -------------------------------------
    # The NHANES benchmark's edge set is a MULTISET of eating events: 314,224 edges over only
    # 226,652 distinct (user, food) pairs -- 27.87% duplicates. A uniform split over EDGES
    # therefore places the same (user, food) pair in train AND test, so part of the test set
    # is memorisable rather than predictable. (The Indic and NNMB arms are unaffected: both
    # are deduplicated at construction, measured 0.00%.)
    #
    # Two defensible repairs, and dropping duplicates is NOT obviously the right one --
    # eating the same food twice is real signal about preference strength. So the default
    # repair splits on distinct PAIRS and assigns every repeat of a pair to that pair's
    # split: the frequency signal survives in training, and no pair spans the boundary.
    if SPLIT_UNIT == 'pair':
        import numpy as _np
        pairs, inverse = _np.unique(edges, axis=0, return_inverse=True)
        p_train, p_test = train_test_split(_np.arange(len(pairs)), test_size=test_size,
                                           random_state=seed)
        p_train, p_val = train_test_split(p_train, test_size=val_size, random_state=seed)
        m_train, m_val, m_test = (_np.zeros(len(pairs), bool) for _ in range(3))
        m_train[p_train] = True; m_val[p_val] = True; m_test[p_test] = True
        train_edges = edges[m_train[inverse]]
        val_edges = edges[m_val[inverse]]
        test_edges = edges[m_test[inverse]]
    else:
        train_edges, test_edges = train_test_split(edges, test_size=test_size, random_state=seed)
        train_edges, val_edges = train_test_split(train_edges, test_size=val_size, random_state=seed)

    train_edge_index = torch.LongTensor(train_edges).T
    val_edge_index = torch.LongTensor(val_edges).T
    test_edge_index = torch.LongTensor(test_edges).T

    def get_pos_neg_edge_indices(edge_label_index, edge_index):
        # Convert edge_label_index to a set of tuples for easy comparison
        edge_label_set = set([tuple(edge_label_index[:, i].tolist()) for i in range(edge_label_index.size(1))])
        # Identify positive edges in edge_index
        pos_edge_index = torch.tensor([edge for edge in edge_index.t().tolist() if tuple(edge) in edge_label_set]).t()
        # Identify negative edges in edge_index
        neg_edge_index = torch.tensor([edge for edge in edge_index.t().tolist() if tuple(edge) not in edge_label_set]).t()
        return pos_edge_index, neg_edge_index

    # Get positive and negative edges for train, valid, and test sets
    pos_train_edge_index, neg_train_edge_index = get_pos_neg_edge_indices(edge_label_index, train_edge_index)
    pos_val_edge_index, neg_val_edge_index = get_pos_neg_edge_indices(edge_label_index, val_edge_index)
    pos_test_edge_index, neg_test_edge_index = get_pos_neg_edge_indices(edge_label_index, test_edge_index)

    return train_edge_index, val_edge_index, test_edge_index, \
            pos_train_edge_index, neg_train_edge_index, pos_val_edge_index, neg_val_edge_index, \
            pos_test_edge_index, neg_test_edge_index



# J11b: which negative sampler sample_mini_batch uses. "uniform" is the incumbent and is what
# every existing number was produced with; "structured" uses torch_geometric's user-aware
# negatives. Set via main.py --neg_sampling.
NEGATIVE_SAMPLING = 'uniform'


def sample_mini_batch(batch_size, edge_index, seed=42):
    """Randomly samples indices of a minibatch given an adjacency matrix

    Args:
        batch_size (int): minibatch size
        edge_index (torch.Tensor): 2 by N list of edges

    Returns:
        tuple: user indices, positive item indices, negative item indices
    """
    # torch_geometric.seed_everything(seed)
    # num_nodes bounds the negative draw to the ITEM space (see NEGATIVE_SAMPLING below).
    _n_items = int(edge_index[1].max()) + 1
    edges = structured_negative_sampling(edge_index, num_nodes=_n_items)
    edges = torch.stack(edges, dim=0)
    indices = random.choices(
        [i for i in range(edges[0].shape[0])], k=batch_size)
    batch = edges[:, indices]
    user_indices, pos_item_indices, struct_neg = batch[0], batch[1], batch[2]

    # J11b, 2026-08-30. `structured_negative_sampling` already returns a USER-AWARE negative
    # per triple -- an item that user has NOT interacted with. The incumbent discarded it and
    # drew `torch.randint(0, max_id - 1)` instead, which has two defects:
    #   (1) the exclusive bound `max-1` means the two highest item ids can NEVER be sampled as
    #       negatives, so those items are never pushed down for any user;
    #   (2) the draw is not user-aware, so a "negative" may be an item the user actually
    #       consumed -- BPR then trains to rank a true positive below another positive.
    # NEGATIVE_SAMPLING selects which one runs. "uniform" is the incumbent and reproduces every
    # existing number; "structured" uses the negatives that were already computed and thrown
    # away, at no extra cost.
    if NEGATIVE_SAMPLING == 'structured':
        # NOTE, and this is why the incumbent's randint existed at all:
        # `structured_negative_sampling` treats the graph as HOMOGENEOUS and draws negatives
        # over max(node_id), not over the item space. On this bipartite graph that means
        # negatives up to num_users -- measured on benchmark_indic_all, 25,543 of 45,653
        # (56%) exceed num_items and would index items_emb out of bounds (a CUDA device-side
        # assert). So the structured negatives must be drawn with num_nodes bounded to the
        # ITEM space; only then are they both in range and user-aware.
        neg_item_indices = struct_neg
    else:
        neg_item_indices = torch.randint(0, int(edge_index[1].max()-1),
                                         size=(batch_size,), dtype=torch.long)
    return user_indices, pos_item_indices, neg_item_indices


def bpr_loss(users_emb_final, users_emb_0, pos_items_emb_final, pos_items_emb_0, neg_items_emb_final, neg_items_emb_0,
             lambda_val):
    """Bayesian Personalized Ranking Loss as described in https://arxiv.org/abs/1205.2618

    Args:
        users_emb_final (torch.Tensor): e_u_k
        users_emb_0 (torch.Tensor): e_u_0
        pos_items_emb_final (torch.Tensor): positive e_i_k
        pos_items_emb_0 (torch.Tensor): positive e_i_0
        neg_items_emb_final (torch.Tensor): negative e_i_k
        neg_items_emb_0 (torch.Tensor): negative e_i_0
        lambda_val (float): lambda value for regularization loss term

    Returns:
        torch.Tensor: scalar bpr loss value
    """
    reg_loss = lambda_val * (users_emb_0.norm(2).pow(2) +
                             pos_items_emb_0.norm(2).pow(2) +
                             neg_items_emb_0.norm(2).pow(2))  # L2 loss

    pos_scores = torch.mul(users_emb_final, pos_items_emb_final)
    pos_scores = torch.sum(pos_scores, dim=-1)  # predicted scores of positive samples
    neg_scores = torch.mul(users_emb_final, neg_items_emb_final)
    neg_scores = torch.sum(neg_scores, dim=-1)  # predicted scores of negative samples

    # This encourages the model to rank positive items higher than negative ones
    # B5 fix 2026-08-29: was -mean(log(sigmoid(x))). In fp32, sigmoid(x) rounds to exactly
    # 0.0 for x < about -103, so log(...) returns -inf and every downstream gradient becomes
    # NaN. F.logsigmoid is the same function computed stably (it is what utils.py:1052
    # already used) -- this is a numerical fix, not a change of objective.
    bpr_loss = -torch.mean(torch.nn.functional.logsigmoid(pos_scores - neg_scores))

    # Total loss is the sum of BPR loss and regularization
    loss = bpr_loss + reg_loss

    return loss


def jaccard_similarity(user_tags, item_tags):
    intersection = torch.sum(torch.min(user_tags, item_tags), dim=1).float()
    union = torch.sum(torch.max(user_tags, item_tags), dim=1).float()
    jaccard = intersection / (union + 1e-8)  # Add small epsilon to avoid division by zero
    return jaccard


def health_loss(users_emb_final, pos_items_emb_final, neg_items_emb_final, user_tags_batch, pos_item_tags_batch, neg_item_tags_batch):
    pos_scores = torch.mul(users_emb_final, pos_items_emb_final)
    pos_scores = torch.sum(pos_scores, dim=-1)  # predicted scores of positive samples
    neg_scores = torch.mul(users_emb_final, neg_items_emb_final)
    neg_scores = torch.sum(neg_scores, dim=-1)  # predicted scores of negative samples

    # Calculate cosine similarity between user and food tag vectors
    pos_jaccard = jaccard_similarity(user_tags_batch, pos_item_tags_batch)
    neg_jaccard = jaccard_similarity(user_tags_batch, neg_item_tags_batch)
    jaccard = ((pos_jaccard - neg_jaccard) + 1 ) / 2
  
    # Calculate the health loss
    # B6 fix 2026-08-29: was -mean(log(jaccard * sigmoid(x))). `jaccard` here is
    # ((pos_j - neg_j) + 1) / 2, which is EXACTLY 0 whenever pos_j = 0 and neg_j = 1 -- i.e.
    # the user's tag set has no overlap with the positive item and exactly equals the sampled
    # negative item's. log(0) = -inf, so the loss becomes +inf and MGDA then crashes with
    # UnboundLocalError, naming neither the loss nor the infinity.
    #
    # Rare on the NHANES arm, where users carry denser tags; common on any corpus with sparse
    # user tags. The IndicRecipeNutri arm averages 0.54 tags per user and hits it at epoch 207.
    #
    # The clamp is applied to the PRODUCT rather than splitting the log, so the result is
    # bit-identical wherever the original was finite -- which is what makes this fix
    # non-retroactive: the NHANES baseline ran to completion with a finite loss, so it never
    # reached the clamp, and its numbers are unchanged (verified: 0.10916 / 0.08953 to every
    # digit before and after).
    _hz = torch.mul(jaccard, torch.sigmoid(pos_scores - neg_scores))
    health_loss = -torch.mean(torch.log(torch.clamp(_hz, min=1e-12)))

    return health_loss


def diversity_loss(users_emb_final, pos_items_emb_final, neg_items_emb_final, user_features_batch, pos_item_features_batch, neg_item_features_batch, k=20):
    def get_top_k_recommendations(user_emb, item_emb, k=10):
        scores = torch.matmul(user_emb, item_emb.T)
        _, top_k_indices = torch.topk(scores, k=k, dim=1)
        return top_k_indices
    
    def get_mean_similarity(user_features_batch, item_features_batch, k):
        # Get the top K item indices for each user
        top_k_indices = get_top_k_recommendations(user_features_batch, item_features_batch, k)
        top_k_item_embs = item_features_batch[top_k_indices]

        # Calculate the cosine similarities for all pairs in the top K items
        similarities = cosine_similarity(
            top_k_item_embs.unsqueeze(2),  # Shape: (num_users, k, 1, embedding_dim)
            top_k_item_embs.unsqueeze(1),  # Shape: (num_users, 1, k, embedding_dim)
            dim=3
        )

        # Select the upper triangular part of the similarity matrix, excluding the diagonal
        upper_triangular_indices = torch.triu_indices(k, k, 1)
        selected_similarities = similarities[:, upper_triangular_indices[0], upper_triangular_indices[1]]

        # Calculate the mean similarity for each user
        return selected_similarities.mean(dim=1)

    pos_similarity = get_mean_similarity(user_features_batch, pos_item_features_batch, k)
    neg_similarity = get_mean_similarity(user_features_batch, neg_item_features_batch, k)

    pos_scores = torch.mul(users_emb_final, pos_items_emb_final)
    pos_scores = torch.sum(pos_scores, dim=-1)  # predicted scores of positive samples
    neg_scores = torch.mul(users_emb_final, neg_items_emb_final)
    neg_scores = torch.sum(neg_scores, dim=-1)  # predicted scores of negative samples

    # Calculate and return the diversity loss
    # B5 fix 2026-08-29 -- this is the site that actually detonated. The argument here is a
    # PRODUCT of a similarity gap and a score gap, so it grows roughly quadratically as the
    # embeddings train; on the Indic graph it went past the fp32 underflow point around
    # epoch 200-300, log(0) returned -inf, `sim` reported a NaN gradient, and MGDA's
    # _min_norm_2d then left `sol` unassigned and crashed with UnboundLocalError -- an
    # error message that names neither the loss nor the NaN.
    loss = -torch.mean(torch.nn.functional.logsigmoid(
        torch.mul(pos_similarity - neg_similarity, pos_scores - neg_scores)))
    return loss


def diversity_loss_slate(users_emb_final, pos_items_emb_final, neg_items_emb_final,
                         user_features_batch, pos_item_features_batch,
                         neg_item_features_batch, k=20):
    """The paper's Eq. (12), which the incumbent `diversity_loss` does not implement.

    J4, 2026-08-30. The paper defines diversity over the SLATE:

        L_div = - sum_u  ln sigma( (1 - sum_{i,j in N_u} cos(f_i, f_j)) * y_ui )

    with N_u "all predicted food embeddings of a user" -- a property of the recommended SET.
    The incumbent instead computes a DIFFERENCE of two mean similarities (the positive slate
    versus the negative slate) multiplied by a SCORE GAP. That is a different quantity: it
    rewards the positive slate being more diverse than the negative one, which is not what
    "diversity of the recommendation" means, and it is not set-level at all.

    Both are kept and selectable, because the incumbent is what produced every existing
    number and deleting it would make the two incomparable.

    KNOWN LIMITATION, stated rather than hidden: a faithful N_u is the model's top-K over the
    FULL item table. Inside the minibatch only the sampled items are available, so the slate
    here is the top-k of the batch's positive items -- the same approximation the incumbent
    makes. It is faithful in FORM (1 - mean pairwise cosine, times the score) and approximate
    in the slate's provenance.
    """
    def slate_ild(item_features, kk):
        top = min(kk, item_features.size(0))
        embs = item_features[:top]
        sim = cosine_similarity(embs.unsqueeze(1), embs.unsqueeze(0), dim=2)
        iu = torch.triu_indices(top, top, 1)
        if iu.size(1) == 0:
            return torch.zeros((), device=item_features.device)
        return sim[iu[0], iu[1]].mean()

    ild = 1.0 - slate_ild(pos_item_features_batch, k)     # intra-list diversity of the slate
    pos_scores = torch.sum(torch.mul(users_emb_final, pos_items_emb_final), dim=-1)
    # logsigmoid for the same fp32 reason as B5: log(sigmoid(x)) underflows below x ~ -103.
    return -torch.mean(torch.nn.functional.logsigmoid(ild * pos_scores))


# helper function to get N_u
def get_user_positive_items(edge_index):
    """Generates dictionary of positive items for each user

    Args:
        edge_index (torch.Tensor): 2 by N list of edges

    Returns:
        dict: dictionary of positive items for each user
    """
    user_pos_items = {}
    for i in range(edge_index.shape[1]):
        user = edge_index[0][i].item()
        item = edge_index[1][i].item()
        if user not in user_pos_items:
            user_pos_items[user] = []

        user_pos_items[user].append(item)
    return user_pos_items


# computes recall@K and precision@K
def RecallPrecision_ATk(groundTruth, r, k, per_user=None):
    """Computers recall @ k and precision @ k

    Args:
        groundTruth (list): list of lists containing highly rated items of each user
        r (list): list of lists indicating whether each top k item recommended to each user
            is a top k ground truth item or not
        k (int): determines the top k items to compute precision and recall on
        per_user (dict|None): C-2 collector. When a dict is passed, the per-user recall
            vector is stored in it under 'recall'. None reproduces the incumbent exactly.

    Returns:
        tuple: recall @ k, precision @ k
    """
    # Binary item recommendation: repeated events are ONE relevant food.
    user_num_liked = distinct_relevance_counts(groundTruth, device=r.device)
    metrics = binary_metrics_from_hits(r, user_num_liked, k)
    # ---- C-2, 2026-09-02. THE PER-USER VECTOR ALREADY EXISTS HERE ---------------------
    # A paired bootstrap needs the per-user difference, and the aggregate this function
    # returns is exactly torch.mean() of the vector below. Capturing that vector rather than
    # reimplementing recall@k in the bootstrap tool is what makes the dump provably the same
    # quantity as the printed number: a second implementation could only ever be *believed*
    # to agree. (setup/bootstrap_ci.py has such a second implementation, per_user_metrics();
    # it is fine for the baseline comparison it was written for but it is not this code path.)
    recall_per_user = metrics['recall']
    if per_user is not None:
        per_user['recall'] = recall_per_user.detach().cpu().numpy().copy()
        per_user['n_relevant'] = user_num_liked.detach().cpu().numpy().astype('int64')
    recall = torch.mean(recall_per_user)
    precision = metrics['precision'].mean()
    return recall.item(), precision.item()


# computes NDCG@K
def NDCGatK_r(groundTruth, r, k, per_user=None):
    """Computes Normalized Discounted Cumulative Gain (NDCG) @ k

    Args:
        groundTruth (list): list of lists containing highly rated items of each user
        r (list): list of lists indicating whether each top k item recommended to each user
            is a top k ground truth item or not
        k (int): determines the top k items to compute ndcg on
        per_user (dict|None): C-2 collector; see RecallPrecision_ATk. Stores 'ndcg'.

    Returns:
        float: ndcg @ k
    """
    assert len(r) == len(groundTruth)

    counts = distinct_relevance_counts(groundTruth, device=r.device)
    ndcg = binary_metrics_from_hits(r, counts, k)['ndcg']
    if per_user is not None:                 # C-2: see RecallPrecision_ATk
        per_user['ndcg'] = ndcg.detach().cpu().numpy().copy()
    return torch.mean(ndcg).item()


def calculate_health_score(users, top_K_items, user_tag, food_tag):
    """Calculates the health score based on the presence of at least one common tag between user and food tags."""
    # Ensure tensors are on the CPU
    user_tags = user_tag[users].cpu()  # Shape: (num_users, num_tags)
    recommended_items = top_K_items[users].cpu()  # Shape: (num_users, k)
    
    # Get the food tags for the top K items for all users
    food_tags = food_tag[recommended_items].cpu()  # Shape: (num_users, k, num_tags)

    # Expand dimensions for broadcasting
    user_tags_expanded = user_tags.unsqueeze(1)  # Shape: (num_users, 1, num_tags)
    
    # Calculate if there's at least one common tag (intersection > 0)
    common_tag = torch.logical_and(user_tags_expanded, food_tags).sum(dim=2) > 0  # Shape: (num_users, k)

    # Calculate the proportion of healthy foods for each user
    healthy_foods_ratio = common_tag.float().mean(dim=1)  # Shape: (num_users)
    
    # Calculate the average health score across all users
    health_score = healthy_foods_ratio.mean().item()
    
    return health_score

def calculate_average_health_tags(users, top_K_items, food_tags):
    """Calculates the average number of health tags each user has been recommended."""
    # Ensure tensors are on the CPU
    recommended_items = top_K_items[users].cpu()  # Shape: (num_users, k)
    
    # Get the food tags for the top K items for all users
    food_tags_recommended = food_tags[recommended_items]  # Shape: (num_users, k, num_tags)
    
    # J11d, 2026-08-30. The paper defines AvgTags@20 as "the number of DIFFERENT tags a user
    # has been recommended in sum" -- a count of DISTINCT tags over the slate. The incumbent
    # summed the tag vector per food and averaged over the K items, which counts tag
    # OCCURRENCES and rises with slate size and with tag-dense foods. The two are different
    # quantities and the incumbent is not the paper's.
    #
    # Both are returned so no existing number becomes unreproducible: the first element is the
    # incumbent (what every prior run reported), the second is the paper's definition.
    tags_per_food = food_tags_recommended.sum(dim=2)          # (num_users, k) occurrences
    avg_tags_across_users = tags_per_food.mean(dim=1).mean().item()

    # distinct tags per user across the whole slate
    distinct_per_user = (food_tags_recommended.sum(dim=1) > 0).sum(dim=1).float()
    avg_distinct = distinct_per_user.mean().item()

    calculate_average_health_tags.last_distinct = avg_distinct
    return avg_tags_across_users

def calculate_percentage_recommended_foods(users, top_K_items, num_foods):
    """Calculates the percentage of foods that have been recommended in top k at least once."""
    recommended_items = top_K_items[users].cpu().flatten().unique()  # Get unique recommended items
    percentage_recommended = len(recommended_items) / num_foods
    
    return percentage_recommended


def get_metrics(model, user_tags, food_tags, edge_index, exclude_edge_indices, k, users_emb_final, items_emb_final,
                per_user=None):
    """Computes the evaluation metrics: recall, precision, and ndcg @ k

    Args:
        model (LighGCN): lightgcn model
        edge_index (torch.Tensor): 2 by N list of edges for split to evaluate
        exclude_edge_indices ([type]): 2 by N list of edges for split to discount from evaluation
        k (int): determines the top k items to compute metrics on
        per_user (dict|None): C-2 collector. Filled with 'users', 'recall', 'ndcg' and
            'n_relevant', all aligned to each other. None reproduces the incumbent exactly.

    Returns:
        tuple: recall @ k, precision @ k, ndcg @ k
    """
    user_embedding = users_emb_final
    item_embedding = items_emb_final

    # --- B1 guard 2026-08-29 (strengthened same day) ----------------------------
    # Both the top-K lookup (`top_K_items[user]`) and the exclusion mask
    # (`rating[exclude_users, exclude_items]`) index `rating` by REAL user ID, so
    # `user_embedding` must be the full per-user table.
    #
    # The first version of this guard only asserted `max_user_id < rows`, which the
    # actual defect walks straight through: the edge-indexed table is LARGER than the
    # user table (62,845 test edges vs 8,170 users), so every real user id is in range.
    # Caught by setup/gate_project.py. The authoritative count is model.num_users, and
    # `model` was already being passed into this function unused.
    _num_users = user_embedding.size(0)
    _declared = getattr(model, 'num_users', None)
    if _declared is not None:
        assert _num_users == _declared, (
            f"get_metrics: user embedding table has {_num_users} rows but the model declares "
            f"{_declared} users. The caller passed an edge-indexed tensor instead of the full "
            f"per-user table (defect B1)."
        )
    elif edge_index.numel():
        # No model to ask. Fall back on the defect's signature: an edge-indexed table has
        # exactly one row per evaluated edge.
        assert _num_users != edge_index.size(1), (
            f"get_metrics: user embedding table has exactly as many rows ({_num_users}) as the "
            f"eval split has edges. That is the edge-indexed-score-matrix defect (B1)."
        )
    if edge_index.numel():
        _max_uid = int(edge_index[0].max().item())
        assert _max_uid < _num_users, (
            f"get_metrics: user embedding table has {_num_users} rows but the eval split "
            f"references user id {_max_uid} (defect B1)."
        )
    for _ex in exclude_edge_indices:
        if _ex is not None and _ex.numel():
            assert int(_ex[0].max().item()) < _num_users, (
                "get_metrics: exclude_edge_index references a user id outside the "
                "embedding table (defect B1)."
            )
    # --- end B1 guard ----------------------------------------------------------

    # get ratings between every user and item - shape is num users x num movies
    rating = torch.matmul(user_embedding, item_embedding.T)

    for exclude_edge_index in exclude_edge_indices:
        # gets all the positive items for each user from the edge index
        user_pos_items = get_user_positive_items(exclude_edge_index)
        # get coordinates of all edges to exclude
        exclude_users = []
        exclude_items = []
        for user, items in user_pos_items.items():
            exclude_users.extend([user] * len(items))
            exclude_items.extend(items)

        # set ratings of excluded edges to large negative value
        rating[exclude_users, exclude_items] = -(1 << 10)

    # get the top k recommended items for each user
    _, top_K_items = torch.topk(rating, k=k)

    # get all unique users in evaluated split
    users = edge_index[0].unique()
    test_user_pos_items = get_user_positive_items(edge_index)
    # convert test user pos items dictionary into a list
    test_user_pos_items_list = [
        test_user_pos_items[user.item()] for user in users]

    # determine the correctness of topk predictions
    r = []
    for user in users:
        ground_truth_items = test_user_pos_items[user.item()]
        label = list(map(lambda x: x in ground_truth_items, top_K_items[user]))
        r.append(label)
    r = torch.Tensor(np.array(r).astype('float'))

    recall, precision = RecallPrecision_ATk(test_user_pos_items_list, r, k, per_user=per_user)
    ndcg = NDCGatK_r(test_user_pos_items_list, r, k, per_user=per_user)
    if per_user is not None:
        # `users` is torch.unique() output, so it is sorted ascending; `r` and
        # test_user_pos_items_list were both built by iterating it in that same order. The
        # three arrays are therefore positionally aligned, and this is the id vector a paired
        # test must join two runs on -- two runs with --split_seed follow at DIFFERENT seeds
        # have different test users, and pairing them by position would silently compare
        # different people.
        per_user['users'] = users.detach().cpu().numpy().astype('int64')
    # Calculate health score
    health_score = calculate_health_score(users, top_K_items, user_tags, food_tags)

    # Calculate average health tags ratio
    avg_health_tags_ratio = calculate_average_health_tags(users, top_K_items, food_tags)
    
    # Calculate percentage of foods recommended
    num_foods = item_embedding.size(0)
    percentage_recommended_foods = calculate_percentage_recommended_foods(users, top_K_items, num_foods)

    return recall, precision, ndcg, health_score, avg_health_tags_ratio, percentage_recommended_foods


# wrapper function to evaluate model
def eval(model, feature_dict, user_tags, food_tags, edge_index, pos_edge_index, neg_edge_index,
               exclude_edge_indices, k, lambda_val,
         prop_edge_index=None, prop_pos_edge_index=None, prop_neg_edge_index=None,
         per_user=None):
    """Evaluates model loss and metrics including recall, precision, ndcg @ k

    Args:
        model (LighGCN): lightgcn model
        edge_index (torch.Tensor): 2 by N list of edges for split to evaluate
        sparse_edge_index (sparseTensor): sparse adjacency matrix for split to evaluate
        exclude_edge_indices ([type]): 2 by N list of edges for split to discount from evaluation
        k (int): determines the top k items to compute metrics on
        lambda_val (float): determines lambda for bpr loss

    Returns:
        tuple: bpr loss, recall @ k, precision @ k, ndcg @ k
    """
    # forward pass
    # ---- J11c, 2026-08-30. TEST-TIME STRUCTURE LEAKAGE ----------------------------
    # The incumbent propagates over `edge_index` -- the EVALUATION split's OWN edges --
    # so the model sees the very edges it is being asked to predict. The message-passing
    # graph must come from TRAINING data only; the eval split supplies ground truth, not
    # structure. `prop_edge_index` carries the training graph when the caller passes it.
    # Default None reproduces the incumbent exactly, so no existing number moves silently.
    _pe = edge_index if prop_edge_index is None else prop_edge_index
    _pp = pos_edge_index if prop_edge_index is None else prop_pos_edge_index
    _pn = neg_edge_index if prop_edge_index is None else prop_neg_edge_index
    users_emb_final, users_emb_0, items_emb_final, items_emb_0 = \
            model.forward(feature_dict, _pe, _pp, _pn)

    edges = structured_negative_sampling(
        edge_index, contains_neg_self_loops=False)
    user_indices, pos_item_indices, neg_item_indices = edges[0], edges[1], edges[2]
    # Ensure negative item indices are within valid range
    neg_item_indices = torch.randint(0, int(edge_index[1].max()-1), size=(len(neg_item_indices),), dtype=torch.long)

    # --- B1 fix 2026-08-29 -------------------------------------------------
    # The BPR-loss estimate below needs edge-indexed slices; get_metrics needs the
    # FULL per-user table. Before this fix the slice overwrote `users_emb_final`, so
    # get_metrics received a (num_edges, d) tensor, built a (num_edges, num_items)
    # score matrix, and then indexed it with real user IDs -- row i was the i-th
    # edge's user, not user i. Keep the two paths separate.
    # `items_emb_final` is never reindexed and is already the full per-item table.
    bpr_users_emb_final, bpr_users_emb_0 = users_emb_final[user_indices], users_emb_0[user_indices]
    pos_items_emb_final, pos_items_emb_0 = items_emb_final[pos_item_indices], items_emb_0[pos_item_indices]
    neg_items_emb_final, neg_items_emb_0 = items_emb_final[neg_item_indices], items_emb_0[neg_item_indices]
    # --- end B1 fix --------------------------------------------------------
    
    # Don't need it really but just for a rough estimate
    loss = bpr_loss(bpr_users_emb_final, bpr_users_emb_0, pos_items_emb_final, pos_items_emb_0,
                    neg_items_emb_final, neg_items_emb_0, lambda_val).item()

    recall, precision, ndcg, health_score, avg_health_tags_ratio, percentage_recommended_foods = \
        get_metrics(model, user_tags, food_tags, edge_index, exclude_edge_indices, k, users_emb_final, items_emb_final,
                    per_user=per_user)

    return loss, recall, precision, ndcg, health_score, avg_health_tags_ratio, percentage_recommended_foods


# wrapper function to evaluate model
def evaluation(model, user_tags, food_tags, edge_index, sparse_edge_index,
               exclude_edge_indices, k, lambda_val, share_food=None, 
               is_share=False, feature_dict=None, is_feature=True):
    """Evaluates model loss and metrics including recall, precision, ndcg @ k

    Args:
        model (LighGCN): lightgcn model
        edge_index (torch.Tensor): 2 by N list of edges for split to evaluate
        sparse_edge_index (sparseTensor): sparse adjacency matrix for split to evaluate
        exclude_edge_indices ([type]): 2 by N list of edges for split to discount from evaluation
        k (int): determines the top k items to compute metrics on
        lambda_val (float): determines lambda for bpr loss

    Returns:
        tuple: bpr loss, recall @ k, precision @ k, ndcg @ k
    """
    # get embeddings
    if is_share:
        users_emb_final, users_emb_0, items_emb_final, items_emb_0 = model.forward(
            feature_dict, sparse_edge_index)
    else:
        users_emb_final, users_emb_0, items_emb_final, items_emb_0 = model.forward(
            sparse_edge_index)
    edges = structured_negative_sampling(
        edge_index, contains_neg_self_loops=False)
    user_indices, pos_item_indices, neg_item_indices = edges[0], edges[1], edges[2]
    # Ensure negative item indices are within valid range
    neg_item_indices = torch.randint(0, int(edge_index[1].max()-1), size=(len(neg_item_indices),), dtype=torch.long)

    # --- B1 fix 2026-08-29 -------------------------------------------------
    # The BPR-loss estimate below needs edge-indexed slices; get_metrics needs the
    # FULL per-user table. Before this fix the slice overwrote `users_emb_final`, so
    # get_metrics received a (num_edges, d) tensor, built a (num_edges, num_items)
    # score matrix, and then indexed it with real user IDs -- row i was the i-th
    # edge's user, not user i. Keep the two paths separate.
    # `items_emb_final` is never reindexed and is already the full per-item table.
    bpr_users_emb_final, bpr_users_emb_0 = users_emb_final[user_indices], users_emb_0[user_indices]
    pos_items_emb_final, pos_items_emb_0 = items_emb_final[pos_item_indices], items_emb_0[pos_item_indices]
    neg_items_emb_final, neg_items_emb_0 = items_emb_final[neg_item_indices], items_emb_0[neg_item_indices]
    # --- end B1 fix --------------------------------------------------------
    
    loss = bpr_loss(bpr_users_emb_final, bpr_users_emb_0, pos_items_emb_final, pos_items_emb_0,
                    neg_items_emb_final, neg_items_emb_0, lambda_val).item()

    recall, precision, ndcg, health_score, avg_health_tags_ratio, percentage_recommended_foods = \
        get_metrics(model, user_tags, food_tags, edge_index, exclude_edge_indices, k, users_emb_final, items_emb_final)

    return loss, recall, precision, ndcg, health_score, avg_health_tags_ratio, percentage_recommended_foods


def get_user_pos_neg_indices(pos_edge_index, neg_edge_index, node_type, batch_size=2048):
    # Initialize lists to store the results
    user_indices = []
    pos_item_indices = []
    neg_item_indices = []
    offset = (node_type == 0).sum().item()
    # Iterate over unique users in the positive edge index
    for user in pos_edge_index[0].unique():
        # Create masks for the current user in positive and negative edge indices
        user_mask_pos = pos_edge_index[0] == user
        user_mask_neg = neg_edge_index[0] == user

        # Get the item indices corresponding to the current user
        pos_items = pos_edge_index[1][user_mask_pos]
        neg_items = neg_edge_index[1][user_mask_neg].unique()

        # Balance the number of negative items to match the number of positive items
        if len(neg_items) < len(pos_items):
            # If there are fewer negative items, sample additional items randomly to match
            additional_neg_items = torch.randint(offset, pos_edge_index.max().item() + 1, (len(pos_items) - len(neg_items),))
            neg_items = torch.cat([neg_items, additional_neg_items.to(neg_items.device)])
        else:
            # If there are more negative items, truncate to match the number of positive items
            neg_items = neg_items[:len(pos_items)]

        # Store the indices
        user_indices.extend([user] * len(pos_items))
        pos_item_indices.extend(pos_items.tolist())
        neg_item_indices.extend(neg_items.tolist())

    # Convert lists to tensors and ensure the final tensors are of shape (1, N)
    user_indices = torch.tensor(user_indices, dtype=torch.long).unsqueeze(0)
    pos_item_indices = torch.tensor(pos_item_indices, dtype=torch.long).unsqueeze(0)
    neg_item_indices = torch.tensor(neg_item_indices, dtype=torch.long).unsqueeze(0)

    pos_item_indices -= offset
    neg_item_indices -= offset

    idx = torch.randint(0, user_indices.size(0), (batch_size,))

    user_indices = user_indices[:, idx]
    pos_item_indices = pos_item_indices[:, idx]
    neg_item_indices = neg_item_indices[:, idx]

    # The final shape for each tensor in the output is (1, N)
    return user_indices, pos_item_indices, neg_item_indices


# J4: which diversity formulation pareto_loss uses. "pairwise" is the incumbent and is what
# every existing number was produced with; "slate" is the paper's Eq. (12). Set via
# main.py --diversity.
DIVERSITY_MODE = "pairwise"

# E1, 2026-09-02: which rule combines the three task gradients. "mgda" is the incumbent --
# Sener & Koltun Frank-Wolfe min-norm -- and reproduces every existing number bit-for-bit.
# See code/mtl_solvers.py. Set via main.py --mtl.
MTL_METHOD = "mgda"


def pareto_loss(model, users_emb_final, users_emb_0, pos_items_emb_final, pos_items_emb_0, neg_items_emb_final, neg_items_emb_0, 
                user_features_batch, pos_item_features_batch, neg_item_features_batch, 
                user_tags_batch, pos_item_tags_batch, neg_item_tags_batch, LAMBDA):
            
    loss_data = {}
    grads = {}
    grad_params = None          # E1: params corresponding to the gradient lists, in order
    tasks = ['bpr', 'sim', 'health']
    for task in tasks:
        if task == 'bpr':
            loss = bpr_loss(users_emb_final, users_emb_0, pos_items_emb_final,
                    pos_items_emb_0, neg_items_emb_final, neg_items_emb_0, LAMBDA)
        elif task == 'sim':
            # J4: DIVERSITY_MODE selects the incumbent pairwise form or the paper's Eq. (12)
            # set-level form. See diversity_loss_slate's docstring for why they differ.
            _div = diversity_loss_slate if DIVERSITY_MODE == 'slate' else diversity_loss
            loss = _div(users_emb_final, pos_items_emb_final, neg_items_emb_final,
                        user_features_batch, pos_item_features_batch, neg_item_features_batch)
        elif task == 'health':
            loss = health_loss(users_emb_final, pos_items_emb_final, neg_items_emb_final, 
                                         user_tags_batch, pos_item_tags_batch, neg_item_tags_batch)
        else:
            raise ValueError('Unknown task') 
        loss_data[task] = loss
        grads[task] = []
        _grad_params = []          # E1: the params this task's list corresponds to, IN ORDER
        loss.backward(retain_graph=True)
        for param in model.parameters():
            if param.grad is not None:
                grads[task].append(param.grad.data.detach().cpu())
                _grad_params.append(param)
        # E1: the incumbent silently assumes every task yields the SAME parameter subset --
        # true only because all three losses touch the embedding tables. It is not guaranteed
        # (I11: 2 of 33 params received gradient before the SGSL repair, 33 of 33 after), and
        # a gradient-space method writing a misaligned list would corrupt the step in a way
        # nothing downstream would flag. Assert it instead of assuming it.
        if grad_params is None:
            grad_params = _grad_params
        elif len(_grad_params) != len(grad_params):
            raise RuntimeError(
                "pareto_loss: task %r produced gradients for %d parameters but an earlier "
                "task produced %d. The per-task gradient lists are not aligned, so no "
                "combination rule can be applied to them. This is the I11 dead-gradient "
                "condition changing between tasks." % (task, len(_grad_params), len(grad_params)))
        model.zero_grad()
    # ---- E1, 2026-09-02. The combination rule is now a parameter. -------------------
    # `mtl_solvers.combine` returns EITHER weights over the losses OR a combined gradient,
    # never both, because the two integrate differently: weights form a scalar loss that is
    # backwarded once, while a combined gradient is written straight into param.grad and
    # must NOT be backwarded again. Conflating them silently changes the optimiser step.
    #
    # method='mgda' is the incumbent and is bit-identical to the code this replaced:
    # same l2 normalisation, same Frank-Wolfe solver, same application of the resulting
    # weights to the UNNORMALISED losses.
    from mtl_solvers import combine as _mtl_combine
    sol, combined_grad = _mtl_combine(grads, loss_data, tasks, method=MTL_METHOD)

    model.zero_grad()
    actual_loss = 0
    for _i, l in loss_data.items():
        actual_loss += l

    if combined_grad is not None:
        # Gradient-space methods (pcgrad, cagrad). Write the combined gradient directly and
        # hand the caller a DETACHED scalar so `loss.backward()` upstream is a no-op --
        # backwarding here would overwrite what we just wrote.
        assert len(grad_params) == len(combined_grad), (
            "combined gradient has %d entries for %d parameters"
            % (len(combined_grad), len(grad_params)))
        for p, g in zip(grad_params, combined_grad):
            p.grad = g.detach().clone().to(p.device)
        return actual_loss.detach(), loss_data, actual_loss

    loss = 0
    for i, l in loss_data.items():
        loss += float(sol[i]) * l

    return loss, loss_data, actual_loss

# =========================================================================================
# REFERENCE BASELINES (historical audit G3.4 / H15 / H16), added 2026-08-29
# =========================================================================================
class _BaselineModel:
    """Minimal stand-in so baselines run through get_metrics UNCHANGED.

    get_metrics touches `model` only for the B1 guard (`model.num_users`); everything else
    is `users_emb_final @ items_emb_final.T`. So a baseline can be expressed AS EMBEDDINGS
    and evaluated through the identical top-K logic, the identical exclusion masks and the
    identical health/diversity metrics. That is the whole point -- a baseline computed by a
    separate code path would not be comparable, and the difference would be unattributable.
    """

    def __init__(self, num_users):
        self.num_users = num_users


def ease_embeddings(num_users, num_items, train_edge_index, lam=250.0, device="cpu"):
    """EASE^R (Steck, WWW 2019) expressed as (users_emb, items_emb), like every other baseline.

    T-05, 2026-09-03. The draft's section 2.2 states that EASE "is the linear model used as a
    comparator here" and lists it in the C-002 claim manifest. **It was never run.** The
    artefacts carry `random`, `popularity` and `region_pop` and nothing else, so the paper
    asserts a comparator that does not exist -- in a paper that positions itself squarely in the
    tradition that comparator defines (Ferrari Dacrema et al. 2019/2021, Rendle et al. 2020).

    CLOSED FORM.  With X the binary user-item matrix over TRAIN edges,

        G = X'X + lam*I ;  P = G^-1 ;  B_ij = -P_ij / P_jj  (i != j) ;  B_jj = 0

    and the score matrix is X @ B. `get_metrics` scores `users_emb @ items_emb.T`, so

        users_emb = X            (num_users x num_items)
        items_emb = B.T          (num_items x num_items)

    reproduces X @ B exactly. The embedding "dimension" is therefore the catalogue size, which
    is unusual but is what makes EASE evaluable through the IDENTICAL top-K logic, exclusion
    masks and metric code as the model -- the property `_BaselineModel` exists to preserve. A
    baseline computed by a separate code path would not be comparable and the difference would
    be unattributable.

    WHY float64.  G is ill-conditioned at small `lam` on a concentrated catalogue (this
    project's arms reach Gini 0.85), and a float32 inverse there is not reliable. The
    memory cost on the largest arm is roughly 6,769^2 * 8 bytes = 366 MB per matrix.

    ON `lam`.  There is no default worth trusting. Rendle et al. 2020 is cited in the draft as
    the warrant that baseline tuning effort must be reported symmetrically, so the caller
    sweeps this on the VALIDATION split and never on test. See `--ease_lambdas` in main.py.
    """
    import torch as _t
    X = _t.zeros(num_users, num_items, dtype=_t.float64)
    if train_edge_index is not None and train_edge_index.numel():
        e = train_edge_index.cpu()
        X[e[0].long(), e[1].long()] = 1.0          # binary, not multiset: a repeated
                                                   # (user, food) eating event is one signal
    G = X.T @ X
    G.diagonal().add_(float(lam))
    P = _t.linalg.inv(G)
    d = _t.diagonal(P).clone()
    B = -P / d.unsqueeze(0)                        # B_ij = -P_ij / P_jj, column-scaled
    B.fill_diagonal_(0.0)                          # the no-self-similarity constraint that
                                                   # stops EASE from reproducing the input
    return X.float().to(device), B.T.contiguous().float().to(device)


def baseline_embeddings(kind, num_users, num_items, train_edge_index,
                        user_culture=None, food_culture=None, seed=42, device="cpu"):
    """Return (users_emb, items_emb) whose dot product IS the named baseline score.

        random       an untrained random projection -- the floor
        popularity   score(u, i) = train degree of i, identical for every user
        region_pop   score(u, i) = <culture_u, culture_i> + normalised popularity of i

    `region_pop` degenerates EXACTLY to `popularity` when either culture tensor is absent or
    all-zero. On the NNMB arm food.culture is all-zero by design (ingredients have no
    region), so the two baselines coincide there and the caller should say so rather than
    reporting them as two independent results.
    """
    import torch as _t
    g = _t.Generator().manual_seed(seed)

    if kind == "random":
        u = _t.randn(num_users, 8, generator=g)
        i = _t.randn(num_items, 8, generator=g)
        return u.to(device), i.to(device)

    deg = _t.zeros(num_items)
    if train_edge_index is not None and train_edge_index.numel():
        idx, cnt = _t.unique(train_edge_index[1].cpu(), return_counts=True)
        deg[idx] = cnt.float()
    pop = deg / (deg.max() + 1e-9)

    if kind == "popularity":
        return _t.ones(num_users, 1).to(device), pop.view(-1, 1).to(device)

    if kind == "region_pop":
        if (user_culture is None or food_culture is None
                or float(food_culture.abs().sum()) == 0.0):
            return (_t.ones(num_users, 1).to(device), pop.view(-1, 1).to(device))
        uc = user_culture.float().cpu()
        fc = food_culture.float().cpu()
        u = _t.cat([uc, _t.ones(num_users, 1)], dim=1)
        i = _t.cat([fc, pop.view(-1, 1)], dim=1)
        return u.to(device), i.to(device)

    raise ValueError("unknown baseline %r" % kind)


def report_baselines(graph, user_tags, food_tags, edge_index, exclude_edge_indices, k,
                     train_edge_index, device="cpu", label="test", per_user=None):
    """Evaluate every reference baseline through get_metrics and print a comparison block.

    Call this beside every GNN evaluation. A recommender result without a baseline beside it
    is not interpretable: on this project's own graphs, ranking by popularity alone reaches
    recall@20 = 0.2207 on NHANES against the trained model's 0.10916.
    """
    import torch as _t
    nU = int(graph["user"].num_nodes)
    nI = int(graph["food"].num_nodes)
    uc = getattr(graph["user"], "culture", None)
    fc = getattr(graph["food"], "culture", None)
    shim = _BaselineModel(nU)
    rows = []
    for kind in ("random", "popularity", "region_pop"):
        ue, ie = baseline_embeddings(kind, nU, nI, train_edge_index, uc, fc, device=device)
        # C-2: the baselines run through the SAME get_metrics, so their per-user vectors are
        # paired with the model's by construction -- same users, same order, same exclusions.
        # This is what a paired test of "does the model beat popularity" needs, and popularity
        # currently outranks all four MTL rules on this arm, so it is not an optional extra.
        _pu = {} if per_user is not None else None
        with _t.no_grad():
            r, p, n, hs, ahr, prf = get_metrics(shim, user_tags, food_tags, edge_index,
                                                exclude_edge_indices, k, ue, ie, per_user=_pu)
        if per_user is not None:
            per_user[kind] = _pu
        rows.append((kind, r, p, n, hs))
    degenerate = (fc is None or float(fc.abs().sum()) == 0.0)
    print("--- REFERENCE BASELINES (%s, same split, same exclusions, same get_metrics) ---"
          % label)
    for kind, r, p, n, hs in rows:
        note = ""
        if kind == "region_pop" and degenerate:
            note = "   [== popularity: food.culture is absent or all-zero]"
        print("  %-11s recall@%d=%.5f precision@%d=%.5f ndcg@%d=%.5f health=%.5f%s"
              % (kind, k, r, k, p, k, n, hs, note))
    return rows


# =========================================================================================
# PER-USER METRIC DUMP (TODO_AGENT_QUEUE C-2), added 2026-09-02
# =========================================================================================
def write_per_user(path, blocks, meta):
    """Write the per-user metric vectors collected by get_metrics(per_user=...).

    `blocks` maps a scorer name ('model', 'popularity', ...) to the dict get_metrics filled.
    Every block must carry the SAME user id vector: they were all scored on the same test
    split through the same code path, and if that ever stops being true the pairing in
    setup/e1_bootstrap.py is silently comparing different people. So it is asserted here
    rather than assumed downstream -- the assertion costs nothing and the failure it catches
    would be invisible in the output.

    Format follows the extension: .json for a readable artefact, .npz for anything large
    (8,170 users x 4 vectors x 4 scorers is 1.0 MB as JSON and 0.13 MB as npz).
    """
    import json as _json
    import numpy as _np
    import os as _os

    names = list(blocks)
    assert names, "write_per_user: nothing to write"
    ref = blocks[names[0]]['users']
    for nm in names[1:]:
        assert _np.array_equal(blocks[nm]['users'], ref), (
            "write_per_user: %r was scored on a different user set than %r. The per-user "
            "vectors are not paired and must not be written as if they were." % (nm, names[0]))

    d = _os.path.dirname(_os.path.abspath(path))
    if d:
        _os.makedirs(d, exist_ok=True)

    if str(path).lower().endswith('.json'):
        obj = {'meta': meta, 'users': ref.tolist()}
        for nm in names:
            obj[nm] = {kk: vv.tolist() for kk, vv in blocks[nm].items() if kk != 'users'}
        with open(path, 'w', encoding='utf-8') as fh:
            _json.dump(obj, fh, indent=1)
    else:
        flat = {'users': ref, 'meta_json': _np.array(_json.dumps(meta))}
        for nm in names:
            for kk, vv in blocks[nm].items():
                if kk != 'users':
                    flat['%s_%s' % (nm, kk)] = vv
        _np.savez_compressed(path, **flat)
    return path
