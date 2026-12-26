"""HGCLR model. Equation numbers refer to Wang et al. (ACL 2022)."""
import math

import torch
import torch.nn.functional as F
from torch import nn


# The paper tuned its threshold and loss weight on WOS, which has 141 labels.
REFERENCE_LABELS = 141


def tree_structure(taxonomy):
    """Return the ancestor-or-self matrix and pairwise distances under a virtual root."""
    order = {key: i for i, key in enumerate(taxonomy.nodes)}
    ancestors = torch.zeros(len(order), len(order))
    for key, i in order.items():
        if len(taxonomy.get_parents(key)) > 1:
            raise ValueError('HGCLR needs a tree')
        ancestors[i, i] = 1
        for parent in taxonomy.get_ancestors(key):
            ancestors[i, order[parent]] = 1
    depth = ancestors.sum(1)
    distance = depth[:, None] + depth[None] - 2 * ancestors @ ancestors.T
    return ancestors, distance.long()


class GraphLayer(nn.Module):
    """One Transformer layer over all labels with spatial and edge biases (Eq. 4 and 5)."""

    def __init__(self, size, heads, distances, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.out = (nn.Linear(size, size) for _ in range(4))
        self.norm1, self.norm2 = nn.LayerNorm(size, eps=1e-12), nn.LayerNorm(size, eps=1e-12)
        self.up, self.down = nn.Linear(size, 4 * size), nn.Linear(4 * size, size)
        self.spatial = nn.Embedding(distances, 1)
        nn.init.zeros_(self.spatial.weight)
        self.dropout = nn.Dropout(dropout)

    def load_bert_layer(self, layer):
        """Start from a pretrained BERT layer. The structural biases stay at zero."""
        attention, output = layer.attention, layer.output
        for target, source in ((self.query, attention.self.query), (self.key, attention.self.key),
                               (self.value, attention.self.value), (self.out, attention.output.dense),
                               (self.norm1, attention.output.LayerNorm), (self.up, layer.intermediate.dense),
                               (self.down, output.dense), (self.norm2, output.LayerNorm)):
            target.load_state_dict(source.state_dict())

    def forward(self, x, distance, edge_bias):
        def split(y):
            return y.view(len(x), self.heads, -1).transpose(0, 1)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        bias = self.spatial(distance).squeeze(-1) + edge_bias
        weights = (q @ k.transpose(1, 2) / math.sqrt(q.shape[-1]) + bias).softmax(-1)
        mixed = (self.dropout(weights) @ v).transpose(0, 1).reshape(x.shape)
        x = self.norm1(x + self.dropout(self.out(mixed)))
        return self.norm2(x + self.dropout(self.down(F.gelu(self.up(x)))))


def nt_xent(a, b, temperature):
    """Contrastive loss over N positive pairs (Eq. 13 to 15)."""
    z = F.normalize(torch.cat([a, b]).float(), dim=-1)
    similarity = z @ z.T / temperature
    similarity.fill_diagonal_(float('-inf'))
    n = len(a)
    target = torch.arange(2 * n, device=z.device).roll(n)
    return F.cross_entropy(similarity, target)


class HGCLR(nn.Module):
    def __init__(self, encoder, taxonomy, name_ids, name_mask, graph='bert',
                 gamma=0.02, weight=0.1, temperature=1.0):
        super().__init__()
        if graph not in ('bert', 'graphormer'):
            raise ValueError(f'Unknown graph encoder {graph}')
        size, labels = encoder.config.hidden_size, len(taxonomy.nodes)
        self.encoder = encoder
        # Label probabilities shrink as the taxonomy grows, so scale the threshold with 1/k.
        self.gamma = gamma * REFERENCE_LABELS / labels
        self.weight, self.temperature = weight, temperature
        ancestors, distance = tree_structure(taxonomy)
        for name, value in dict(ancestors=ancestors, distance=distance, name_ids=name_ids,
                                name_mask=name_mask).items():
            self.register_buffer(name, value, persistent=False)
        self.label = nn.Embedding(labels, size)
        nn.init.normal_(self.label.weight, std=0.02)
        heads = encoder.config.num_attention_heads if graph == 'bert' else 8
        self.graph = GraphLayer(size, heads, int(distance.max()) + 1)
        if graph == 'bert':
            self.graph.load_bert_layer(encoder.encoder.layer[0])
        # One learnable scalar per edge to the parent (roots link to a virtual root).
        self.edge = nn.Parameter(torch.zeros(labels))
        self.token_query, self.label_key = nn.Linear(size, size), nn.Linear(size, size)
        self.project = nn.Sequential(nn.Linear(size, size), nn.ReLU(), nn.Linear(size, size))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(size, labels)

    @torch.no_grad()
    def start_at_frequencies(self, counts, documents):
        """Let the classifier start at the training frequencies instead of 50% for every label."""
        frequency = (counts + 0.5) / (documents + 1)
        self.classifier.bias.copy_(torch.logit(frequency))

    def edge_bias(self):
        """Mean edge weight on the path between every two labels (c_ij in Eq. 4)."""
        root = self.ancestors @ self.edge
        shared = (self.ancestors * self.edge) @ self.ancestors.T
        return (root[:, None] + root[None] - 2 * shared) / self.distance.clamp(min=1)

    def label_features(self):
        words = self.encoder.embeddings.word_embeddings(self.name_ids)
        mask = self.name_mask.unsqueeze(-1)
        names = (words * mask).sum(1) / mask.sum(1)
        return self.graph(self.label.weight + names, self.distance, self.edge_bias())

    def encode(self, embeddings, mask):
        return self.encoder(inputs_embeds=embeddings, attention_mask=mask).last_hidden_state[:, 0]

    def positive(self, embeddings, mask, targets):
        """Keep tokens that matter for the gold labels (Eq. 7 to 10 and 20)."""
        query, key = self.token_query(embeddings), self.label_key(self.label_features())
        scores = (query @ key.T).float() / math.sqrt(key.shape[-1])
        probability = (F.gumbel_softmax(scores, dim=-1) * targets[:, None]).sum(-1)
        keep = (probability > self.gamma).float()
        gate = keep * (probability + (1 - probability).detach())
        kept = (keep * mask).sum() / mask.sum()
        return embeddings * gate.unsqueeze(-1), kept.detach()

    @staticmethod
    def classification_loss(logits, targets):
        """Sum over labels (Eq. 18) in units that equal the label mean on WOS."""
        total = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction='sum')
        return total / (len(targets) * REFERENCE_LABELS)

    def forward(self, input_ids, attention_mask, targets=None):
        embeddings = self.encoder.embeddings.word_embeddings(input_ids)
        hidden = self.encode(embeddings, attention_mask)
        logits = self.classifier(self.dropout(hidden))
        if targets is None:
            return logits
        sample, kept = self.positive(embeddings, attention_mask, targets)
        positive = self.encode(sample, attention_mask)
        loss = self.classification_loss(logits, targets)
        positive_loss = self.classification_loss(self.classifier(self.dropout(positive)), targets)
        contrast = nt_xent(self.project(hidden), self.project(positive), self.temperature)
        total = loss + positive_loss + self.weight * contrast
        return total, dict(classification=loss.detach(), positive=positive_loss.detach(),
                           contrastive=contrast.detach(), kept=kept)
