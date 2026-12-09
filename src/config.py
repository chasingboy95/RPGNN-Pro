"""Unified dataset groups and hyperparameter protocols for ParityGNN experiments."""

MODERN_HETERO = {"roman-empire", "amazon-ratings", "minesweeper", "tolokers"}
CLASSIC_HETERO = {"texas", "cornell", "wisconsin", "actor"}
HOMOPHILIC = {"cora", "citeseer", "pubmed"}
BINARY_DATASETS = {"minesweeper", "tolokers"}

ALL_DATASETS = (
    "roman-empire",
    "amazon-ratings",
    "minesweeper",
    "tolokers",
    "texas",
    "cornell",
    "wisconsin",
    "actor",
    "cora",
    "citeseer",
    "pubmed",
)


def is_binary_dataset(dataset: str) -> bool:
    return dataset.lower() in BINARY_DATASETS


def get_hparams(dataset: str) -> dict:
    """Unified 3-group hyperparameter protocol shared across ParityGNN and all baselines.

    - Modern large heterophilic graphs: hidden=128, dropout=0.3, lr=0.005, alpha=0.50
    - Homophilic citation graphs:       hidden=64,  dropout=0.6, lr=0.010, alpha=0.15
    - Classic small heterophilic graphs: hidden=64, dropout=0.6, lr=0.010, alpha=0.50
    """
    ds = dataset.lower()
    if ds in MODERN_HETERO:
        return dict(
            alpha=0.50,
            temp=0.2,
            top_m=32,
            hidden=128,
            dropout=0.3,
            lr=0.005,
            wd=5e-4,
        )
    if ds in HOMOPHILIC:
        return dict(
            alpha=0.15,
            temp=0.2,
            top_m=32,
            hidden=64,
            dropout=0.6,
            lr=0.01,
            wd=5e-4,
        )
    return dict(
        alpha=0.50,
        temp=0.2,
        top_m=32,
        hidden=64,
        dropout=0.6,
        lr=0.01,
        wd=5e-4,
    )
