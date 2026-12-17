"""
This script mirrors the final notebook experiment. It is kept
simple so that each processing decision is visible and easy to change.
The raw files are expected at:
    data/raw/iqtaps/iqtaps_clean.mat
    data/raw/iqtaps/iqtaps_Ds2.mat
    data/raw/iqtaps/iqtaps_ds3.mat
    data/raw/iqtaps/iqtaps_ds7.mat
The script does not export the large raw data or trained models.
"""


#   PLS check the notebooks for different models and various experiments.



from pathlib import Path
import gc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# The attack onset times are the values used in the project notebooks.
ATTACK_START = {"ds2": 110.1, "ds3": 118.9, "ds7": 110.0}
EPOCH_SECONDS = 2
N_TAPS = 41
I_COLS = [f"i_tap_{i:02d}" for i in range(1, N_TAPS + 1)]
Q_COLS = [f"q_tap_{i:02d}" for i in range(1, N_TAPS + 1)]
TAP_COLS = I_COLS + Q_COLS


def make_epochs(name: str, path: Path, onset: float | None = None) -> pd.DataFrame:
    """Load one IQ-tap recording and aggregate channels in 2-second epochs.
    Each MAT-file column is one raw observation. Rows 5-45 are I taps and
    rows 46-86 are Q taps. For each 2-second epoch, the same tap position from
    all channels is combined using its median absolute value.
    """
    raw = loadmat(path, variable_names=["iqtaps"])["iqtaps"].astype(np.float32)
    if raw.shape[0] != 86:
        raise ValueError(f"Expected 86 IQ-tap rows, received {raw.shape}")
    seconds = raw[1].astype(np.float64)
    txid = np.rint(raw[3]).astype(np.int32)
    epoch_id = np.floor(seconds / EPOCH_SECONDS).astype(np.int32)

    # Absolute values describe tap strength and avoid cancellation when different channels have opposite signs.
    i_taps = np.abs(raw[4:45].T)
    q_taps = np.abs(raw[45:86].T)
    rows = pd.DataFrame(
        np.hstack([i_taps, q_taps]),
        columns=TAP_COLS,
    )
    rows["epoch_id"] = epoch_id
    rows["rrt_seconds"] = seconds
    rows["txid"] = txid
    # All pre-attack observations are clean. Only post-onset observations keep the attack scenario label.
    if name == "clean":
        rows["label"] = "clean"
    else:
        rows["label"] = np.where(seconds < onset, "clean", name)

    grouped = rows.groupby("epoch_id", sort=True)
    tap_values = grouped[TAP_COLS].median().reset_index()
    info = grouped.agg(
        rrt_seconds=("rrt_seconds", "median"),
        n_ch=("txid", "nunique"),
        n_obs=("txid", "size"),
    ).reset_index()

    # Remove an epoch if it crosses the attack boundary and contains both clean and spoofed labels.
    labels = grouped["label"].agg(["nunique", "first"]).reset_index()
    labels = labels[labels["nunique"] == 1].rename(columns={"first": "label"})

    result = tap_values.merge(info, on="epoch_id")
    result = result.merge(labels[["epoch_id", "label"]], on="epoch_id")
    result["ds"] = name

    print(f"{name}: {len(seconds)} raw rows, {len(result)} usable epochs")

    # Release the large arrays before the next recording is loaded.
    del raw, i_taps, q_taps, rows
    gc.collect()
    return result


def make_model(n_trees: int = 150) -> Pipeline:
    """Create the classifier pipeline used by both tasks."""

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_trees,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def blocked_split(ep: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Make a 10-second test-block split with a 10-second train embargo.

    Test blocks are selected randomly, but neighbouring blocks from the same
    recording are removed from training. The embargoed rows are used in
    neither split, reducing temporal dependence between train and test.
    """

    work = ep.copy()
    work["block10"] = np.floor(work["rrt_seconds"] / 10).astype(int)
    work["block_key"] = work["ds"] + "_" + work["block10"].astype(str)

    blocks = work[["ds", "block10", "block_key"]].drop_duplicates()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_i = next(splitter.split(blocks, groups=blocks["block_key"]))
    test_blocks = blocks.iloc[test_i]

    test = work["block_key"].isin(test_blocks["block_key"])
    embargo = pd.Series(False, index=work.index)

    # One neighbouring 10-second block on each side is the embargo.
    for _, block in test_blocks.iterrows():
        same_recording = work["ds"].eq(block["ds"])
        nearby = (work["block10"] - block["block10"]).abs().le(1)
        embargo = embargo | (same_recording & nearby)

    train = (~test) & (~embargo)
    return train, test


def main() -> None:
    """Run the binary, multiclass, and external DS7 evaluations."""

    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "raw" / "iqtaps"

    ep = pd.concat(
        [
            make_epochs("clean", data / "iqtaps_clean.mat"),
            make_epochs("ds2", data / "iqtaps_Ds2.mat", ATTACK_START["ds2"]),
            make_epochs("ds3", data / "iqtaps_ds3.mat", ATTACK_START["ds3"]),
            make_epochs("ds7", data / "iqtaps_ds7.mat", ATTACK_START["ds7"]),
        ],
        ignore_index=True,
    )

    features = TAP_COLS + ["n_ch", "n_obs"]
    x = ep[features]
    binary_y = (ep["label"] != "clean").astype(int)
    multiclass_y = ep["label"]

    train, test = blocked_split(ep)
    print("\nBlocked split")
    print("train:", int(train.sum()))
    print("test:", int(test.sum()))
    print("embargo:", int((~train & ~test).sum()))

    # Binary clean-versus-spoofed model.
    binary_model = make_model()
    binary_model.fit(x.loc[train], binary_y.loc[train])
    binary_pred = binary_model.predict(x.loc[test])
    binary_score = binary_model.predict_proba(x.loc[test])[:, 1]
    print("\nBlocked binary result")
    print(
        classification_report(
            binary_y.loc[test],
            binary_pred,
            target_names=["clean", "spoofed"],
            digits=4,
            zero_division=0,
        )
    )
    print("roc_auc:", roc_auc_score(binary_y.loc[test], binary_score))

    ConfusionMatrixDisplay(
        confusion_matrix(binary_y.loc[test], binary_pred),
        display_labels=["clean", "spoofed"],
    ).plot(cmap="Blues")
    plt.title("10-second blocked IQ-tap binary model")
    plt.show()

    # Four-class clean/ds2/ds3/ds7 model using the same split.
    multiclass_model = make_model()
    multiclass_model.fit(x.loc[train], multiclass_y.loc[train])
    multiclass_pred = multiclass_model.predict(x.loc[test])
    multiclass_score = multiclass_model.predict_proba(x.loc[test])
    print("\nBlocked multiclass result")
    print(
        classification_report(
            multiclass_y.loc[test],
            multiclass_pred,
            digits=4,
            zero_division=0,
        )
    )

    classes = multiclass_model.classes_
    ConfusionMatrixDisplay(
        confusion_matrix(multiclass_y.loc[test], multiclass_pred, labels=classes),
        display_labels=classes,
    ).plot(cmap="Blues", xticks_rotation=45)
    plt.title("10-second blocked IQ-tap multiclass model")
    plt.show()

    # A multiclass model's non-clean probability gives a binary decision.
    clean_index = list(classes).index("clean")
    spoof_score = 1 - multiclass_score[:, clean_index]
    spoof_pred = (spoof_score >= 0.5).astype(int)
    print("\nBinary result from multiclass probabilities")
    print(
        classification_report(
            binary_y.loc[test],
            spoof_pred,
            target_names=["clean", "spoofed"],
            digits=4,
            zero_division=0,
        )
    )
    print("roc_auc:", roc_auc_score(binary_y.loc[test], spoof_score))

    # External DS7 holdout: no DS7 row is used during fitting.
    train_known = ep["ds"] != "ds7"
    test_ds7 = ep["ds"] == "ds7"
    external_model = make_model()
    external_model.fit(x.loc[train_known], binary_y.loc[train_known])
    external_pred = external_model.predict(x.loc[test_ds7])
    external_score = external_model.predict_proba(x.loc[test_ds7])[:, 1]
    print("\nExternal DS7 result")
    print(
        classification_report(
            binary_y.loc[test_ds7],
            external_pred,
            target_names=["clean", "spoofed"],
            digits=4,
            zero_division=0,
        )
    )
    print("roc_auc:", roc_auc_score(binary_y.loc[test_ds7], external_score))


if __name__ == "__main__":
    main()
