
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_ORDER_PATH = (
    PROJECT_ROOT /
    "models" /
    "day6_step6M_final_ensemble" /
    "feature_order.csv"
)

FEATURE_DF = pd.read_csv(FEATURE_ORDER_PATH)

if not {"column_index", "gene_symbol"}.issubset(FEATURE_DF.columns):
    raise ValueError("Invalid feature order file.")

if len(FEATURE_DF) != 18506:
    raise ValueError("Expected 18506 frozen features.")

if FEATURE_DF["gene_symbol"].isna().any():
    raise ValueError("Missing feature names.")

if FEATURE_DF["gene_symbol"].duplicated().any():
    raise ValueError("Duplicate feature names.")

if FEATURE_DF["column_index"].tolist() != list(range(18506)):
    raise ValueError("Invalid feature index order.")

FEATURE_NAMES = FEATURE_DF["gene_symbol"].astype(str).tolist()

FEATURE_TO_INDEX = {
    gene: index
    for index, gene in enumerate(FEATURE_NAMES)
}

PRIMARY_CLASSIFICATIONS = {
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Nonstop_Mutation",
    "Translation_Start_Site"
}


def preprocess_mutation_dataframe(input_df):
    if not isinstance(input_df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required = {
        "Hugo_Symbol",
        "Variant_Classification"
    }

    missing = required - set(input_df.columns)

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing))
        )

    if input_df.empty:
        raise ValueError("Input mutation table is empty.")

    df = input_df[
        ["Hugo_Symbol", "Variant_Classification"]
    ].copy()

    total_rows = len(df)

    df["Variant_Classification"] = (
        df["Variant_Classification"]
        .astype("string")
        .str.strip()
    )

    df = df[
        df["Variant_Classification"].isin(
            PRIMARY_CLASSIFICATIONS
        )
    ].copy()

    df["Hugo_Symbol"] = (
        df["Hugo_Symbol"]
        .astype("string")
        .str.strip()
    )

    df = df[
        df["Hugo_Symbol"].notna()
        & df["Hugo_Symbol"].ne("")
        & df["Hugo_Symbol"].ne(".")
    ].copy()

    unique_genes = set(
        df["Hugo_Symbol"].astype(str).tolist()
    )

    known_genes = sorted(
        gene for gene in unique_genes
        if gene in FEATURE_TO_INDEX
    )

    unknown_genes = sorted(
        gene for gene in unique_genes
        if gene not in FEATURE_TO_INDEX
    )

    vector = np.zeros(18506, dtype=np.uint8)

    for gene in known_genes:
        vector[FEATURE_TO_INDEX[gene]] = 1

    warnings = []

    if unknown_genes:
        warnings.append(
            "Unknown gene symbols were not represented in the frozen feature vector."
        )

    if vector.sum() == 0:
        warnings.append(
            "All-zero feature vector. This does not establish biological absence."
        )

    if len(df) == 0:
        warnings.append(
            "No rows matched the primary mutation classifications."
        )

    return {
        "feature_vector": vector,
        "feature_count": len(vector),
        "input_rows": total_rows,
        "primary_rows": len(df),
        "filtered_rows": total_rows - len(df),
        "known_gene_count": len(known_genes),
        "unknown_gene_count": len(unknown_genes),
        "unknown_genes": unknown_genes,
        "nonzero_features": int(vector.sum()),
        "is_all_zero": bool(vector.sum() == 0),
        "warnings": warnings
    }


def preprocess_manual_gene_input(gene_symbols):
    if not isinstance(gene_symbols, (list, tuple, set)):
        raise TypeError(
            "Manual gene input must be a list, tuple, or set."
        )

    cleaned = set()

    for gene in gene_symbols:
        if gene is None or pd.isna(gene):
            continue

        gene = str(gene).strip()

        if gene not in {"", "."}:
            cleaned.add(gene)

    known_genes = sorted(
        gene for gene in cleaned
        if gene in FEATURE_TO_INDEX
    )

    unknown_genes = sorted(
        gene for gene in cleaned
        if gene not in FEATURE_TO_INDEX
    )

    vector = np.zeros(18506, dtype=np.uint8)

    for gene in known_genes:
        vector[FEATURE_TO_INDEX[gene]] = 1

    warnings = []

    if unknown_genes:
        warnings.append(
            "Unknown gene symbols were not represented in the frozen feature vector."
        )

    if vector.sum() == 0:
        warnings.append(
            "All-zero feature vector."
        )

    return {
        "feature_vector": vector,
        "feature_count": len(vector),
        "input_gene_count": len(cleaned),
        "known_gene_count": len(known_genes),
        "unknown_gene_count": len(unknown_genes),
        "unknown_genes": unknown_genes,
        "nonzero_features": int(vector.sum()),
        "is_all_zero": bool(vector.sum() == 0),
        "warnings": warnings
    }
