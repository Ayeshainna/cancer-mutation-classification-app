# Canonical prediction adapter (notebook 13, cell 4)
# COLLAPSED_XGB_DOCUMENTED = [0.01816999912261963, 0.007739999797195196, 0.0001500000071246177, 0.003000000026077032, 0.006810000166296959, 0.017960000783205032, 0.017960000783205032, 0.016599999740719795, 0.0, 0.9115999937057495]

def to_csr_binary(X):
    """Dense or sparse -> float32 CSR with explicit zeros removed; validates shape and binary values."""
    if sp.issparse(X):
        X = X.tocsr().astype(np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError(f"expected 2-D input, got {X.ndim}-D")
        if not np.isfinite(X).all():
            raise ValueError("non-finite input")
        X = sp.csr_matrix(X)
    X.eliminate_zeros()
    if X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {X.shape[1]}")
    if X.nnz and not np.isin(X.data, [1.0]).all():
        raise ValueError("non-binary values present")
    return X


def et_predict_proba_fixed_order(X_csr):
    """Same 300 frozen trees, averaged in fixed estimator order (deterministic).
    sklearn's ForestClassifier.predict_proba sums tree outputs across threads in completion order,
    which changes the last bit of float64 results between identical calls (see T8)."""
    acc = np.zeros((X_csr.shape[0], 10), dtype=np.float64)
    for tree in et.estimators_:
        acc += tree.predict_proba(X_csr)
    return acc / len(et.estimators_)


def member_probas(X_csr):
    out = {"LR": np.asarray(lr.predict_proba(X_csr), dtype=np.float64),
           "ET": et_predict_proba_fixed_order(X_csr),
           "XGB": np.asarray(xgb.predict_proba(X_csr), dtype=np.float64)}
    for name, p in out.items():
        assert p.shape == (X_csr.shape[0], 10), (name, p.shape)
    return out


def canonical_predict_proba(X, return_members=False):
    """CANONICAL adapter: (P_LR + P_ET + P_XGB) / 3 on CSR input. Class order = class_order.json."""
    Xc = to_csr_binary(X)
    mp = member_probas(Xc)
    P_ = (mp["LR"] + mp["ET"] + mp["XGB"]) / 3.0
    if not (np.isfinite(P_).all() and np.allclose(P_.sum(1), 1.0, atol=1e-9)):
        raise RuntimeError("invalid ensemble probabilities")
    xgb_collapse_guard(Xc, mp["XGB"])
    return (P_, mp) if return_members else P_


def xgb_collapse_guard(Xc, p_xgb):
    """Exact collapse guard (policy v2).
    (a) The documented collapsed vector is the XGB output when every evaluated split goes 'present'
        (trees split at f < 2.00001). On correct CSR input this is only legitimate for rows in which ALL
        XGB-used genes are mutated. Any other row producing it => dense/zero-as-present misuse.
    (b) Rows that differ on XGB-used genes must not all receive one identical XGB output."""
    sub = Xc[:, XGB_USED]
    match_c = np.all(np.abs(p_xgb - COLLAPSED_XGB_DOCUMENTED) < 1e-4, axis=1)
    all_used_present = np.asarray(sub.sum(1)).ravel() == len(XGB_USED)
    if np.any(match_c & ~all_used_present):
        raise RuntimeError("XGB collapse guard: collapsed vector on a row without all XGB-used genes present")
    if Xc.shape[0] >= 2:
        distinct_inputs = np.unique(sub.toarray(), axis=0).shape[0] if sub.shape[0] <= 20000 else 2
        if distinct_inputs >= 2 and np.unique(p_xgb, axis=0).shape[0] == 1:
            raise RuntimeError("XGB collapse guard: distinct XGB-relevant inputs gave one repeated output")
