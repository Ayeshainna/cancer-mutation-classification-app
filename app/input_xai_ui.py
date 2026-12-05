"""Streamlit section: SHAP and LIME for the prediction the user just received.

The explanation is tied to the exact processed input by a fingerprint
(SHA-256 of the sorted mutated-gene indices) and to the predicted class index.
A stored explanation is shown only when both still match the current
prediction; otherwise it is discarded. Nothing here reads pre-computed
research explanations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import input_explainer as ix


STATE_KEY = "input_explanation"


def clear_state():
    st.session_state.pop(STATE_KEY, None)


def _estimate_text(m: int) -> str:
    if m <= ix.EXACT_MAX_M:
        return "a few seconds"
    if m <= 100:
        return "about 5 to 15 seconds"
    if m <= 400:
        return "about 20 to 45 seconds"
    return "up to about 2 minutes"


def _top_n_control(m, key):
    """Slider only when there is a choice to make (Streamlit needs min < max)."""
    if m <= 5:
        return m
    return st.slider("Genes to show", 5, min(30, m), min(10, m), key=key)


def _support_oppose(table, value_label, top_n):
    support = table[table[value_label] > 0].sort_values(value_label, ascending=False).head(top_n)
    oppose = table[table[value_label] < 0].sort_values(value_label, ascending=True).head(top_n)
    return support, oppose


def run_explanations(models, feature_names, genes, predicted_index, probabilities):
    """Compute SHAP and LIME for this input. Each method fails independently."""
    ens = _cached_ensemble(models, feature_names)
    fp = ix.input_fingerprint(genes)
    record = dict(fingerprint=fp, predicted_index=int(predicted_index), shap=None, lime=None,
                  shap_error=None, lime_error=None, consistency=None)
    # The explained function must reproduce the prediction the user saw.
    fx = ens.predict(ix.rows_from_masks(np.ones((1, len(genes)), bool), np.asarray(sorted(genes))))[0]
    diff = float(np.max(np.abs(fx - np.asarray(probabilities))))
    record["consistency"] = diff
    if diff > 1e-9 or int(np.argmax(fx)) != int(predicted_index):
        record["shap_error"] = record["lime_error"] = (
            "The explained model output does not reproduce the displayed prediction "
            f"(max difference {diff:.2e}). No explanation is shown.")
        return record
    try:
        record["shap"] = ix.explain_shap(ens, genes, predicted_index)
    except (ix.ExplanationUnavailable, ix.ExplanationIntegrityError) as error:
        record["shap_error"] = str(error)
    except Exception as error:  # never let an explanation failure break the page
        record["shap_error"] = f"Unexpected error ({type(error).__name__}): {error}"
    try:
        params = ix.lime_params(ix.load_lime_config())
        record["lime"] = ix.explain_lime(ens, genes, predicted_index, params, fx_vector=fx)
    except (ix.ExplanationUnavailable, ix.ExplanationIntegrityError) as error:
        record["lime_error"] = str(error)
    except Exception as error:
        record["lime_error"] = f"Unexpected error ({type(error).__name__}): {error}"
    return record


@st.cache_resource(show_spinner=False)
def _cached_ensemble(_models, _feature_names):
    # One wrapper around the already-cached frozen models; no model copies.
    return ix.CanonicalEnsemble(_models, list(_feature_names))


def render(*, models_getter, prediction_result, predicted_genes, current_genes,
           feature_names, class_names, dot_plot, add_gene_names):
    st.header("5. Explanation of This Prediction")

    if prediction_result is None or predicted_genes is None:
        st.info("Run a prediction first. The explanation is computed for that exact input.")
        return

    c = int(prediction_result["predicted_class_index"])
    probability = float(prediction_result["probabilities"][c])
    predicted_class = prediction_result["predicted_class"]
    genes = sorted(int(g) for g in predicted_genes)
    m = len(genes)
    fp = ix.input_fingerprint(genes)

    if current_genes is not None and sorted(int(g) for g in current_genes) != genes:
        clear_state()
        st.warning("The input changed after this prediction. Run the prediction again to explain the new input.")
        return

    st.markdown(
        f"#### Prediction explained: **{predicted_class}**, {probability * 100:.2f}%  \n"
        f"{m} mutated gene{'s' if m != 1 else ''} in the processed input · input fingerprint `{fp[:12]}`"
    )
    st.caption(
        "Both methods explain this input only, for the class predicted above. They measure how the "
        "ensemble's probability for that class changes when the input's own mutations are removed. "
        "Genes that are not mutated in the input are never changed and get no contribution. "
        "This describes model behaviour, not biology or causation."
    )

    stored = st.session_state.get(STATE_KEY)
    if stored is not None and (stored["fingerprint"] != fp or stored["predicted_index"] != c):
        clear_state()
        stored = None

    if m > ix.MAX_EXPLAINED_GENES:
        st.warning(
            f"Explanations are unavailable for this input: it has {m} mutated genes. "
            f"The LIME research protocol (v6) excludes inputs with more than {ix.MAX_EXPLAINED_GENES} "
            "mutated genes, and SHAP for such inputs would exceed the app's time and memory limits. "
            "The prediction above is unaffected.")
        return

    if stored is None:
        if st.button("Explain this prediction (SHAP and LIME)", type="primary", key="explain_input"):
            with st.spinner(f"Computing SHAP and LIME for this input ({_estimate_text(m)})..."):
                try:
                    models, _ = models_getter()
                    stored = run_explanations(models, feature_names, genes, c,
                                              prediction_result["probabilities"])
                except Exception as error:  # the prediction above stays available
                    message = f"Explanation failed ({type(error).__name__}): {error}"
                    stored = dict(fingerprint=fp, predicted_index=c, shap=None, lime=None,
                                  shap_error=message, lime_error=message, consistency=float("nan"))
            st.session_state[STATE_KEY] = stored
        else:
            st.caption(f"Expected time for {m} genes: {_estimate_text(m)}.")
            return

    tab_shap, tab_lime, tab_method = st.tabs([
        "SHAP for this input", "LIME for this input", "Methods and reliability"])

    with tab_shap:
        _render_shap(stored, feature_names, class_names, predicted_class, probability, dot_plot, add_gene_names)
    with tab_lime:
        _render_lime(stored, feature_names, predicted_class, probability, dot_plot, add_gene_names)
    with tab_method:
        _render_methods(stored)


def _render_shap(stored, names, class_names, predicted_class, probability, dot_plot, add_gene_names):
    if stored["shap"] is None:
        st.warning(f"SHAP explanation unavailable for this input. Reason: {stored['shap_error']}")
        return
    s = stored["shap"]
    exact = s["method"] == "exact"
    st.markdown(f"**Explained class: {predicted_class}** (probability {probability * 100:.2f}%)")
    st.caption(
        f"Shapley values of a {s['m']}-player game whose players are the genes mutated in this input. "
        "Reference: the same input with none of these genes mutated (the all-zero profile). "
        "This is not conventional SHAP over all 18,506 features with a training-data background: "
        "genes that are not mutated here are not players and receive no value.")
    cols = st.columns(4)
    cols[0].metric("Reference: no mutated genes", f"{s['baseline_c'] * 100:.2f}%")
    cols[1].metric("This input", f"{s['fx_c'] * 100:.2f}%")
    cols[2].metric("Sum of contributions", f"{(s['phi_c'].sum()) * 100:+.2f} pts")
    cols[3].metric("Method", "Exact" if exact else "Monte Carlo estimate")
    total = s["baseline_c"] + s["phi_c"].sum()
    st.caption(
        f"Check: reference {s['baseline_c'] * 100:.4f}% + contributions {s['phi_c'].sum() * 100:+.4f} pts "
        f"= {total * 100:.4f}%; model output {s['fx_c'] * 100:.4f}% "
        f"(difference {abs(total - s['fx_c']):.1e}). Rounded values may not add up exactly.")
    if exact:
        st.success(f"Exact Shapley values: all 2^{s['m']} = {s['n_evaluations']:,} gene subsets were evaluated.")
    else:
        st.info(
            f"Monte Carlo estimate from {s['n_permutations']} gene orderings "
            f"({s['n_evaluations']:,} model evaluations). The standard error measures how precisely "
            "the explanation was estimated from a finite number of orderings. It is **not** "
            "uncertainty in the model's prediction. Genes whose 95% interval crosses zero have an "
            f"uncertain sign. Top-10 agreement between the two halves of the orderings (Jaccard): "
            f"{s['split_half_topk_jaccard']:.2f}.")
    table = pd.DataFrame({
        "Gene": [names[g] for g in s["genes"]],
        "Contribution (pts)": s["phi_c"] * 100,
    })
    if not exact:
        table["Estimation SE (pts)"] = s["se_c"] * 100
        table["Sign uncertain"] = s["sign_uncertain"]
    top_n = _top_n_control(s["m"], "input_shap_top_n")
    support, oppose = _support_oppose(table, "Contribution (pts)", top_n)
    view = table.reindex(table["Contribution (pts)"].abs().sort_values(ascending=False).index).head(top_n)
    dot_plot(view, "Gene", "Contribution (pts)",
             f"Contribution to P({predicted_class}), percentage points", signed=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Top supporting genes** (raise the probability)")
        st.dataframe(add_gene_names(support, "Gene"), width="stretch", hide_index=True) if len(support) else st.caption("None.")
    with right:
        st.markdown("**Top opposing genes** (lower the probability)")
        st.dataframe(add_gene_names(oppose, "Gene"), width="stretch", hide_index=True) if len(oppose) else st.caption("None.")
    full = pd.DataFrame(s["phi"], columns=[f"phi_{k}" for k in class_names])
    full.insert(0, "gene", [names[g] for g in s["genes"]])
    if not exact:
        full.insert(1, f"mc_se_{predicted_class}", s["se_c"])
    full.loc[len(full)] = ["REFERENCE f(no mutated genes)"] + ([np.nan] if not exact else []) + list(s["f_empty"])
    full.loc[len(full)] = ["MODEL OUTPUT f(input)"] + ([np.nan] if not exact else []) + list(s["f_full"])
    st.download_button("Download SHAP values for this input (all 10 classes, unrounded)",
                       full.to_csv(index=False, float_format="%.17g"),
                       file_name=f"input_shap_{stored['fingerprint'][:12]}.csv",
                       mime="text/csv", key="download_input_shap")


def _render_lime(stored, names, predicted_class, probability, dot_plot, add_gene_names):
    if stored["lime"] is None:
        st.warning(f"LIME explanation unavailable for this input. Reason: {stored['lime_error']}")
        return
    L = stored["lime"]
    st.markdown(f"**Explained class: {predicted_class}** (probability {probability * 100:.2f}%)")
    if L["mode"] == "exhaustive":
        st.warning(
            f"Exhaustive mode (v6, 1–9 mutated genes): all {L['n_masks']} masks with up to "
            f"{L['m'] // 2} removals were evaluated. The protocol flags this as low information: "
            "the surrogate is fitted on very few distinct inputs, and v6 excludes such samples from "
            "its stability and fidelity checks. Treat the coefficients as descriptive only.")
        cols = st.columns(3)
        cols[0].metric("Masks evaluated", L["n_masks"])
        cols[1].metric("Leave-one-mask-out R²", "n/a" if np.isnan(L["lomo_R2"]) else f"{L['lomo_R2']:.3f}")
        cols[2].metric("|local prediction − f(x)|", f"{L['local_agreement']:.4f}")
    else:
        if L["eligible"]:
            st.success("All protocol v6 per-input checks passed (stability, fidelity, local agreement, burden).")
        else:
            st.error("Protocol v6 checks failed for this input; individual genes should not be interpreted:\n\n- "
                     + "\n- ".join(L["flags"]))
        cols = st.columns(4)
        cols[0].metric("Held-out weighted R²", f"{L['heldout_R2']:.3f}")
        cols[1].metric("Top-k Jaccard (3 seeds)", f"{L['D6_mean_jaccard']:.2f}")
        cols[2].metric("Sign agreement", f"{L['D6_mean_sign_agreement']:.2f}")
        cols[3].metric("|local prediction − f(x)|", f"{L['local_agreement']:.4f}")
        st.caption(
            f"N = {L['N']:,} perturbations per repetition, 3 repetitions, a half-N fit and "
            f"{L['n_heldout']:,} held-out rows. Burden-only R² = {L['burden_R2']:.3f}. "
            "A high R² shows the linear surrogate fits the model locally; it does not prove the "
            "gene ranking is correct or stable, which is why seed stability is reported separately.")
    table = pd.DataFrame({"Gene": [names[g] for g in L["genes"]], "LIME coefficient": L["beta"]})
    top_n = _top_n_control(L["m"], "input_lime_top_n")
    view = table.reindex(table["LIME coefficient"].abs().sort_values(ascending=False).index).head(top_n)
    dot_plot(view, "Gene", "LIME coefficient", f"LIME coefficient for P({predicted_class})", signed=True)
    support, oppose = _support_oppose(table, "LIME coefficient", top_n)
    left, right = st.columns(2)
    with left:
        st.markdown("**Top supporting genes**")
        st.dataframe(add_gene_names(support, "Gene"), width="stretch", hide_index=True) if len(support) else st.caption("None.")
    with right:
        st.markdown("**Top opposing genes**")
        st.dataframe(add_gene_names(oppose, "Gene"), width="stretch", hide_index=True) if len(oppose) else st.caption("None.")
    st.caption(
        "Coefficient = change in the surrogate's predicted-class probability when the mutation is kept "
        "rather than removed, with the other mutations held as sampled. Local, ridge-shrunk association, "
        "not a causal effect.")
    st.download_button("Download LIME coefficients for this input",
                       table.to_csv(index=False), file_name=f"input_lime_{stored['fingerprint'][:12]}.csv",
                       mime="text/csv", key="download_input_lime")


def _render_methods(stored):
    s, L = stored["shap"], stored["lime"]
    st.markdown(
        f"""
**Tied to this input.** Fingerprint `{stored['fingerprint'][:16]}…`; predicted class index
{stored['predicted_index']}. The explained model output reproduces the displayed prediction
(max difference {stored['consistency']:.1e}). Results are discarded as soon as the input or the
prediction changes. Repeating the same input gives identical results, because the random seeds are
derived from the input fingerprint.

**Model function.** The frozen HYBRID-1 ensemble, (LR + ET + XGBoost) / 3, through the research
canonical adapter (SHA-256 pinned), the same function used by the LIME research run.

**SHAP: baseline Shapley values over the input's mutated genes.** The players are only the genes
mutated in this input; the reference is the same input with none of them mutated (all-zero profile).
It is not conventional SHAP over all 18,506 features with a training-data background. Up to {ix.EXACT_MAX_M} genes the values are exact. Above that
they are Monte Carlo estimates from antithetic permutation sampling, shown with Monte Carlo
standard errors (precision of the estimate, not uncertainty of the prediction).
Contributions always add up exactly to f(input) − f(no mutations). This is **not** the estimator used
for the research SHAP results (Monte Carlo cpe2 and TreeExplainer against 20 training-sample
backgrounds), so the values are not numerically comparable with the global research table.

**LIME: research protocol LIME-S2-PILOT-v6 (removal-only).** Parameters are read from the pinned
pre-registered config: kernel exp(−d²/0.25²) on the fraction of mutations removed, Ridge(α = 1),
N = min(max(2000, 20m), 20000), three seeds, a half-N fit and 1,000 held-out rows. The
implementation reproduces published research coefficients to within 1e-14. Inputs with 1–9 genes
use the protocol's exhaustive mode, which the protocol itself flags as low information.

**Limits.** At most {ix.MAX_EXPLAINED_GENES} mutated genes; SHAP time limit {ix.SHAP_TIME_LIMIT_S:.0f} s,
LIME {ix.LIME_TIME_LIMIT_S:.0f} s. If a limit is reached the explanation is reported as unavailable;
nothing is substituted.
"""
    )
    rows = []
    if s is not None:
        rows.append(("SHAP", "exact" if s["method"] == "exact" else f"Monte Carlo, {s['n_permutations']} orderings",
                     s["n_evaluations"], round(s["seconds"], 1)))
    if L is not None:
        rows.append(("LIME", L["mode"], L["n_evaluations"], round(L["seconds"], 1)))
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["Method", "Mode", "Model evaluations", "Seconds"]),
                     width="stretch", hide_index=True)
    if s is not None and L is not None and s["m"] >= 3:
        k = min(10, s["m"])
        top_s = set(np.argsort(-np.abs(s["phi_c"]), kind="stable")[:k])
        top_l = set(np.argsort(-np.abs(L["beta"]), kind="stable")[:k])
        st.caption(f"Overlap of the top-{k} genes by SHAP and by LIME: {len(top_s & top_l)} of {k}. "
                   "Both perturb the same mutations but answer different questions, so they need not agree.")
