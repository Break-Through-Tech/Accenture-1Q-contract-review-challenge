"""Streamlit dashboard for the CUAD model and contract review pipeline.

Run from the repository root with ``streamlit run app.py``.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from src.db import store
from src.db.runs import resolve_run_id
from src.ingest import build_dataset
from src.models.trainer import train_and_evaluate
from src.pipeline import DEFAULT_RUN_DIR, CUAD_FILES, gather_sources, ingest, infer, score
from src.report import DEFAULT_OUT_DIR, write_reports
from src.risk.scorer import DEFAULT_RULES_PATH, load_rules


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "transformer.yaml"

st.set_page_config(page_title="CUAD Contract Review", page_icon="📄", layout="wide")
st.title("CUAD Contract Review Dashboard")
st.caption("Prepare and evaluate the classifier, or run contract review stages one at a time.")


def _path_input(label: str, default: Path, key: str) -> Path:
    value = st.text_input(label, value=str(default), key=key)
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _find_checkpoint(path: Path) -> Path | None:
    """Accept the selected run directory or one extra copied-folder level."""
    required = ("run_metadata.json", "classifier.pt")
    if all((path / name).is_file() for name in required):
        return path
    nested = [child for child in path.iterdir() if child.is_dir()
              and all((child / name).is_file() for name in required)] if path.is_dir() else []
    return nested[0] if len(nested) == 1 else None


def _capture(action, success_message: str):
    """Run an action and show captured progress or a useful error."""
    output = io.StringIO()
    try:
        with st.spinner("Working…"), contextlib.redirect_stdout(output):
            result = action()
        st.success(success_message)
        if output.getvalue().strip():
            st.code(output.getvalue(), language="text")
        return result
    except Exception as exc:  # show pipeline errors in the app instead of a blank page
        st.error(f"{type(exc).__name__}: {exc}")
        if output.getvalue().strip():
            st.code(output.getvalue(), language="text")
        return None


def _table_count(conn, table: str) -> int:
    return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _read_db_summary(db_path: Path):
    conn = store.connect(db_path)
    try:
        tables = ("contract", "chunk", "model_run", "prediction", "clause_register", "triage_score")
        counts = {table: _table_count(conn, table) for table in tables}
        triage = pd.read_sql_query(
            """SELECT t.contract_id, t.run_id, t.rules_version, t.triage_score,
                      t.review_rank, t.n_high, t.n_medium,
                      COALESCE(c.split, 'unknown') AS split
               FROM triage_score t LEFT JOIN contract c ON c.contract_id = t.contract_id
               ORDER BY t.rules_version DESC, t.run_id, t.review_rank""",
            conn,
        )
        contracts = store.list_contracts(conn)
        return counts, triage, contracts
    finally:
        conn.close()


tab_model, tab_review = st.tabs(["Prepare, train & evaluate", "Review contracts"])

with tab_model:
    st.subheader("Model workflow")
    config_path = _path_input("Transformer config", DEFAULT_CONFIG, "model_config")
    config_exists = config_path.is_file()
    if not config_exists:
        st.warning(f"Config file not found: {config_path}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### 1. Prepare training data")
        st.write("Cleans contract text, creates overlapping chunks, maps labels, and writes Parquet files.")
        categories_path = ROOT / "data" / "processed" / "contract_categories.jsonl"
        train_json = ROOT / "data" / "cuad" / "train_separate_questions.json"
        test_json = ROOT / "data" / "cuad" / "test.json"
        missing_inputs = [p for p in (categories_path, train_json, test_json) if not p.is_file()]
        if missing_inputs:
            st.warning("Required input files are missing: " + ", ".join(str(p.relative_to(ROOT)) for p in missing_inputs))
        overwrite_data = st.checkbox("Allow replacing existing processed chunks and labels", key="overwrite_data")
        if st.button("Build training data", disabled=not overwrite_data or bool(missing_inputs), use_container_width=True):
            _capture(build_dataset.build, "Training data build finished.")
        chunks_file = ROOT / "data" / "processed" / "chunks.parquet"
        labels_file = ROOT / "data" / "processed" / "chunk_labels.parquet"
        if chunks_file.exists() and labels_file.exists():
            try:
                chunk_count = len(pd.read_parquet(chunks_file, columns=["chunk_id"]))
                label_count = len(pd.read_parquet(labels_file, columns=["chunk_id"]))
                st.caption(f"Current processed data: {chunk_count:,} chunks, {label_count:,} label rows.")
            except Exception as exc:
                st.caption(f"Processed files exist but could not be summarized: {exc}")

    with right:
        st.markdown("#### 2. Train and evaluate")
        st.write("Fine-tunes DistilRoBERTa on the train split and evaluates once on the official test split.")
        device = st.selectbox("Compute device", ["auto", "cuda", "cpu"], help="Auto selects CUDA when available; otherwise it uses the available local device.")
        st.info("Training can take a long time and is best run in Google Colab with a GPU. It writes the model and evaluation artifacts to the configured output folder.")
        confirm_train = st.checkbox("I understand training may overwrite artifacts in the configured output folder", key="confirm_train")
        train_button_disabled = not (config_exists and confirm_train and chunks_file.exists() and labels_file.exists())
        if st.button("Train and evaluate model", disabled=train_button_disabled, type="primary", use_container_width=True):
            result = _capture(lambda: train_and_evaluate(config_path=config_path, device=device), "Training and evaluation finished.")
            if result:
                st.metric("Test macro F1", f"{result['summary'].get('macro_f1', float('nan')):.3f}")
                st.dataframe(result["per_category_metrics"], use_container_width=True)

    metrics_file = ROOT / "models" / "distilroberta-cuad" / "test_category_metrics.csv"
    if metrics_file.exists():
        st.markdown("#### Latest saved category metrics")
        st.dataframe(pd.read_csv(metrics_file), use_container_width=True)

with tab_review:
    st.subheader("Run contract review")
    col_paths, col_opts = st.columns([2, 1])
    with col_paths:
        db_path = _path_input("Results database", store.DEFAULT_DB_PATH, "db_path")
        selected_run_dir = _path_input("Trained model folder", DEFAULT_RUN_DIR, "review_run_dir")
        run_dir = _find_checkpoint(selected_run_dir) or selected_run_dir
        rules_path = _path_input("Risk rules", DEFAULT_RULES_PATH, "rules_path")
    with col_opts:
        batch_size = st.number_input("Inference batch size", min_value=1, max_value=64, value=8)

    st.markdown("#### Select contracts to ingest")
    source_type = st.radio("Contract source", ["CUAD sample", "Upload a .txt contract"], horizontal=True)
    selected_sources = []
    if source_type == "CUAD sample":
        split = st.selectbox("CUAD split", ["test", "train"])
        selection_type = st.radio("Selection", ["One contract", "Index range", "Entire split"], horizontal=True)
        if selection_type == "One contract":
            try:
                dataset = json.loads(CUAD_FILES[split].read_text(encoding="utf-8"))["data"]
                index = st.number_input("Contract index", min_value=0, max_value=len(dataset) - 1, value=0)
                spec = f"{split}:{int(index)}"
            except Exception as exc:
                spec = None
                st.error(f"Could not load CUAD data: {exc}")
        elif selection_type == "Index range":
            start_col, end_col = st.columns(2)
            with start_col:
                start_index = st.number_input("Start index", min_value=0, value=0, step=1)
            with end_col:
                end_index = st.number_input("End index (inclusive)", min_value=0, value=4, step=1)
            spec = f"{split}:{int(start_index)}-{int(end_index)}" if end_index >= start_index else None
            if end_index < start_index:
                st.warning("End index must be greater than or equal to start index.")
        else:
            spec = f"{split}:all"
            st.warning("An entire CUAD split contains many contracts and can take a long time to process.")
        if spec:
            try:
                selected_sources = gather_sources(cuad_specs=[spec])
            except Exception as exc:
                st.error(f"Could not load selected CUAD contracts: {exc}")
    else:
        upload = st.file_uploader("Upload contract text", type=["txt"])
        if upload is not None:
            text = upload.getvalue().decode("utf-8", errors="replace")
            contract_id = Path(upload.name).stem
            selected_sources = [{
                "contract_id": contract_id,
                "title": contract_id,
                "split": "external",
                "source": f"upload:{upload.name}",
                "text": text,
            }]
            st.caption(f"Loaded {len(text):,} characters from {upload.name}.")

    if selected_sources:
        st.caption(f"Selected {len(selected_sources):,} contract(s): " + ", ".join(c["contract_id"] for c in selected_sources[:3]) + (" …" if len(selected_sources) > 3 else ""))
    if st.button("Ingest selected contracts (clean and chunk)", disabled=not selected_sources, use_container_width=True):
        conn = store.connect(db_path)
        try:
            ids = _capture(lambda: ingest(conn, selected_sources), "Selected contracts were ingested.")
            if ids is not None:
                st.session_state["last_ingested_ids"] = ids
        finally:
            conn.close()

    st.markdown("#### Run the remaining stages")
    counts, triage, contracts_frame = _read_db_summary(db_path)
    contract_ids = contracts_frame["contract_id"].astype(str).tolist() if not contracts_frame.empty else []
    defaults = [cid for cid in st.session_state.get("last_ingested_ids", []) if cid in contract_ids]
    chosen_ids = st.multiselect("Contracts for inference and scoring", options=contract_ids, default=defaults, help="Select only the contracts you want the next stage to process.")
    has_model = _find_checkpoint(run_dir) is not None
    if has_model and run_dir != selected_run_dir:
        st.info(f"Found the checkpoint inside the selected folder: {run_dir}")
    if not has_model:
        st.warning(f"A trained model checkpoint was not found at {run_dir}.")

    stage_a, stage_b, stage_c = st.columns(3)
    with stage_a:
        if st.button("Predict categories", disabled=not (chosen_ids and has_model), use_container_width=True):
            conn = store.connect(db_path)
            try:
                _capture(lambda: infer(conn, run_dir=run_dir, contract_ids=chosen_ids, batch_size=int(batch_size)), "Inference finished.")
            finally:
                conn.close()
    with stage_b:
        if st.button("Score risk and triage", disabled=not (chosen_ids and has_model and rules_path.is_file()), use_container_width=True):
            conn = store.connect(db_path)
            try:
                try:
                    run_id = resolve_run_id(conn, run_dir=run_dir)
                    rules = load_rules(rules_path)
                    result = _capture(lambda: score(conn, run_id, rules, contract_ids=chosen_ids), "Risk scoring and triage finished.")
                    if result is not None:
                        st.markdown("##### Contract triage")
                        st.dataframe(result, use_container_width=True)
                        clauses = store.read_clause_register(
                            conn,
                            run_id=run_id,
                            rules_version=rules["version"],
                            contract_ids=chosen_ids,
                        )
                        st.markdown("##### Detected categories and evidence")
                        if clauses.empty:
                            st.info("No categories cleared the model threshold for these contracts.")
                        else:
                            display_cols = ["contract_id", "category", "risk_level", "risk_score",
                                            "evidence_text", "start_char", "end_char"]
                            st.dataframe(clauses[display_cols], use_container_width=True)
                except Exception as exc:
                    st.error(f"{type(exc).__name__}: {exc}")
            finally:
                conn.close()
    with stage_c:
        report_dir = _path_input("Report output folder", DEFAULT_OUT_DIR, "report_dir")
        if st.button("Generate reports", disabled=not (chosen_ids and has_model and rules_path.is_file()), use_container_width=True):
            conn = store.connect(db_path)
            try:
                try:
                    run_id = resolve_run_id(conn, run_dir=run_dir)
                    rules = load_rules(rules_path)
                    files = _capture(lambda: write_reports(conn, chosen_ids, run_id, rules, report_dir), "Reports generated.")
                    if files:
                        st.write([str(path) for path in files])
                        text_reports = [path for path in files if Path(path).suffix.lower() == ".txt"]
                        if text_reports:
                            report_path = text_reports[0]
                            with st.expander(f"Preview report: {report_path.name}"):
                                st.code(report_path.read_text(encoding="utf-8"), language="text")
                except Exception as exc:
                    st.error(f"{type(exc).__name__}: {exc}")
            finally:
                conn.close()

    st.markdown("#### Pipeline status")
    metric_cols = st.columns(len(counts))
    for column, (name, count) in zip(metric_cols, counts.items()):
        column.metric(name.replace("_", " ").title(), f"{count:,}")
    if not triage.empty:
        st.markdown("##### Saved triage history")
        st.dataframe(triage, use_container_width=True)
