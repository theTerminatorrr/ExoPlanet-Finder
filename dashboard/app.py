"""Read-only dashboard for saved Exoplanet Finder Phase 1 reports."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'Reports' / 'Evaluation'
FIGURES = ROOT / 'Reports' / 'Figures'

def load_json(name: str):
    path = EVAL / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f'Could not read {path.relative_to(ROOT)}: {exc}')
        return None

st.set_page_config(page_title='Exoplanet Finder | Research Dashboard', page_icon='🪐', layout='wide')
st.title('🪐 Exoplanet Finder')
st.caption('Research dashboard · Phase 1 dataset inspection and scientific validation')
st.warning('Exploratory analysis only. A model score is not proof of a planet; this dashboard does not perform scientific confirmation.')
inspection = load_json('phase1_inspection.json')
deep = load_json('phase1_deep_review.json')
audit = load_json('phase1_audit.json')
if inspection is None:
    st.info('Phase 1 inspection report not found. Run `python Scripts/inspect_dataset.py` from the repository root.')
else:
    train = inspection.get('splits', {}).get('exoTrain.csv', {})
    test = inspection.get('splits', {}).get('exoTest.csv', {})
    tr_labels, te_labels = train.get('label_counts', {}), test.get('label_counts', {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Training curves', f"{train.get('shape', [0])[0]:,}")
    c2.metric('Training positives', f"{tr_labels.get('2', 0):,}")
    c3.metric('Official test curves', f"{test.get('shape', [0])[0]:,}")
    c4.metric('Test positives', f"{te_labels.get('2', 0):,}")
    st.subheader('Dataset composition')
    left, right = st.columns(2)
    for col, label, counts in ((left, 'Training split', tr_labels), (right, 'Official test split', te_labels)):
        with col:
            st.markdown(f'**{label}**')
            if counts:
                frame = pd.DataFrame({'Label': [f'Class {k}' for k in counts], 'Curves': list(counts.values())})
                st.bar_chart(frame.set_index('Label'))
    st.subheader('Data integrity')
    for filename, meta in inspection.get('files', {}).items():
        st.write(f"**{filename}** · {meta.get('bytes', 0):,} bytes")
        st.code(meta.get('sha256', 'SHA-256 unavailable'))
    st.subheader('Quality checks')
    rows = []
    for split_name, split in (('Training', train), ('Official test', test)):
        rows.append({'Split': split_name, 'NaN': split.get('n_nan'), 'Infinite': split.get('n_inf'), 'Duplicate rows': split.get('n_duplicate_rows'), 'Constant curves': split.get('n_constant_rows'), 'Flux columns': split.get('n_flux_columns')})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
if deep:
    st.subheader('Phase 1 scientific review')
    uncertainty = deep.get('A_uncertainty', {}).get('recall_on_5_test_positives', {})
    if uncertainty:
        st.write('Exact 95% binomial intervals for recall on the five official test positives:')
        st.dataframe(pd.DataFrame([{'Correct': k, '95% interval': str(v)} for k, v in uncertainty.items()]), hide_index=True)
    for filename in ('p1_outlier_gallery.png', 'p1_similarity.png', 'p1_injection.png'):
        path = FIGURES / filename
        if path.exists():
            with st.expander(filename.replace('_', ' ').replace('.png', '')):
                st.image(str(path), use_container_width=True)
if audit:
    st.subheader('Independent audit')
    st.success('Audit JSON is available.')
    integrity = audit.get('A_integrity_hashes_match_phase1', {})
    st.write('Raw hashes match Phase 1:', integrity if integrity else 'Not recorded')
    versions = audit.get('H_extras', {}).get('versions', {})
    if versions:
        st.json(versions)
else:
    st.info('Independent audit report not found yet. Run `python Scripts/phase1_audit.py`.')
st.divider()
st.caption('Read-only view of saved reports. No raw data is modified and no model is trained.')
