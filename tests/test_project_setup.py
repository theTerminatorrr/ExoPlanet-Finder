from pathlib import Path
import sys
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Scripts'))
import inspect_dataset  # noqa: E402

def test_case_sensitive_project_directories_exist():
    for relative in ('Data/Raw', 'Data/Processed', 'Reports/Evaluation', 'Reports/Figures', 'Scripts', 'dashboard'):
        assert (ROOT / relative).is_dir(), relative

def test_phase1_default_paths_use_repository_capitalisation():
    source = (ROOT / 'Scripts' / 'inspect_dataset.py').read_text(encoding='utf-8')
    assert 'PROJECT_ROOT / "Data" / "Raw"' in source
    assert 'PROJECT_ROOT / "Reports" / "Evaluation"' in source
    assert 'PROJECT_ROOT / "data" / "raw"' not in source
    assert 'PROJECT_ROOT / "reports" / "evaluation"' not in source

def test_load_split_accepts_expected_schema(tmp_path):
    path = tmp_path / 'tiny.csv'
    pd.DataFrame({'LABEL': [1, 2, 1], 'FLUX.1': [0.1, 0.2, 0.3]}).to_csv(path, index=False)
    frame = inspect_dataset.load_split(path)
    assert list(frame.columns) == ['LABEL', 'FLUX.1']
    assert set(frame['LABEL']) == {1, 2}

@pytest.mark.parametrize('labels', [[0, 1], [1, 3], [2, 4]])
def test_load_split_rejects_unexpected_labels(tmp_path, labels):
    path = tmp_path / 'bad.csv'
    pd.DataFrame({'LABEL': labels, 'FLUX.1': [0.1] * len(labels)}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='unexpected label'):
        inspect_dataset.load_split(path)

def test_load_split_rejects_wrong_label_column(tmp_path):
    path = tmp_path / 'bad.csv'
    pd.DataFrame({'target': [1, 2], 'FLUX.1': [0.1, 0.2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='expected'):
        inspect_dataset.load_split(path)

def test_missing_file_error_mentions_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match='keplersmachines'):
        inspect_dataset.load_split(tmp_path / 'missing.csv')

def test_lfs_pointer_is_not_mistaken_for_dataset(tmp_path):
    pointer = tmp_path / 'exoTrain.csv'
    pointer.write_text('version https://git-lfs.github.com/spec/v1\\noid sha256:' + 'a' * 64 + '\\nsize 262223348\\n')
    assert pointer.read_text().startswith('version https://git-lfs.github.com/spec/v1')
    assert pointer.stat().st_size < 1024
    with pytest.raises(RuntimeError, match='Git LFS pointer'):
        inspect_dataset.load_split(pointer)
