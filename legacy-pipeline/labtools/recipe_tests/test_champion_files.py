from labtools.champion import dataset_files


def test_dataset_files_skip_hidden_files(tmp_path):
    (tmp_path / 'sub').mkdir()
    (tmp_path / '.hidden').mkdir()
    for name in ('model.ckpt', '._model.ckpt', '.DS_Store', 'sub/a.json', 'sub/._a.json', '.hidden/b.json'):
        (tmp_path / name).write_text('x')
    assert [p.relative_to(tmp_path).as_posix() for p in dataset_files(tmp_path)] == ['model.ckpt', 'sub/a.json']
