from pathlib import Path
import pytest
from src.lfw_dataset import load_lfw_pairs

def test_lfw_csv(tmp_path: Path):
    root = tmp_path / 'lfw-deepfunneled'
    for name,idx in [('A',1),('A',2),('B',1)]:
        folder=root/name;folder.mkdir(parents=True,exist_ok=True)
        (folder/f'{name}_{idx:04d}.jpg').write_bytes(b'image')
    (tmp_path/'pairs.csv').write_text('name,imagenum1,imagenum2,name.1\nA,1,2,\nA,1,B,1\n',encoding='utf-8')
    pairs=load_lfw_pairs(tmp_path)
    assert [p.label for p in pairs] == [1,0]
    assert pairs[0].image_b.name == 'A_0002.jpg'

def test_missing_image_is_not_silently_ignored(tmp_path: Path):
    (tmp_path/'lfw-deepfunneled').mkdir()
    (tmp_path/'pairs.csv').write_text('A,1,2\n')
    with pytest.raises(FileNotFoundError):
        load_lfw_pairs(tmp_path)
