from pathlib import Path

import cv2
import numpy as np
import pytest

from imc.folders import discover_folders, image_size, read_rgb

ROOT = Path(__file__).resolve().parent.parent
ETS = ROOT / "data" / "train" / "ETs"


def test_discover_from_sample_csv(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("image_id,dataset,scene,image\nb_x,B,s,z.png\nb_y,B,s,a.png\na_x,A,s,m.png\n")
    (tmp_path / "A").mkdir()
    cv2.imwrite(str(tmp_path / "A" / "m.png"), np.zeros((5, 7, 3), np.uint8))
    specs = discover_folders(csv, tmp_path, read_sizes=False)
    assert list(specs) == ["A", "B"]
    assert specs["B"].images == ["a.png", "z.png"]          # sorted by name
    assert specs["B"].image_dir == tmp_path / "B"
    specs = discover_folders(csv, tmp_path)
    assert specs["A"].sizes["m.png"] == (7, 5)
    assert specs["B"].sizes["a.png"] == (0, 0)              # unreadable: listed, size (0, 0)


def test_read_rgb_variants(tmp_path):
    rgb = np.zeros((6, 8, 3), np.uint8)
    rgb[..., 0] = 200                                       # red in RGB order
    cv2.imwrite(str(tmp_path / "c.png"), rgb[:, :, ::-1])
    out = read_rgb(tmp_path / "c.png")
    assert out.dtype == np.uint8 and out.shape == (6, 8, 3) and out.flags["C_CONTIGUOUS"]
    assert (out[..., 0] == 200).all() and (out[..., 1:] == 0).all()
    cv2.imwrite(str(tmp_path / "g.png"), np.full((6, 8), 90, np.uint8))
    assert read_rgb(tmp_path / "g.png").shape == (6, 8, 3)
    cv2.imwrite(str(tmp_path / "a.png"), np.dstack([rgb[:, :, ::-1], np.full((6, 8), 255, np.uint8)]))
    assert read_rgb(tmp_path / "a.png").shape == (6, 8, 3)
    cv2.imwrite(str(tmp_path / "h.png"), np.full((6, 8, 3), 256 * 100, np.uint16))
    h = read_rgb(tmp_path / "h.png")
    assert h.dtype == np.uint8 and h.shape == (6, 8, 3)


def test_read_rgb_unreadable(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not an image")
    (tmp_path / "empty.png").write_bytes(b"")
    for p in (tmp_path / "bad.png", tmp_path / "empty.png", tmp_path / "missing.png"):
        with pytest.raises(IOError):
            read_rgb(p)


@pytest.mark.skipif(not ETS.is_dir(), reason="training data not present")
def test_image_size_matches_decode_on_real_images():
    files = sorted(ETS.glob("*.png"))[:5]
    assert files
    for f in files:
        h, w = read_rgb(f).shape[:2]
        assert image_size(f) == (w, h)
