"""Step-0 API probe: checks the pycolmap calls M6 relies on exist, and round-trips a tiny database."""
import sys, tempfile, inspect
from pathlib import Path
import numpy as np
import pycolmap as pc

ok = True
def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("OK   " if cond else "FAIL ") + name, extra)

print("pycolmap", pc.__version__)
check("version 4.2.1", pc.__version__ == "4.2.1")
for n in ["Database", "DatabaseTransaction", "import_images", "geometric_verification", "incremental_mapping",
          "CancellationToken", "CameraMode", "ImageReaderOptions", "TwoViewGeometryOptions",
          "GeometricVerifierOptions", "ExistingMatchedPairingOptions", "IncrementalPipelineOptions"]:
    check(f"has {n}", hasattr(pc, n))
o = pc.IncrementalPipelineOptions()
for f, d in [("multiple_models", True), ("max_num_models", 50), ("max_model_overlap", 20), ("min_model_size", 10),
             ("min_num_matches", 15), ("extract_colors", True), ("num_threads", -1), ("random_seed", -1),
             ("max_runtime_seconds", -1)]:
    check(f"IncrementalPipelineOptions.{f}", hasattr(o, f) and getattr(o, f) == d, getattr(o, f, "MISSING"))
t = pc.TwoViewGeometryOptions()
for f in ["min_num_inliers", "min_inlier_ratio", "ransac", "use_degensac", "detect_watermark"]:
    check(f"TwoViewGeometryOptions.{f}", hasattr(t, f), getattr(t, f, "MISSING"))
check("ransac.max_error", hasattr(t.ransac, "max_error"), getattr(t.ransac, "max_error", None))
print(pc.incremental_mapping.__doc__)
print(pc.Image.cam_from_world.__doc__)

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    import cv2
    for i in range(2):
        cv2.imwrite(str(td / f"im{i}.jpg"), np.full((60, 80, 3), 128, np.uint8))
    db = td / "d.db"
    pc.Database.open(str(db)).close()
    pc.import_images(str(db), str(td), pc.CameraMode.PER_IMAGE, ["im0.jpg", "im1.jpg"],
                     pc.ImageReaderOptions())
    with pc.Database.open(str(db)) as d:
        ims = d.read_all_images()
        ids = {im.name: im.image_id for im in ims}
        print("images", ids)
        kp = np.array([[10.5, 10.5], [20.5, 30.5]], np.float32)
        for i in ids.values():
            d.write_keypoints(i, kp)
        d.write_matches(ids["im1.jpg"], ids["im0.jpg"], np.array([[0, 0], [1, 1]], np.uint32))
        print("num_matches", d.num_matches(), "kp", d.num_keypoints())
        m = d.read_matches(ids["im0.jpg"], ids["im1.jpg"])
        print("read_matches", np.asarray(m).tolist())
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
