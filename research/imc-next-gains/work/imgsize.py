import os, glob, sys
from PIL import Image

root = sys.argv[1]
allL = []
for ds in sorted(os.listdir(root)):
    L = []
    for f in glob.glob(os.path.join(root, ds, "*"))[:400]:
        try:
            L.append(max(Image.open(f).size))
        except Exception:
            pass
    if L:
        L.sort()
        allL += L
        big = sum(1 for x in L if x - 1024 > 0) / len(L)
        print(ds[:30].ljust(30), len(L), "median", L[len(L) // 2], "min", L[0], "max", L[-1], "frac_gt1024 %.2f" % big)
allL.sort()
print("ALL", len(allL), "median", allL[len(allL) // 2],
      "frac_gt1024 %.2f" % (sum(1 for x in allL if x - 1024 > 0) / len(allL)),
      "frac_ge1500 %.2f" % (sum(1 for x in allL if x - 1500 >= 0) / len(allL)))
