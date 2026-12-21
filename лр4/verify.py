"""Проверка геометрии чтением экспортированных файлов."""
from pathlib import Path
import numpy as np
from PIL import Image
from main import read_depth, make_mesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BASE = Path(__file__).resolve().parent


def read_ply(path):
    lines = path.read_text().splitlines()
    nv = int(next(x.split()[-1] for x in lines if x.startswith("element vertex ")))
    nf = int(next(x.split()[-1] for x in lines if x.startswith("element face ")))
    start = lines.index("end_header") + 1
    v = np.array([list(map(float, s.split())) for s in lines[start:start+nv]])
    f = np.array([list(map(int, s.split()[1:])) for s in lines[start+nv:start+nv+nf]])
    return v, f


def main():
    d = read_depth(BASE/"input/DepthMap_3.dat")
    v, f = make_mesh(d)
    p, pf = read_ply(BASE/"results/DepthMap_3.ply")
    old, of = read_ply(BASE/"input/LR3_DepthMap_3.ply")
    obj = (BASE/"results/DepthMap_3.obj").read_text().splitlines()
    ov = np.array([list(map(float, s.split()[1:])) for s in obj if s.startswith("v ")])
    oi = np.array([list(map(int, s.split()[1:])) for s in obj if s.startswith("f ")])-1
    stl = (BASE/"results/DepthMap_3.stl").read_text().splitlines()
    sv = np.array([list(map(float, s.split()[1:])) for s in stl if s.strip().startswith("vertex ")]).reshape(-1,3,3)
    print(f"Depth: min={d.min():.6f}, max={d.max():.6f}; valid={np.count_nonzero(d)}")
    for name, a, b in [("PLY", p, v), ("OBJ", ov, v), ("STL", sv, v[f]), ("LR3 PLY", old, v)]:
        error = np.max(np.abs(a-b))
        assert np.allclose(a, b, atol=1e-6, rtol=0)
        print(f"{name}: max coordinate error={error:.9g}")
    assert np.array_equal(pf, f) and np.array_equal(oi, f) and np.array_equal(of,f)
    assert len(sv) == len(f)
    print(f"Topology: {len(v)} vertices, {len(f)} triangles; all exports match.")
    ims = []
    for model in ("lambert","phong","oren_nayar"):
        im = Image.open(BASE/f"results/{model}.bmp")
        assert im.format == "BMP" and im.size == (900,700)
        a = np.array(im)
        m = np.any(a != [240,242,245], axis=-1)
        ims.append(a)
        print(f"{model}: pixels={m.sum()}, mean RGB={a[m].mean():.3f}")
    for a,b in [(ims[0],ims[1]),(ims[0],ims[2])]:
        assert np.any(a != b)
    # Независимое отображение исходной карты и считанного PLY.
    fig = plt.figure(figsize=(10.5,4.4), layout="constrained")
    ax = fig.add_subplot(121)
    im = ax.imshow(d, cmap="viridis")
    ax.set(title="Исходная карта глубины (DAT)", xlabel="Столбец", ylabel="Строка")
    fig.colorbar(im, ax=ax, shrink=.78, label="Глубина")
    ax = fig.add_subplot(122, projection="3d")
    ax.add_collection3d(Poly3DCollection(p[pf], facecolor="#aec3dc",
        edgecolor="#32495e", linewidth=.19, alpha=.95))
    ax.set(xlim=(p[:,0].min(),p[:,0].max()), ylim=(p[:,1].min(),p[:,1].max()),
           zlim=(p[:,2].min(),p[:,2].max()), title="Сетка, считанная из PLY",
           xlabel="X", ylabel="Y", zlabel="Z")
    ax.set_box_aspect((2,2,1.1))
    ax.view_init(elev=27,azim=-59)
    fig.savefig(BASE/"results/mesh_verification.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
