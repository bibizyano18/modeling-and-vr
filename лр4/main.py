import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def read_depth(path):
    raw = path.read_bytes()
    for dtype in ("<f8", "<i4", "<i8"):
        size = np.dtype(dtype).itemsize
        if len(raw) < 2 * size:
            continue
        h, w = np.frombuffer(raw, dtype=dtype, count=2)
        if not (np.isfinite(h) and np.isfinite(w)):
            continue
        if h <= 0 or w <= 0 or h != int(h) or w != int(w):
            continue
        h, w = int(h), int(w)
        if len(raw) == 2 * size + 8 * h * w:
            return np.frombuffer(raw, dtype="<f8", offset=2 * size).reshape(h, w)
    raise ValueError("Неверный размер карты или заголовок")


def make_mesh(depth):
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth != 0)
    r, c = np.nonzero(valid)
    if not len(r):
        raise ValueError("Нет действительных точек")
    ids = np.full((h, w), -1, dtype=int)
    ids[r, c] = np.arange(len(r))
    s = 2 / max(h - 1, w - 1, 1)
    z = depth[r, c]
    v = np.column_stack(((c - (w-1)/2)*s,
                         ((h-1)/2 - r)*s, (z-z.mean())*s))
    f = []
    for i in range(h-1):
        for j in range(w-1):
            a, b = ids[i, j:j+2]
            d, e = ids[i+1, j:j+2]
            for tri in ((a, d, b), (b, d, e)):
                if min(tri) >= 0:
                    f.append(tri)
    if not f:
        raise ValueError("Нет треугольников")
    return v, np.asarray(f, dtype=int)


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def normals(v, f):
    t = v[f]
    cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], cross)
    return unit(n)


def reflect(n, light, view, model, mat, intensity):
    # N, L, V — единичные направления, L направлен к источнику.
    nl = np.clip(n @ light, 0, 1)
    nv = np.clip(n @ view, 0, 1)
    diffuse = mat["kd"] * nl
    specular = np.zeros_like(nl)
    if model == "phong":
        r = 2 * nl[..., None] * n - light
        rv = np.clip(r @ view, 0, 1)
        specular = mat["ks"] * rv**mat["shininess"] * (nl > 0) * (nv > 0)
    elif model == "oren_nayar":
        sigma = np.radians(mat["roughness_deg"])
        a = 1 - 0.5 * sigma**2 / (sigma**2 + 0.33)
        b = 0.45 * sigma**2 / (sigma**2 + 0.09)
        ti, tr = np.arccos(nl), np.arccos(nv)
        alpha, beta = np.maximum(ti, tr), np.minimum(ti, tr)
        lp = unit(light - nl[..., None]*n)
        vp = unit(view - nv[..., None]*n)
        cos_phi = np.maximum(np.sum(lp*vp, axis=-1), 0)
        diffuse *= (a + b*cos_phi*np.sin(alpha)*np.tan(np.minimum(beta, 1.5707)))
        diffuse *= nv > 0
    elif model != "lambert":
        raise ValueError("Неизвестная модель: " + model)
    color = np.asarray(mat["color"], dtype=float)
    rgb = (mat["ambient"] + intensity*diffuse)[..., None]*color
    rgb += (intensity*specular)[..., None] * 255
    return np.clip(rgb, 0, 255)


def render(v, f, cfg):
    cam, img = cfg["camera"], cfg["image"]
    width, height = img["width"], img["height"]
    view = unit(np.asarray(cam["position"]) - cam["target"])
    right = unit(np.cross(cam["up"], view))
    up = unit(np.cross(view, right))
    if np.linalg.norm(right) < 0.9 or np.linalg.norm(view) < 0.9:
        raise ValueError("Некорректное направление камеры")
    coord = (v - cam["target"]) @ np.stack((right, up, view)).T
    scale = min(width, height) / cam["orthographic_size"]
    p = coord * [scale, -scale, 1] + [(width-1)/2, (height-1)/2, 0]
    light = unit(cfg["light"]["direction"])
    n = normals(v, f)
    zbuf = np.full((height, width), -np.inf)
    rgb = np.full((height, width, 3), img["background"], dtype=np.uint8)
    for ids in f:
        a, b, c = p[ids]
        x0, y0 = np.maximum(np.floor(np.min(p[ids, :2], axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(np.max(p[ids, :2], axis=0)).astype(int),
                            [width-1, height-1])
        if x1 < x0 or y1 < y0:
            continue
        x, y = np.meshgrid(np.arange(x0, x1+1), np.arange(y0, y1+1))
        den = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(den) < 1e-12:
            continue
        u = ((b[1]-c[1])*(x-c[0]) + (c[0]-b[0])*(y-c[1]))/den
        w = ((c[1]-a[1])*(x-c[0]) + (a[0]-c[0])*(y-c[1]))/den
        q = 1-u-w
        z = u*a[2] + w*b[2] + q*c[2]
        region = zbuf[y0:y1+1, x0:x1+1]
        mask = (u >= -1e-9) & (w >= -1e-9) & (q >= -1e-9) & (z > region)
        if not np.any(mask):
            continue
        nn = unit(u[mask, None]*n[ids[0]] + w[mask, None]*n[ids[1]]
                  + q[mask, None]*n[ids[2]])
        color = reflect(nn, light, view, cfg["reflection_model"]["name"],
                        cfg["reflection_model"], cfg["light"]["intensity"])
        rgb[y[mask], x[mask]] = color.astype(np.uint8)
        region[mask] = z[mask]
    return Image.fromarray(rgb)


def export_mesh(path, fmt, v, f):
    def xyz(a):
        return " ".join(f"{x:.9g}" for x in a)
    with path.open("w", encoding="ascii") as out:
        if fmt == "ply":
            out.write("ply\nformat ascii 1.0\n")
            out.write(f"element vertex {len(v)}\n")
            out.write("property float x\nproperty float y\nproperty float z\n")
            out.write(f"element face {len(f)}\n")
            out.write("property list uchar int vertex_indices\nend_header\n")
            for a in v:
                out.write(xyz(a)+"\n")
            for face in f:
                out.write("3 "+xyz(face)+"\n")
        elif fmt == "obj":
            for a in v:
                out.write("v "+xyz(a)+"\n")
            for face in f:
                out.write("f "+xyz(face+1)+"\n")
        elif fmt == "stl":
            out.write("solid depthmap\n")
            for tri in v[f]:
                n = unit(np.cross(tri[1]-tri[0], tri[2]-tri[0]))
                out.write("  facet normal "+xyz(n)+"\n    outer loop\n")
                for a in tri:
                    out.write("      vertex "+xyz(a)+"\n")
                out.write("    endloop\n  endfacet\n")
            out.write("endsolid depthmap\n")
        else:
            raise ValueError("Поддерживаются ply, obj, stl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    base = args.config.resolve().parent
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    d = read_depth(base/cfg["input"]["file_name"])
    v, f = make_mesh(d)
    out = cfg["output"]
    mesh_path = base/out["file_name"]
    image_path = base/cfg["image"]["file_name"]
    for path in (mesh_path, image_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    export_mesh(mesh_path, out["format"].lower(), v, f)
    render(v, f, cfg).save(image_path, format="BMP")
    print(f"Height={d.shape[0]} Width={d.shape[1]}")
    print(f"Vertices={len(v)} Faces={len(f)}")
    print("Mesh:", mesh_path.name, "| Image:", image_path.name)


if __name__ == "__main__":
    main()
