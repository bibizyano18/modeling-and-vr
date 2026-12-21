"""
управление: лкм — поворот, колесо — масштаб,
стрелки — поворот, R — сброс вида, esc — выход
"""
import argparse
import struct
from pathlib import Path

import numpy as np


def read_depth_map(filename: Path, header="auto"):
    raw = filename.read_bytes()
    formats = {"int32": "<ii", "int64": "<qq", "float64": "<dd"}
    options = formats.items() if header == "auto" else [(header, formats[header])]
    candidates = []
    for kind, fmt in options:
        size = struct.calcsize(fmt)
        if len(raw) < size:
            continue
        h_raw, w_raw = struct.unpack_from(fmt, raw, 0)
        if kind == "float64":
            if not (np.isfinite(h_raw) and np.isfinite(w_raw)):
                continue
            if not (h_raw.is_integer() and w_raw.is_integer()):
                continue
        h, w = int(h_raw), int(w_raw)
        if not (1 <= h <= 100000 and 1 <= w <= 100000):
            continue
        if size + 8 * h * w == len(raw):
            candidates.append((kind, h, w, size))
    if not candidates:
        raise ValueError(
            "Не удалось определить размеры карты. Проверьте файл .dat и тип "
            "Height/Width. Можно указать --header int32, int64 или float64."
        )
    if len(candidates) > 1:
        raise ValueError(f"Неоднозначный формат заголовка: {candidates}. Задайте --header.")
    kind, height, width, offset = candidates[0]
    depth = np.frombuffer(raw, dtype="<f8", count=height * width, offset=offset)
    depth = depth.reshape((height, width)).copy()
    print(f"Заголовок: {kind}; Height={height}; Width={width}; данных={depth.size}")
    print(f"Корректных глубин (не ноль): {np.count_nonzero(np.isfinite(depth) & (depth != 0))}")
    return depth


def make_mesh(depth, max_jump=0.0):
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth != 0.0)
    ids = -np.ones((h, w), dtype=np.int64)
    rows, cols = np.nonzero(valid)
    ids[rows, cols] = np.arange(len(rows))
    if len(rows) == 0:
        raise ValueError("В карте нет действительных ненулевых глубин")
    # X,Y — координаты ячейки, Z — глубина.
    # Высота по оси Y инвертирована, чтобы верхняя строка была наверху.
    scale = 2.0 / max(h - 1, w - 1, 1)
    x = (cols - (w - 1) / 2.0) * scale
    y = ((h - 1) / 2.0 - rows) * scale
    z = depth[rows, cols].astype(np.float64)
    z = (z - z.mean()) * scale  # сдвиг без изменения перепада глубины
    vertices = np.column_stack((x, y, z)).astype(np.float32)
    faces = []

    def add_triangle(cells):
        if not all(valid[r, c] for r, c in cells):
            return
        if max_jump > 0:
            zs = [float(depth[r, c]) for r, c in cells]
            if max(zs) - min(zs) > max_jump:
                return
        faces.append(tuple(int(ids[r, c]) for r, c in cells))

    for r in range(h - 1):
        for c in range(w - 1):
            a, b, d, e = (r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)
            # Две половины каждой ячейки; пропуски глубины не соединяем.
            add_triangle((a, d, b))
            add_triangle((b, d, e))
    faces = np.asarray(faces, dtype=np.int32).reshape((-1, 3))
    if len(faces) == 0:
        raise ValueError("Нет треугольников: карта слишком разреженная")
    print(f"Вершин: {len(vertices)}, треугольников: {len(faces)}")
    return vertices, faces


def export_ascii_ply(filename, vertices, faces):
    """Записывает ASCII PLY с геометрией и полигонами-треугольниками."""
    with open(filename, "w", encoding="ascii", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write("comment LR3 variant 3, depth map mesh\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\nend_header\n")
        for x, y, z in vertices:
            f.write(f"{x:.8g} {y:.8g} {z:.8g}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")
    print(f"Экспорт завершён: {filename}")


def show_opengl(vertices, faces):
    """Визуализирует ту же геометрию с помощью OpenGL (pygame создаёт окно)."""
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL
    from OpenGL.GL import (
        glEnable, glClear, glClearColor, glMatrixMode, glLoadIdentity,
        glBegin, glEnd, glVertex3fv, glNormal3fv, glColor3f, glLightfv,
        glViewport, glShadeModel, glPolygonMode, glDisable, glRotatef,
        glScalef, glTranslatef,
        GL_DEPTH_TEST, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
        GL_PROJECTION, GL_MODELVIEW, GL_TRIANGLES, GL_LIGHTING, GL_LIGHT0,
        GL_POSITION, GL_DIFFUSE, GL_SMOOTH, GL_FRONT_AND_BACK,
        GL_LINE, GL_FILL,
    )
    from OpenGL.GLU import gluPerspective

    pygame.init()
    pygame.display.set_mode((1100, 760), DOUBLEBUF | OPENGL | pygame.RESIZABLE)
    pygame.display.set_caption("ЛР3 Вариант 3 — карта глубины (OpenGL)")
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_POSITION, (2, 4, 6, 1))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1, 1, 1, 1))
    glShadeModel(GL_SMOOTH)
    glColor3f(0.65, 0.77, 0.93)
    glClearColor(0.10, 0.11, 0.14, 1)

    # Нормали для плоских треугольников: достаточно для проверки формы.
    tri = vertices[faces]
    norms = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(norms, axis=1)
    norms /= np.maximum(lengths[:, None], 1e-10)
    rot_x, rot_y, zoom, wire = 24.0, -30.0, 1.0, False
    dragging, last_mouse = False, (0, 0)
    running = True
    clock = pygame.time.Clock()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    rot_x, rot_y, zoom = 24.0, -30.0, 1.0
                elif event.key == pygame.K_w:
                    wire = not wire
                elif event.key == pygame.K_LEFT:
                    rot_y -= 8
                elif event.key == pygame.K_RIGHT:
                    rot_y += 8
                elif event.key == pygame.K_UP:
                    rot_x -= 8
                elif event.key == pygame.K_DOWN:
                    rot_x += 8
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging, last_mouse = True, event.pos
                elif event.button == 4:
                    zoom *= 1.10
                elif event.button == 5:
                    zoom /= 1.10
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx = event.pos[0] - last_mouse[0]
                dy = event.pos[1] - last_mouse[1]
                rot_y += dx * 0.45
                rot_x += dy * 0.45
                last_mouse = event.pos
            elif event.type == pygame.MOUSEWHEEL:
                zoom *= 1.10 ** event.y
        sw, sh = pygame.display.get_surface().get_size()
        glViewport(0, 0, sw, max(sh, 1))
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, sw / max(sh, 1), 0.01, 200)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glTranslatef(0, 0, -4)
        glScalef(zoom, zoom, zoom)
        glRotatef(rot_x, 1, 0, 0)
        glRotatef(rot_y, 0, 1, 0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if wire else GL_FILL)
        if wire:
            glDisable(GL_LIGHTING)
        else:
            glEnable(GL_LIGHTING)
        glBegin(GL_TRIANGLES)
        for face, normal in zip(faces, norms):
            glNormal3fv(normal)
            for vid in face:
                glVertex3fv(vertices[vid])
        glEnd()
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Карта глубины -> PLY и OpenGL")
    parser.add_argument("input", type=Path, help="DepthMap_3.dat или DepthMap_Test.dat")
    parser.add_argument("--output", type=Path, help="путь к выходному .ply")
    parser.add_argument("--header", choices=["auto", "int32", "int64", "float64"], default="auto")
    parser.add_argument("--max-jump", type=float, default=0.0,
                        help="максимально допустимый перепад глубин в треугольнике; 0 = без фильтра")
    parser.add_argument("--no-view", action="store_true", help="только экспорт, без окна OpenGL")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Файл не найден: {args.input}")
    depth = read_depth_map(args.input, args.header)
    vertices, faces = make_mesh(depth, max_jump=args.max_jump)
    output = args.output or args.input.with_suffix(".ply")
    export_ascii_ply(output, vertices, faces)
    if not args.no_view:
        show_opengl(vertices, faces)


if __name__ == "__main__":
    main()
