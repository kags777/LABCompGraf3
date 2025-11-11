import numpy as np
from PIL import Image

W, H = 640, 400          
ASPECT = W / H
FOV = 60                 
NEAR_PLANE = 1.0
MAX_DIST = 1e6
EPS = 1e-5
np.random.seed(42)

class Vector:
    def __init__(self, x, y=None, z=None):
        if y is None and z is None:
            self.v = np.array(x, dtype=np.float64)
        else:
            self.v = np.array([x, y, z], dtype=np.float64)

    def __add__(self, other): return Vector(self.v + other.v)
    def __sub__(self, other): return Vector(self.v - other.v)
    def __mul__(self, s): return Vector(self.v * s)
    __rmul__ = __mul__
    def dot(self, other): return float(np.dot(self.v, other.v))
    def norm(self): return np.linalg.norm(self.v)
    def normalized(self):
        n = self.norm()
        return Vector(self.v / n) if n != 0 else Vector(self.v)
    def __repr__(self): return f"Vector({self.v})"


class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction.normalized()


class Sphere:
    def __init__(self, center, radius, color):
        self.center = Vector(center)
        self.radius = radius
        self.color = np.array(color, dtype=np.float64)


NUM_SPHERES = 10
spheres = []
for _ in range(NUM_SPHERES):
    cx = np.random.uniform(-6, 6)
    cy = np.random.uniform(-3, 3)
    cz = np.random.uniform(-5, -15)
    r = np.random.uniform(0.6, 2.2)
    color = np.random.uniform(0.2, 1.0, size=3)
    spheres.append(Sphere((cx, cy, cz), r, color))

light_pos = np.array([5.0, 8.0, -2.0])
light_intensity = 1.0

cam_pos = np.array([0.0, 0.0, 0.0])

screen_y = np.tan(np.deg2rad(FOV / 2)) * NEAR_PLANE
screen_x = screen_y * ASPECT

px = (np.linspace(0, W - 1, W) + 0.5) / W * 2 - 1
py = (np.linspace(0, H - 1, H) + 0.5) / H * 2 - 1
px = px * screen_x
py = -py * screen_y

pxs, pys = np.meshgrid(px, py)
dirs = np.stack([pxs, pys, -np.ones_like(pxs) * NEAR_PLANE], axis=-1)
dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)

N = H * W
ray_dirs = dirs.reshape((-1, 3))
ray_orig = np.tile(cam_pos, (N, 1))

t_all = np.full((NUM_SPHERES, N), np.inf)
for i, sp in enumerate(spheres):
    oc = ray_orig - sp.center.v
    b = np.einsum('ij,ij->i', oc, ray_dirs)
    c = np.einsum('ij,ij->i', oc, oc) - sp.radius ** 2
    disc = b * b - c
    mask = disc > 0
    if np.any(mask):
        sqrt_disc = np.sqrt(disc[mask])
        t1 = -b[mask] - sqrt_disc
        t2 = -b[mask] + sqrt_disc
        t = np.full_like(b, np.inf)
        t[mask] = np.where(t1 > EPS, t1, np.where(t2 > EPS, t2, np.inf))
        t_all[i] = t

t_min = np.min(t_all, axis=0)
hit_sphere_idx = np.argmin(t_all, axis=0)
hit_mask = t_min < np.inf


background = np.array([0.2, 0.35, 0.85])
img = np.zeros((N, 3))
img[~hit_mask] = background

hits_idx = np.where(hit_mask)[0]
if hits_idx.size > 0:
    t_hits = t_min[hits_idx]
    sph_idx_hits = hit_sphere_idx[hits_idx]
    points = ray_orig[hits_idx] + ray_dirs[hits_idx] * t_hits[:, None]
    normals = np.zeros_like(points)
    sph_colors = np.zeros((hits_idx.size, 3))
    for j, si in enumerate(sph_idx_hits):
        sp = spheres[si]
        normals[j] = (points[j] - sp.center.v) / sp.radius
        sph_colors[j] = sp.color

    to_light = light_pos - points
    dist_to_light = np.linalg.norm(to_light, axis=1)
    to_light_dir = to_light / dist_to_light[:, None]

    cos_angles = np.einsum('ij,ij->i', normals, to_light_dir)
    cos_angles = np.clip(cos_angles, 0.0, 1.0)

    
    shadow_orig = points + normals * EPS * 10
    t_shadows = np.full((NUM_SPHERES, hits_idx.size), np.inf)
    for i, sp in enumerate(spheres):
        oc = shadow_orig - sp.center.v
        b = np.einsum('ij,ij->i', oc, to_light_dir)
        c = np.einsum('ij,ij->i', oc, oc) - sp.radius ** 2
        disc = b * b - c
        mask = disc > 0
        if np.any(mask):
            sqrt_disc = np.sqrt(disc[mask])
            t1 = -b[mask] - sqrt_disc
            t2 = -b[mask] + sqrt_disc
            t = np.full_like(b, np.inf)
            t[mask] = np.where(t1 > EPS, t1, np.where(t2 > EPS, t2, np.inf))
            t_shadows[i] = t

    t_shadows_min = np.min(t_shadows, axis=0)
    in_shadow = (t_shadows_min < dist_to_light - EPS)

    ambient = 0.05
    diffuse = cos_angles * light_intensity
    diffuse[in_shadow] = 0.0
    intensity = np.clip(ambient + diffuse, 0, 1)

    img[hits_idx] = sph_colors * intensity[:, None]

gamma = 1 / 2.2
img = np.clip(img, 0, 1) ** gamma
img8 = (img * 255).astype(np.uint8)
img2 = img8.reshape((H, W, 3))

Image.fromarray(img2).save("output.png")
print("Рендер завершён! Изображение сохранено как output.png")
