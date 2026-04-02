import numpy as np
import math
import matplotlib.pyplot as plt
import time
from functools import reduce

mult = 1
w = 400 * mult
h = 300 * mult
#w = 1920 * mult
#h = 1080 * mult
w = int(w)
h = int(h)

class vec3():
    def __init__(self, x, y, z):
        (self.x, self.y, self.z) = (x, y, z)
    def __mul__(self, other):
        return vec3(self.x * other, self.y * other, self.z * other)
    def __add__(self, other):
        return vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def dot(self, other):
        return (self.x * other.x) + (self.y * other.y) + (self.z * other.z)
    def mult(self, other):
        return vec3(self.x * other.x, self.y * other.y, self.z * other.z)
    def __abs__(self):
        return self.dot(self)
    def norm(self):
        mag = np.sqrt(abs(self))
        return self * (1.0 / np.where(mag == 0, 1, mag))
    def components(self):
        return (self.x, self.y, self.z)

rgb = vec3

FARAWAY = 1.0e39            # an implausibly huge distance

def raytrace(O, D, scene, E, L, color_light, ambient, specular_k, bounce = 0):
    # O is the ray origin, D is the normalized ray direction
    # scene is a list of Sphere objects (see below)
    # bounce is the number of the bounce, starting at zero for camera rays

    distances = [s.intersect(O, D) for s in scene]
    nearest = reduce(np.minimum, distances)
    color = rgb(0, 0, 0)
    for (s, d) in zip(scene, distances):
        color += s.light(O, D, d, scene, E, L, color_light, ambient, specular_k, bounce) * (nearest != FARAWAY) * (d == nearest)
    return color

class Primative:
    def diffusecolor(self, M):
        return self.diffuse

    def normal(self, M):
        return (M - self.c) * (1. / self.r)

    def light(self, O, D, d, scene, E, L, color_light, ambient, specular_k, bounce):
        M = (O + D * d)                         # intersection point
        N = self.normal(M)                      # normal
        toL = (L - M).norm()                    # direction to light
        toO = (E - M).norm()                    # direction to ray origin
        nudged = M + N * .0001                  # M nudged to avoid itself

        # Shadow: find if the point is shadowed or not.
        light_distances = [s.intersect(nudged, toL) for s in scene]
        light_nearest = reduce(np.minimum, light_distances)
        seelight = light_distances[scene.index(self)] == light_nearest

        # Ambient
        color = ambient

        # Lambert shading (diffuse)
        lv = np.maximum(N.dot(toL), 0)
        color += (self.diffusecolor(M) * self.diffuse_c * lv * seelight).mult(color_light)

        # Reflection
        if bounce < 2:
            rayD = (D - N * 2 * D.dot(N)).norm()
            color += raytrace(nudged, rayD, scene, E, L, color_light, ambient, specular_k, bounce + 1) * self.mirror

        # Blinn-Phong shading (specular)
        phong = N.dot((toL + toO).norm())
        color += color_light * self.specular_c * np.power(np.clip(phong, 0, 1), specular_k) * seelight
        #print(color.components())
        return color

class Sphere(Primative):
    def __init__(self, center, r, diffuse, material=[1.,1.,.5]):
        self.c = center
        self.r = r
        self.diffuse = diffuse
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]

    def intersect(self, O, D):
        b = 2 * D.dot(O - self.c)
        c = abs(self.c) + abs(O) - 2 * self.c.dot(O) - (self.r * self.r)
        disc = (b ** 2) - (4 * c)
        sq = np.sqrt(np.maximum(0, disc))
        h0 = (-b - sq) / 2
        h1 = (-b + sq) / 2
        h = np.where((h0 > 0) & (h0 < h1), h0, h1)

        pred = (disc > 0) & (h > 0)
        return np.where(pred, h, FARAWAY)

class CheckeredSphere(Sphere):
    def __init__(self, center, r, diffuse, diffuse_off, chk_x, chk_z, material=[1.,1.,.5]):
        self.c = center
        self.r = r
        self.diffuse = diffuse
        self.diffuse_off = diffuse_off
        self.chk_x = chk_x
        self.chk_z = chk_z
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def diffusecolor(self, M):
        checker = ((M.x * self.chk_x).astype(int) % 2) == ((M.z * self.chk_z).astype(int) % 2)
        return self.diffuse * checker + self.diffuse_off * (1. - checker)

class Plane(Primative):
    def __init__(self, position, normal, diffuse, material=[.75,.5,.25]):
        self.p = position
        self.n = normal
        self.diffuse = diffuse
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def normal(self, M):
        return self.n
    def intersect(self, O, D):
        denom = D.dot(self.n)
        d = np.where(denom,(self.p - O).dot(self.n) / denom,FARAWAY)
        return np.where(d < 0, FARAWAY, d)

class CheckeredPlane(Plane):
    def __init__(self, position, normal, diffuse, diffuse_off, chk_x, chk_z, material=[.75,.5,.25]):
        self.p = position
        self.n = normal
        self.diffuse = diffuse
        self.diffuse_off = diffuse_off
        self.chk_x = chk_x
        self.chk_z = chk_z
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def diffusecolor(self, M):
        checker = ((M.x * self.chk_x).astype(int) % 2) == ((M.z * self.chk_z).astype(int) % 2)
        return self.diffuse * checker + self.diffuse_off * (1. - checker)

class Triangle(Primative):
    def __init__(self, position, size, normal, vectors, diffuse, material=[1.,1.,.5]):
        V = np.array(position) + (np.array(vectors)*size)
        edge1 = V[1] - V[0]
        edge2 = V[2] - V[0]
        self.n = np.array(normalize(np.array(normal)))
        self.v = np.array(vectors)
        self.edges = np.array([edge1,edge2])
        self.diffuse = diffuse
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def normal(self, M):
        return self.n


scene = [
    Sphere(vec3(.75, .1, 1.), .6, rgb(0, 0, 1), [1.,1.,.5]),
    Sphere(vec3(-.75, .1, 2.25), .6, rgb(.5, .223, .5), [1.,1.,.5]),
    Sphere(vec3(-2.75, .1, 3.5), .6, rgb(1., .572, .184), [1.,1.,.5]),
    #CheckeredSphere(vec3(0,-99999.5, 0), 99999, rgb(.75, .75, .75), rgb(0., 0., 0.), 2, 2, [.75,.5,.25]),
    CheckeredPlane(vec3(0., -.5, 0.), vec3(0., 1., 0.), rgb(1.,1.,1.), rgb(0.,0.,0.), 2, 2, [.75,.5,.25])
    ]

def run_main():
    # Light position and color.
    L = vec3(0., 1.3, -1.)
    color_light = rgb(1., 1., 1.)

    E = vec3(0., .35, -1.)  # Camera.
    baseQ = vec3(0., 0., 0.)    # Camera pointing to.

    ambient = rgb(0., 0., 0.)
    specular_k = 50

    r = float(w) / h
    # Screen coordinates: x0, y0, x1, y1.
    S = (-1., 1. / r + .25, 1., -1. / r + .25)
    y = np.linspace(S[1], S[3], h)

    img = np.zeros((h,w,3))

    t0 = time.time()
    
    print("Raytracing Started")
    for i, x in enumerate(np.linspace(S[0], S[2], w)):
        Q = baseQ + vec3(x, y, 0)
        print(i)
        color = raytrace(E, (Q - E).norm(), scene, E, L, color_light, ambient, specular_k)
        colordata = color.components()
        img[:,i,0] = colordata[0]
        img[:,i,1] = colordata[1]
        img[:,i,2] = colordata[2]
    
    print("Took", time.time() - t0)

    img = np.clip(img,0.,1.)
    plt.imshow(img)
    plt.show()
    plt.close()
    plt.imsave("renders/fig.png",img)

if __name__ == "__main__":
    run_main()
