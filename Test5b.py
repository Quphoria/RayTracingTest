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

FARAWAY = 1.0e39            # an implausibly huge distance

def normalize(x):
    norm=np.linalg.norm(x, ord=1)
    return np.where(norm == 0, x, x/norm)

def normalize_rows(x: np.ndarray):
    return x/np.linalg.norm(x, ord=2, axis=1, keepdims=True)

def raytrace(O, D, scene, E, L, color_light, ambient, specular_k, h, bounce = 0):
    # O is the ray origin, D is the normalized ray direction
    # scene is a list of Sphere objects (see below)
    # bounce is the number of the bounce, starting at zero for camera rays

    distances = [s.intersect(O, D) for s in scene]
    nearest = reduce(np.minimum, distances)
    color = np.zeros([h,3])
    for (s, d) in zip(scene, distances):
        color += s.light(O, D, d, scene, E, L, color_light, ambient, specular_k, h, bounce) * (nearest != FARAWAY)[:,np.newaxis] * (d == nearest)[:,np.newaxis]
    return color

class Primative:
    def diffusecolor(self, M):
        return self.diffuse

    def normal(self, M):
        return normalize_rows((M - self.c) * (1. / self.r))

    def light(self, O, D, d, scene, E, L, color_light, ambient, specular_k, h, bounce):
        M = (O + (D * d[:,np.newaxis]))                         # intersection point
        N = self.normal(M)                      # normal
        toL = normalize_rows(L - M)                    # direction to light
        toO = normalize_rows(E - M)                    # direction to ray origin
        nudged = M + N * .0001                  # M nudged to avoid itself

        # Shadow: find if the point is shadowed or not.
        light_distances = [s.intersect(nudged, toL) for s in scene]
        light_nearest = reduce(np.minimum, light_distances)
        seelight = np.where(light_distances[scene.index(self)] == light_nearest,1.,.0)

        # Ambient
        color = np.repeat(ambient[np.newaxis,:],h,axis=0)


        # Lambert shading (diffuse)
        lv = np.maximum((N*toL).sum(axis=1), 0)
        shader_color = (self.diffusecolor(M) * lv[:,np.newaxis] * self.diffuse_c * color_light * seelight[:,np.newaxis])
        color += shader_color

        # Reflection
        if bounce < 2:
            if N.shape == (3):
                rayD1 = N.dot(D)
            else:
                rayD1 = (D*N).sum(axis=1)[:,np.newaxis]
            rayD = normalize_rows(D - (N * 2 * rayD1))
            color += raytrace(nudged, rayD, scene, E, L, color_light, ambient, specular_k, h, bounce + 1) * self.mirror

        # Blinn-Phong shading (specular)
        phong = (N*normalize_rows(toL + toO)).sum(axis=1)
        color += color_light * self.specular_c * np.power(np.clip(phong, 0, 1), specular_k)[:,np.newaxis] * seelight[:,np.newaxis]
        return color

class Sphere(Primative):
    def __init__(self, center, r, diffuse, material=[1.,1.,.5]):
        self.c = np.array(center)
        self.r = r
        self.diffuse = np.array(diffuse)
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]

    def intersect(self, O, D):
        if O.shape == (3,):
            b = 2 * np.inner(D,O - self.c)
            c1 = np.inner(O,O)
            c2 = np.inner(self.c,O)
        else:
            b = 2 * (D*(O - self.c)).sum(axis=1)
            c1 = (O*O).sum(axis=1)
            c2 = (O*self.c).sum(axis=1)
        c = np.dot(self.c,self.c) + c1 - 2 * c2 - (self.r * self.r)
        disc = (np.square(b)) - (4 * c)
        sq = np.sqrt(np.maximum(0, disc))
        h0 = (-b - sq) / 2
        h1 = (-b + sq) / 2
        h = np.where((h0 > 0) & (h0 < h1), h0, h1)

        pred = (disc > 0) & (h > 0)
        return np.where(pred, h, FARAWAY)

class CheckeredSphere(Sphere):
    def __init__(self, center, r, diffuse, diffuse_off, chk_x, chk_z, material=[1.,1.,.5]):
        self.c = np.array(center)
        self.r = r
        self.diffuse = np.array(diffuse)
        self.diffuse_off = np.array(diffuse_off)
        self.chk_x = chk_x
        self.chk_z = chk_z
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def diffusecolor(self, M):
        checker = ((M[0] * self.chk_x).astype(int) % 2) == ((M[2] * self.chk_z).astype(int) % 2)
        return self.diffuse * checker + self.diffuse_off * (1. - checker)

class Plane(Primative):
    def __init__(self, position, normal, diffuse, material=[.75,.5,.25]):
        self.p = np.array(position)
        self.n = np.array(normalize(np.array(normal)))
        self.diffuse = np.array(diffuse)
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
        self.p = np.array(position)
        self.n = np.array(normalize(np.array(normal)))
        self.diffuse = np.array(diffuse)
        self.diffuse_off = np.array(diffuse_off)
        self.chk_x = chk_x
        self.chk_z = chk_z
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def diffusecolor(self, M):
        checker = ((M[0] * self.chk_x).astype(int) % 2) == ((M[2] * self.chk_z).astype(int) % 2)
        return self.diffuse * checker + self.diffuse_off * (1. - checker)

class Triangle(Primative):
    def __init__(self, position, size, normal, vectors, diffuse, material=[1.,1.,.5]):
        V = np.array(position) + (np.array(vectors)*size)
        edge1 = V[1] - V[0]
        edge2 = V[2] - V[0]
        self.n = np.array(normalize(np.array(normal)))
        self.v = np.array(vectors)
        self.edges = np.array([edge1,edge2])
        self.diffuse = np.array(diffuse)
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def normal(self, M):
        return self.n


scene = [
    Sphere([.75, .1, 1.], .6, [0, 0, 1], [1.,1.,.5]),
    Sphere([-.75, .1, 2.25], .6, [.5, .223, .5], [1.,1.,.5]),
    Sphere([-2.75, .1, 3.5], .6, [1., .572, .184], [1.,1.,.5]),
    #CheckeredSphere([0,-99999.5, 0], 99999, [.75, .75, .75], [0., 0., 0.], 2, 2, [.75,.5,.25]),
    CheckeredPlane([0., -.5, 0.], [0., 1., 0.], [1.,1.,1.], [0.,0.,0.], 2, 2, [.75,.5,.25])
    ]

def run_main():
    # Light position and color.
    L = np.array([0., 1.3, -1.])
    color_light = np.array([.5, 1., 1.])

    E = np.array([0., .35, -1.])  # Camera.
    baseQ = np.array([0., 0., 0.])    # Camera pointing to.

    ambient = np.array([0., 0., 0.])
    specular_k = 50

    r = float(w) / h
    # Screen coordinates: x0, y0, x1, y1.
    S = (-1., 1. / r + .25, 1., -1. / r + .25)
    y = np.linspace(S[1], S[3], h)

    img = np.zeros((h,w,3))
    
    t0 = time.time()
    
    print("Raytracing Started")
    for i, x in enumerate(np.linspace(S[0], S[2], w)):
        Q = np.zeros([h,3])
        Q += baseQ
        Q[:,0] += x
        Q[:,1] += y
        print(i)
        color = raytrace(E, normalize_rows(Q - E), scene, E, L, color_light, ambient, specular_k, h)
        img[:,i,0] = color[:,0]
        img[:,i,1] = color[:,1]
        img[:,i,2] = color[:,2]
    
    print("Took", time.time() - t0)

    img = np.clip(img,0.,1.)
    plt.imshow(img)
    plt.show()
    plt.close()
    plt.imsave("renders/fig.png",img)

if __name__ == "__main__":
    run_main()
