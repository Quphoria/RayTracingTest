import numpy as np
import math
import numbers
from functools import reduce
import ThreeDMesh2

def extract(cond, x):
    if isinstance(x, numbers.Number):
        return x
    else:
        return np.extract(cond, x)

FARAWAY = 1.0e39            # an implausibly huge distance
PI = math.pi

class vec3():
    def __init__(self, x, y, z):
        self.array = np.array([x,y,z])
    def fromlist(veclist):
        return vec3(veclist[0],veclist[1],veclist[2])
    def repeat(self,n):
        return vec3(np.repeat(self.array[0],n),np.repeat(self.array[1],n),np.repeat(self.array[2],n))
    def __mul__(self, other):
        if isinstance(other,vec3):
            return vec3(self.array[0] * other.array, self.array[1] * other.array, self.array[2] * other.array)
        else:
            return vec3(self.array[0] * other, self.array[1] * other, self.array[2] * other)
    def __add__(self, other):
        if isinstance(other,vec3):
            return vec3(self.array[0] + other.array[0], self.array[1] + other.array[1], self.array[2] + other.array[2])
        else:
            return vec3(self.array[0] + other, self.array[1] + other, self.array[2] + other)
    def __sub__(self, other):
        if isinstance(other,vec3):
            return vec3(self.array[0] - other.array[0], self.array[1] - other.array[1], self.array[2] - other.array[2])
        else:
            return vec3(self.array[0] - other, self.array[1] - other, self.array[2] - other)
    def dot(self, other):
        return (self.array[0] * other.array[0]) + (self.array[1] * other.array[1]) + (self.array[2] * other.array[2])
    def cross(self, b):
        return vec3(self.array[1]*b.array[2] - self.array[2]*b.array[1],
             self.array[2]*b.array[0] - self.array[0]*b.array[2],
             self.array[0]*b.array[1] - self.array[1]*b.array[0])

    def mult(self, other):
        return vec3(self.array[0] * other.array[0], self.array[1] * other.array[1], self.array[2] * other.array[2])
    def get(self,indices):
        if isinstance(self.array[0],(float,int)):
            return self
        return vec3(self.array[0,indices],self.array[1,indices],self.array[2,indices])
    def set(self,indices,values):
        self.array[0,indices] = values.array[0]
        self.array[1,indices] = values.array[1]
        self.array[2,indices] = values.array[2]
    def indexadd(self,indices,values):
        self.array[0,indices] += values.array[0]
        self.array[1,indices] += values.array[1]
        self.array[2,indices] += values.array[2]
    def __abs__(self):
        return self.dot(self)
    def norm(self):
        mag = np.sqrt(abs(self))
        return self * (1.0 / np.where(mag == 0, 1, mag))
    def extract(self, cond):
        return vec3(extract(cond, self.array[0]),
                    extract(cond, self.array[1]),
                    extract(cond, self.array[2]))
    def place(self, cond):
        r = vec3(np.zeros(cond.shape), np.zeros(cond.shape), np.zeros(cond.shape))
        np.place(r.array[0], cond, self.array[0])
        np.place(r.array[1], cond, self.array[1])
        np.place(r.array[2], cond, self.array[2])
        return r
    def transform_perspective(self, matrix):
        pmatrix = np.ones([4])
        pmatrix[:] = self.array[:]
        resultmatrix = matrix * pmatrix
        resultmatrix /= resultmatrix[3]
        return vec3(resultmatrix[0],resultmatrix[1],resultmatrix[2])

rgb = vec3

class Quaternion:
    def __init__(self, W, X, Y ,Z): 
        self.w = W
        self.x = X
        self.y = Y
        self.z = Z

    def zero():
        return Quaternion(1.,0.,0.,0.)

    def euler(yaw, pitch, roll):
        cy = math.cos(yaw * 0.5);
        sy = math.sin(yaw * 0.5);
        cp = math.cos(pitch * 0.5);
        sp = math.sin(pitch * 0.5);
        cr = math.cos(roll * 0.5);
        sr = math.sin(roll * 0.5);
        
        w = cy * cp * cr + sy * sp * sr;
        x = cy * cp * sr - sy * sp * cr;
        y = sy * cp * sr + cy * sp * cr;
        z = sy * cp * cr - cy * sp * sr;
        return Quaternion(w,x,y,z)

    def aroundV(angle, vector): # Angle in radians, vec3 vector to rotate around
        a = angle
        v = vector.norm()
        w = math.cos(a/2)
        x = math.sin(a/2)*v.array[0]
        y = math.sin(a/2)*v.array[1]
        z = math.sin(a/2)*v.array[2]
        return Quaternion(w,x,y,z)

    def quaternion_mult(self,q,r):
        return Quaternion(r.w*q.w-r.x*q.x-r.y*q.y-r.z*q.z,
            r.w*q.x+r.x*q.w-r.y*q.z+r.z*q.y,
            r.w*q.y+r.x*q.z+r.y*q.w-r.z*q.x,
            r.w*q.z-r.x*q.y+r.y*q.x+r.z*q.w)

    def rotate(self, point):
        if self.x == 0. and self.y == 0. and self.z == 0.:
            return point
        r = Quaternion(0,point.array[0],point.array[1],point.array[2])
        q_conj = Quaternion(self.w,-self.x,-self.y,-self.z)
        p = self.quaternion_mult(self.quaternion_mult(self,r),q_conj)
        return vec3(p.x,p.y,p.z)

class Primative:
    def diffusecolor(self, M):
        return self.diffuse

    def normal(self, M):
        return (M - self.c) * (1. / self.r)

    def light(self, O, D, d, scene, E, lights, ambient, specular_k, current_mirror, depth_max, reflection_threshold, raytrace, bounce):
        M = (O + D * d)                         # intersection point
        N = self.normal(M)                      # normal
        toO = (E - M).norm()                    # direction to ray origin
        nudged = M + N * .0001                  # M nudged to avoid itself
        
        # Ambient
        color = ambient.repeat(d.shape[0])
        # Reflection
        indices = np.nonzero((d < FARAWAY) & (d > 0.))[0]
        if bounce < depth_max and current_mirror * self.mirror > reflection_threshold and indices.size > 0:
            if N.array.shape == (3,):
                rayD = (D.get(indices) - N * 2 * D.get(indices).dot(N)).norm()
            else:
                rayD = (D.get(indices) - N.get(indices) * 2 * D.get(indices).dot(N.get(indices))).norm()
            color.indexadd(indices,raytrace(nudged.get(indices), rayD, scene, E, lights, ambient, specular_k, current_mirror*self.mirror, bounce + 1) * self.mirror)
        
        for l in lights.l:
            toL = (l.p - M).norm()                    # direction to light
            indices = np.nonzero(l.visible(toL))[0]
            if indices.size > 0:
                # Shadow: find if the point is shadowed or not.
                light_distances = [s.intersect(nudged.get(indices), toL.get(indices)) for s in scene]
                light_nearest = reduce(np.minimum, light_distances)
                indices2 = np.nonzero(light_distances[scene.index(self)] == light_nearest)[0]
                if indices2.size > 0:
                    indices = indices[indices2]
                    _N = N.get(indices)
                    _M = M.get(indices)
                    _toL = toL.get(indices)
                    _toO = toO.get(indices)
                    _d = d[indices]

                    # Lambert shading (diffuse)
                    lv = np.maximum(_N.dot(_toL), 0) #Range here...
                    intensity = np.maximum((l.r - _d)/l.r, 0)
                    color.indexadd(indices,(self.diffusecolor(_M) * self.diffuse_c * lv * intensity * l.i).mult(l.c))
        
                    # Blinn-Phong shading (specular)
                    phong = _N.dot((_toL + _toO).norm())
                    color.indexadd(indices,l.c * self.specular_c * np.power(np.clip(phong, 0, 1), specular_k))
        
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
    def __init__(self, center, r, diffuse, diffuse_off, chk_x, chk_y, chk_z, material=[1.,1.,.5]):
        self.c = center
        self.r = r
        self.diffuse = diffuse
        self.diffuse_off = diffuse_off
        self.chk_x = chk_x
        self.chk_y = chk_y
        self.chk_z = chk_z
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def diffusecolor(self, M):
        checker = ((M.array[0] * self.chk_x).astype(int) % 2) == ((M.array[1] * self.chk_y).astype(int) % 2)
        checker2 = ((M.array[0] * self.chk_x).astype(int) % 2) == ((M.array[2] * self.chk_z).astype(int) % 2)
        return self.diffuse * checker * checker2 + self.diffuse_off * (1. - checker * checker2)

class Plane(Primative):
    def __init__(self, position, normal, diffuse, material=[.75,.5,.25]):
        self.p = position
        self.n = normal.norm()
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
        self.n = normal.norm()
        self.diffuse = diffuse
        self.diffuse_off = diffuse_off
        self.chk_x = chk_x
        self.chk_z = chk_z
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def diffusecolor(self, M):
        checker = ((M.array[0] * self.chk_x).astype(int) % 2) == ((M.array[2] * self.chk_z).astype(int) % 2)
        return self.diffuse * checker + self.diffuse_off * (1. - checker)

class Triangle(Primative):
    def __init__(self, position, rotation, size, normal, vectors, diffuse, material=[1.,1.,.5]):
        V = []
        for vector in vectors:
            V.append(position + rotation.rotate(vec3.fromlist(vector) * size))
        edge1 = V[1] - V[0]
        edge2 = V[2] - V[0]
        self.v = V
        self.n = rotation.rotate(vec3.fromlist(normal)).norm()
        self.edges = np.array([edge1,edge2])
        self.diffuse = diffuse
        self.diffuse_c = material[0]
        self.specular_c = material[1]
        self.mirror = material[2]
    def normal(self, M):
        return self.n
    def intersect(self, O , D):
        # Möller–Trumbore ray-triangle intersection algorithm:
        t = np.zeros([D.array.shape[1]])
        DdotN = D.dot(self.n)
        i_indices = np.nonzero(DdotN != 0)[0]
        if len(i_indices) > 0:
            O = O.get(i_indices)
            D = D.get(i_indices)
            h = D.cross(self.edges[1])
            a = h.dot(self.edges[0])
            f = 1 / np.where(a == 0.,1.,a)
            s = O - self.v[0]
            u = h.dot(s) * f
            i_indices = np.nonzero((u >= 0) & (u <= 1) & (a != 0.))[0]
            if len(i_indices) > 0:
                q = s.get(i_indices).cross(self.edges[0])
                f = f[i_indices]
                v = f * D.get(i_indices).dot(q)
                uv = u[i_indices] + v
                i2_indices = np.nonzero((v >= 0) & (uv <= 1))[0]
                if len(i2_indices) > 0:
                    i_indices = i_indices[i2_indices]
                    t[i_indices] = f[i2_indices] * q.get(i2_indices).dot(self.edges[1])
        t = np.where((t <= 0),FARAWAY,t)
        # D is a unit vector so D * t = t
        return t

class TextureTriangle(Triangle):
    def diffusecolor(self, M):
        return rgb(1.,1.,1.)

class Mesh(Primative):
    def __init__(self, filename, position, rotation, size, diffuse, material):
        self.filename = filename
        self.p = position
        self.r = rotation
        self.size = size
        self.diffuse = diffuse
        self.material = material
        self.filetype = filename.split(".")[-1].lower()
        if self.filetype == "stl":
            stlmesh = ThreeDMesh2.loadStl(filename)
            # Swap y and z axis
            self.vectors = np.zeros(stlmesh.mesh.vectors.shape)
            self.normals = np.zeros(stlmesh.mesh.normals.shape)
            self.vectors[:,:,0] = stlmesh.mesh.vectors[:,:,0]
            self.vectors[:,:,1] = stlmesh.mesh.vectors[:,:,2]
            self.vectors[:,:,2] = stlmesh.mesh.vectors[:,:,1]
            self.normals[:,0] = -stlmesh.mesh.normals[:,0]
            self.normals[:,1] = -stlmesh.mesh.normals[:,2]
            self.normals[:,2] = -stlmesh.mesh.normals[:,1]
        elif self.filetype == "3mf":
            print("DEV ONLY")
            self.objects = []


class Camera:
    def __init__(self, position, pointingtowards, w, h, fovangle):
        self.p = position
        self.q = (pointingtowards - position).norm()
        self.w = w
        self.h = h
        a = np.clip(fovangle,PI*0.05/180,PI*179.95/180) / 2
        self.tangle = math.tan(a)

class AmbientLight:
    def __init__(self, color):
        self.c = color

class PointLight:
    def __init__(self, position, color, range, intensity):
        self.p = position
        self.c = color
        self.r = range
        self.i = intensity
    def visible(self, vectors):
        return np.ones([vectors.array.shape[1]])

class SpotLight(PointLight):
    def __init__(self, position, color, range, intensity, direction_vector, angle):
        self.p = position
        self.c = color
        self.r = range
        self.i = intensity
        self.cangle = math.cos(angle/2)
        self.v = direction_vector.norm()
    def visible(self, vectors):
        dp = vectors.dot(self.v) / abs(vectors)
        return np.where(dp>=self.cangle,1.,0.)