import numpy as np
import math
import matplotlib.pyplot as plt
import sys
import ThreeDMesh

show_window = False

mult = 1

#w = 600 * mult
#h = 400 * mult
w = 1920 * mult
h = 1080 * mult
w = int(w)
h = int(h)

# PyPlot Pause that does not gain focus each time pause() is called
import time
def pltpause(interval):
    manager = plt._pylab_helpers.Gcf.get_active()
    if manager is not None:
        canvas = manager.canvas
        if canvas.figure.stale:
            canvas.draw_idle()        
        #plt.show(block=False)
        canvas.start_event_loop(interval)
    else:
        time.sleep(interval)

def crossP(left,right):
    x = ((left[1] * right[2]) - (left[2] * right[1]))
    y = ((left[2] * right[0]) - (left[0] * right[2]))
    z = ((left[0] * right[1]) - (left[1] * right[0]))
    return np.array([x,y,z])

def dotP(left,right):
    return left[0]*right[0] + left[1]*right[1] + left[2]*right[2]

def normalize(x):
    #x /= np.linalg.norm(x)
    x = x/math.sqrt( dotP(x,x))
    return x

def intersect_plane(O, D, P, N):
    # Return the distance from O to the intersection of the ray (O, D) with the
    # plane (P, N), or +inf if there is no intersection.
    # O and P are 3D points, D and N (normal) are normalized vectors.
    denom = dotP(D, N)
    if abs(denom) < 1e-6:
        return np.inf
    d = dotP(P - O, N) / denom
    if d < 0:
        return np.inf
    return d

def intersect_sphere(O, D, S, R):
    # Return the distance from O to the intersection of the ray (O, D) with the
    # sphere (S, R), or +inf if there is no intersection.
    # O and S are 3D points, D (direction) is a normalized vector, R is a
    # scalar.
    a = dotP(D, D)
    OS = O - S
    b = 2 * dotP(D, OS)
    c = dotP(OS, OS) - R * R
    disc = b * b - 4 * a * c
    if disc > 0:
        distSqrt = math.sqrt(disc)
        q = (-b - distSqrt) / 2.0 if b < 0 else (-b + distSqrt) / 2.0
        t0 = q / a
        t1 = c / q
        t0, t1 = min(t0, t1), max(t0, t1)
        if t1 >= 0:
            return t1 if t0 < 0 else t0
    return np.inf

def intersect_triangle(O, D, N, V, E):
    if dotP(D,N) == 0: # D is parallel to the triangle
        return np.inf
    h = crossP(D,E[1])
    f = 1 / dotP(E[0],h)
    s = O - V[0]
    u = dotP(s,h) * f
    if u < 0 or u > 1:
        return np.inf
    q = crossP(s,E[0])
    v = f * dotP(D,q)
    if v < 0 or u + v > 1:
        return np.inf
    t = f * dotP(E[1],q)
    if t <= 0:
        return np.inf
    # D is a unit vector so D * t = t
    return t

def intersect(O, D, obj):
    if obj['type'] == 'plane':
        return intersect_plane(O, D, obj['position'], obj['normal'])
    elif obj['type'] == 'sphere':
        return intersect_sphere(O, D, obj['position'], obj['radius'])
    elif obj['type'] == 'triangle':
        return intersect_triangle(O, D, obj['normal'], obj['vectors'], obj['edges'])
    else:
        return np.inf

def get_normal(obj, M):
    # Find normal.
    if obj['type'] == 'sphere':
        N = normalize(M - obj['position'])
    elif obj['type'] == 'plane':
        N = obj['normal']
    elif obj['type'] == 'triangle':
        N = obj['normal']
    return N
    
def get_color(obj, M):
    color = obj['color']
    if len(color) == 4:
        color = np.array(checkerboard(M[0],M[2],color[0],color[1],color[2],color[3]))
    if not hasattr(color, '__len__'):
        color = color(M)
    return color

def trace_ray(rayO, rayD, scene, L, color_light, O):
    # Find first point of intersection with the scene.
    t = np.inf
    for i, obj in enumerate(scene):
        t_obj = intersect(rayO, rayD, obj)
        if t_obj < t:
            t, obj_idx = t_obj, i
    # Return None if the ray does not intersect any object.
    if t == np.inf:
        return
    # Find the object.
    obj = scene[obj_idx]
    # Find the point of intersection on the object.
    M = rayO + rayD * t
    # Find properties of the object.
    N = get_normal(obj, M)
    color = get_color(obj, M)
    toL = normalize(L - M)
    toO = normalize(O - M)
    # Shadow: find if the point is shadowed or not.
    l = [intersect(M + N * .0001, toL, obj_sh) 
            for k, obj_sh in enumerate(scene) if k != obj_idx]
    if l and min(l) < np.inf:
        return
    # Start computing the color.
    col_ray = ambient
    # Lambert shading (diffuse).
    col_ray += obj.get('diffuse_c', diffuse_c) * max(dotP(N, toL), 0) * color
    # Blinn-Phong shading (specular).
    col_ray += obj.get('specular_c', specular_c) * max(dotP(N, normalize(toL + toO)), 0) ** specular_k * color_light
    return obj, M, N, col_ray

def add_sphere(position, radius, color, material=[1.,1.,.5]):
    return dict(type='sphere', position=np.array(position), 
        radius=np.array(radius), color=np.array(color),
        diffuse_c=material[0], specular_c=material[1], reflection=material[2])
    
def add_plane(position, normal, color, material=[.75,.5,.25]):
    return dict(type='plane', position=np.array(position), 
        normal=np.array(normalize(np.array(normal))),
        color=color,
        diffuse_c=material[0], specular_c=material[1], reflection=material[2])

def add_triangle(position, size, normal, vectors, color, material=[1.,1.,.5]):
    V = np.array(position) + (np.array(vectors)*size)
    edge1 = V[1] - V[0]
    edge2 = V[2] - V[0]
    return dict(type='triangle', color=np.array(color), vectors=np.array(V),
        edges=np.array([edge1,edge2]), normal=np.array(normalize(np.array(normal))),
        diffuse_c=material[0], specular_c=material[1], reflection=material[2])

def add_mesh(filename, position, size, color, material=[1.,1.,.5]):
    stlmesh = ThreeDMesh.loadStl(filename)
    return dict(type='mesh', position=np.array(position),
        filename=filename,
        size=np.array(size), color=np.array(color),
        material=material, vectors = stlmesh.mesh.vectors,
        normals = stlmesh.mesh.normals
        )
    
class sceneGen:
    def __init__(self):
        pass
    def new(self,objects):
        self.scene = []
        for s_object in objects:
            if s_object["type"] == "mesh":
                for i in range(len(s_object["vectors"])):
                    self.scene.append(add_triangle(s_object["position"], s_object["size"], s_object["normals"][i], s_object["vectors"][i], s_object["color"], s_object["material"]))
            else:
                self.scene.append(s_object)
        print("Scene created with %s primatives" % len(self.scene))

def checkerboard(v1,v2,v1size,v2size,color1,color2):
        if (int(v1 * v1size) % 2) == (int(v2 * v2size) % 2):
            return color1
        else:
            return color2

# Default light and material parameters.
ambient = 0. # .05
diffuse_c = 1.
specular_c = 1.
specular_k = 50
reflection = 1.

depth_max = 10  # Maximum number of light reflections.
reflection_threshold = .01 # Minimum total ray reflection

r = float(w) / h
# Screen coordinates: x0, y0, x1, y1.
S = (-1., -1. / r + .25, 1., 1. / r + .25)

# Loop through all pixels.
#import threading
from multiprocessing import Process, Queue, Manager, Array, cpu_count

def processRay(name, wq, fd, ql, scene, L, color_light, O, Q):
    print(name + " - Started")
    col = np.zeros(3)  # Current color.
    imgcolumn = np.zeros((h, 3)) # Current column
    while not wq.empty():
        data = None
        ql.acquire()
        if not wq.empty():
            data = wq.get()
        ql.release()

        if data:
            i = data[0]
            x = data[1]
        
            imgcolumn[:,:] = 0
            for j, y in enumerate(np.linspace(S[1], S[3], h)):
                col[:] = 0
                Q[:2] = (x, y)
                D = normalize(Q - O)
                depth = 0
                rayO, rayD = O, D
                reflection = 1.
                # Loop through initial and secondary rays.
                while depth < depth_max and reflection > reflection_threshold:
                    traced = trace_ray(rayO, rayD, scene, L, color_light, O)
                    if not traced:
                        break
                    obj, M, N, col_ray = traced
                    # Reflection: create a new ray.
                    rayO, rayD = M + N * .0001, normalize(rayD - 2 * dotP(rayD, N) * N)
                    depth += 1
                    col += reflection * col_ray
                    reflection *= obj.get('reflection', reflection)
                imgcolumn[h - j - 1, :] = np.clip(col, 0, 1)
            fd.put([i,imgcolumn])
    print(name + " - Finished")

def hms_string(sec_elapsed):
    h = int(sec_elapsed / (60 * 60))
    m = int((sec_elapsed % (60 * 60)) / 60)
    s = sec_elapsed % 60.
    return "{}:{:>02}:{:>05.2f}".format(h, m, s)

def run_main():
    print("Image size: " + str(w) + "x" + str(h))

    # List of objects.
    color_black = np.array([0., 0., 0.])
    color_white = np.array([1., 1., 1.])

    SG = sceneGen()
    SG.new([
             add_sphere([.75, .1, 1.], .6, [0., 0., 1.], [.1,1.,.5]),
             add_sphere([-.75, .1, 2.25], .6, [.5, .223, .5], [1.,.1,.5]),
             add_sphere([-2.75, .1, 3.5], .6, [1., .572, .184], [1.,1.,.95]),
             add_sphere([-1, -.3, .6], .2, [1.,1.,1.], [0.,0.,1.]),
             add_plane([0., -.5, 0.], [0., 1., 0.], [2,2,color_white,color_black], [.75,.5,.25]),
             #add_plane([0., -.5, 0.], [0., 1., 0.], np.array([1.,1.,1.]), [.75,.5,.25]),
             add_sphere([0., 0., -1.6], .6, [0., 1., .25], [1.,.1,.1]),
             #add_mesh("cube.stl", [-.2, -.25, .2], .25, [.5, .223, .5], [1.,.1,0.])
             #add_mesh("teapot.stl", [-.75, .5, 2.25], 2., [.6, .2, .9], [1.,.5,.5])
             ])

    # Light position and color.
    #L = np.array([5., 5., -10.])
    L = np.array([0., 1.3, -1.])
    color_light = np.ones(3)

    O = np.array([0., 0.35, -1.])  # Camera.
    Q = np.array([0., 0., 0.])  # Camera pointing to.

    img = np.zeros((h, w, 3))

    # Prepare for processes
    manager = Manager()
    workQueue = manager.Queue(w+1)
    qLock = manager.Lock()
    threads = []
    finished_data = manager.Queue(w+1)
    for i, x in enumerate(np.linspace(S[0], S[2], w)):
        workQueue.put([i,x])

    print("Starting Processes...")
    for n in range(int(cpu_count())*2):
    #for n in range(4):
        thread = Process(target=processRay, args=("Process-" + str(n), workQueue, finished_data, qLock, SG.scene, L, color_light, O, Q))
        thread.start()
        threads.append(thread)

    if show_window:
        pltimg = plt.imshow(img)
        plt.title("0%")
        plt.draw()
        plt.pause(0.01)
    starttime = time.time()
    print("Waiting for raytraced data...")
    complete_columns = 0
    process_complete = False
    while not process_complete:
        process_complete = True
        for thread in threads:
            process_complete = process_complete and not thread.is_alive()
        new_data = False
        while not finished_data.empty():
            data = finished_data.get()
            new_data = True
            complete_columns += 1
            img[:,data[0]] = data[1]
            print('{:.2%}'.format(complete_columns/w),end="\r")
            sys.stdout.flush()
        if new_data and show_window:
            pltimg.set_data(img)
            plt.title('{:.2%}'.format(complete_columns/w))
            plt.draw()
            pltpause(0.01)
    print("100%    ")
    print("Raytracing Finished")
    
    totaltime = time.time() - starttime
    print(hms_string(totaltime))
    if show_window:
        pltimg.set_data(img)
        plt.title("100%")
        plt.draw()
        pltpause(0.01)

    for thread in threads:
        thread.join()

    if show_window:
        plt.show()
        plt.close()
    plt.imsave("renders/" + str(w) + "x" + str(h) + '-RayTrace.png', img)
    
    
if __name__ == "__main__":
    run_main()
