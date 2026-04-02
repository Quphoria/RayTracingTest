import numpy as np
import math
import matplotlib.pyplot as plt
import sys

mult = 1

w = 600 * mult
h = 400 * mult
#w = 1920 * mult
#h = 1080 * mult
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

def normalize(x):
    #x /= np.linalg.norm(x)
    x = x/math.sqrt( np.dot(x,x))
    return x

def intersect_plane(O, D, P, N):
    # Return the distance from O to the intersection of the ray (O, D) with the
    # plane (P, N), or +inf if there is no intersection.
    # O and P are 3D points, D and N (normal) are normalized vectors.
    denom = np.dot(D, N)
    if abs(denom) < 1e-6:
        return np.inf
    d = np.dot(P - O, N) / denom
    if d < 0:
        return np.inf
    return d

def intersect_sphere(O, D, S, R):
    # Return the distance from O to the intersection of the ray (O, D) with the
    # sphere (S, R), or +inf if there is no intersection.
    # O and S are 3D points, D (direction) is a normalized vector, R is a
    # scalar.
    a = np.dot(D, D)
    OS = O - S
    b = 2 * np.dot(D, OS)
    c = np.dot(OS, OS) - R * R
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

def intersect(O, D, obj):
    if obj['type'] == 'plane':
        return intersect_plane(O, D, obj['position'], obj['normal'])
    elif obj['type'] == 'sphere':
        return intersect_sphere(O, D, obj['position'], obj['radius'])

def get_normal(obj, M):
    # Find normal.
    if obj['type'] == 'sphere':
        N = normalize(M - obj['position'])
    elif obj['type'] == 'plane':
        N = obj['normal']
    return N
    
def get_color(obj, M):
    color = obj['color']
    if not hasattr(color, '__len__'):
        color = color(M)
    return color

def trace_ray(rayO, rayD):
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
    col_ray += obj.get('diffuse_c', diffuse_c) * max(np.dot(N, toL), 0) * color
    # Blinn-Phong shading (specular).
    col_ray += obj.get('specular_c', specular_c) * max(np.dot(N, normalize(toL + toO)), 0) ** specular_k * color_light
    return obj, M, N, col_ray

def add_sphere(position, radius, color, material=[1.,1.,.5]):
    return dict(type='sphere', position=np.array(position), 
        radius=np.array(radius), color=np.array(color),
        diffuse_c=material[0], specular_c=material[1], reflection=material[2])
    
def add_plane(position, normal, material=[.75,.5,.25]):
    return dict(type='plane', position=np.array(position), 
        normal=np.array(normal),
        color=lambda M: (color_plane0 
            if (int(M[0] * 2) % 2) == (int(M[2] * 2) % 2) else color_plane1),
        diffuse_c=material[0], specular_c=material[1], reflection=material[2])
    
# List of objects.
color_plane0 = 1. * np.ones(3)
color_plane1 = 0. * np.ones(3)
scene = [
         add_sphere([.75, .1, 1.], .6, [0., 0., 1.], [.1,1.,.5]),
         add_sphere([-.75, .1, 2.25], .6, [.5, .223, .5], [1.,.1,.5]),
         add_sphere([-1, -.3, .6], .2, [1.,1.,1.], [0.,0.,1.]),
         add_sphere([-2.75, .1, 3.5], .6, [1., .572, .184], [1.,1.,.95]),
         add_plane([0., -.5, 0.], [0., 1., 0.], [.75,.5,.25]),
         add_sphere([0., 0., -1.6], .6, [0., 1., .25], [1.,.1,.1]),
         ]


# Light position and color.
#L = np.array([5., 5., -10.])
L = np.array([0., 1.3, -1.])
color_light = np.ones(3)

# Default light and material parameters.
ambient = 0. # .05
diffuse_c = 1.
specular_c = 1.
specular_k = 50
reflection = 1.

depth_max = 10  # Maximum number of light reflections.
reflection_threshold = .01 # Minimum total ray reflection
O = np.array([0., 0.35, -1.])  # Camera.
Q = np.array([0., 0., 0.])  # Camera pointing to.
img = np.zeros((h, w, 3))

r = float(w) / h
# Screen coordinates: x0, y0, x1, y1.
S = (-1., -1. / r + .25, 1., 1. / r + .25)

# Loop through all pixels.
#import threading
from multiprocessing import Process, Queue, Manager, Array, cpu_count

def processRay(name, wq, fd, ql):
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
                    traced = trace_ray(rayO, rayD)
                    if not traced:
                        break
                    obj, M, N, col_ray = traced
                    # Reflection: create a new ray.
                    rayO, rayD = M + N * .0001, normalize(rayD - 2 * np.dot(rayD, N) * N)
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

    manager = Manager()
    workQueue = manager.Queue(w+1)
    qLock = manager.Lock()
    threads = []
    finished_data = manager.Queue(w+1)
    for i, x in enumerate(np.linspace(S[0], S[2], w)):
        workQueue.put([i,x])

    #for n in range(int(cpu_count())):
    for n in range(2):
        thread = Process(target=processRay, args=("Process-" + str(n), workQueue, finished_data, qLock, ))
        thread.start()
        threads.append(thread)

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
        if new_data:
            #plt.imshow(img)
            pltimg.set_data(img)
            plt.title('{:.2%}'.format(complete_columns/w))
            plt.draw()
            pltpause(0.01)
    print("100%    ")
    print("Raytracing Finished")

    totaltime = time.time() - starttime
    print(hms_string(totaltime))
    #plt.imshow(img)
    pltimg.set_data(img)
    plt.title("100%")
    plt.draw()
    pltpause(0.01)

    for thread in threads:
        thread.join()

    plt.show()
    plt.close()
    plt.imsave("renders/" + str(w) + "x" + str(h) + '-RayTrace.png', img)
    
    
if __name__ == "__main__":
    run_main()
