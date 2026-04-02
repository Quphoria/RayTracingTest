import numpy as np
from stl import mesh

class loadStl:
    def __init__(self,mesh_filename):
        self.mesh_filename = "stls/" + mesh_filename
        self.mesh = mesh.Mesh.from_file(self.mesh_filename)

class load3mf:
    def __init__(self,mesh_filename):
        self.mesh_filename = "stls/" + mesh_filename
        self.mesh = trimesh.load(self.mesh_filename)
        
def run_main():
    tm = load3mf("cube.3mf")
    m = tm.mesh
    print(m.vertices)