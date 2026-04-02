import numpy as np
from stl import mesh

class loadStl:
    def __init__(self,mesh_filename):
        self.mesh_filename = "stls/" + mesh_filename
        self.mesh = mesh.Mesh.from_file(self.mesh_filename)