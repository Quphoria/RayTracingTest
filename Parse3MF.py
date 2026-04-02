from zipfile import ZipFile
from lxml import etree, objectify
import numpy as np
from PIL import Image
from io import BytesIO
import math

# https://github.com/3MFConsortium/spec_core/blob/master/3MF%20Core%20Specification.md
# https://github.com/3MFConsortium/spec_materials/blob/master/3MF%20Materials%20Extension.md

unitdefs = {"micron":0.000001,"millimeter":0.001,"centimeter":0.01,"inch":0.0254,"foot":0.3048,"meter":1} #mm = 0.001

class FixedColor:
    def __init__(self, color, alpha):
        self.type = "FixedColor"
        self.color = color
        self.alpha = alpha
        self.carray = np.array(color)
        self.aarray = np.array([alpha])
    def update_barycentric(self, trianglecoords):
        pass
    def get_color(self, position):
        if position.ndim > 1:
            color = np.repeat(self.carray[:,np.newaxis], position.shape[1], axis=1)
            alpha = np.repeat(self.aarray, position.shape[1])
        else:
            color = self.carray
            alpha = self.aarray

        return [color, alpha]

class UVColor:
    def __init__(self, trianglecoords, colors, alpha):
        self.bc = barycentric(trianglecoords)
        self.colors = colors
        self.alpha = alpha
    def update_barycentric(self, trianglecoords):
        self.bc = barycentric(trianglecoords)
    def get_color(self, position):
        bcoords = self.bc.calc(position)
        if position.ndim > 1:
            color = np.zeros([3,position.shape[1]])
            alpha = np.zeros([position.shape[1]])
        else:
            color = np.zeros([3])
            alpha = 0
        for i in range(3):
            color += bcoords[i] * self.colors[i]
            alpha += bcoords[i] * self.alpha[i]
        return [color, alpha]

class Texture:
    def __init__(self, texture, trianglecoords, uvcoords):
        self.type = "Texture"
        self.texture = UVTexture(texture)
        self.bc = barycentric(trianglecoords)
        self.ucoords = uvcoords
    def update_barycentric(self, trianglecoords):
        self.bc = barycentric(trianglecoords)
    def get_color(self, position):
        bcoords = self.bc.calc(position)
        if position.ndim > 1:
            u = np.zeros([position.shape[1]])
            v = np.zeros([position.shape[1]])
        else:
            u = 0
            v = 0
        for i in range(3):
            u += bcoords[i] * self.ucoords[i][0]
            v += bcoords[i] * self.ucoords[i][1]
        return self.texture.get_color(u, v)

class barycentric:
    def __init__(self, trianglecoords):
        self.A = trianglecoords[0]
        B = trianglecoords[1]
        C = trianglecoords[2]
        self.v0 = B - self.A
        self.v1 = C - self.A
        self.d00 = np.dot(self.v0, self.v0)
        self.d01 = np.dot(self.v0, self.v1)
        self.d11 = np.dot(self.v1, self.v1)
        self.denom = self.d00 * self.d11 - self.d01 * self.d01;
    def calc(self, p): # u = a, v = b, w = c
        v2 = p.T - self.A
        d20 = np.dot(v2, self.v0)
        d21 = np.dot(v2, self.v1)
        v = (self.d11 * d20 - self.d01 * d21) / self.denom;
        w = (self.d00 * d21 - self.d01 * d20) / self.denom;
        u = 1. - v - w;
        return [u, v, w]

class UVTexture:
    def __init__(self, texture):
        [self.image, self.tileu, self.tilev, self.tfilter] = texture # Image = HxWxC
        # Tiling: wrap, mirror, clamp, or none
        # Scaling: auto, linear, nearest
    def _gcolor(self, u, v, rgblen):
        u = u * (self.image.shape[1] - 1)
        v = v * (self.image.shape[0] - 1)
        if self.tileu == "mirror":
            pass
        if self.tfilter == "nearest":
            u = np.around(u)
            if self.tileu == "clamp":
                u = np.clip(u,0,self.image.shape[1]-1)
            elif self.tileu == "wrap":
                u = np.remainder(u,self.image.shape[1])
            elif self.tileu == "mirror":
                u = np.remainder(np.absolute(u),self.image.shape[1])

            v = np.around(v)
            if self.tilev == "clamp":
                v = np.clip(v,0,self.image.shape[0]-1)
            elif self.tilev == "wrap":
                v = np.remainder(v,self.image.shape[0])
            elif self.tileu == "mirror":
                v = np.remainder(np.absolute(v),self.image.shape[0])

            u = u.astype(int)
            v = v.astype(int)

            if self.tileu == "none":
                color = np.where((u >= 0) & (u <= self.image.shape[1]-1), np.zeros([rgblen]), self.image[v,u])
            elif self.tilev == "none":
                color = np.where((v >= 0) & (v <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v,u])
            elif self.tileu == "none" and self.tilev == "none":
                color = np.where((u >= 0) & (u <= self.image.shape[1]-1) & (v >= 0) & (v <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v,u])
            else:
                color = self.image[v,u]
        else:
            u1 = np.floor(u)
            u2 = np.ceil(u)
            if self.tileu == "clamp":
                u1 = np.clip(u1,0,self.image.shape[1]-1)
                u2 = np.clip(u2,0,self.image.shape[1]-1)
            elif self.tileu == "wrap":
                u1 = np.remainder(u1,self.image.shape[1])
                u2 = np.remainder(u2,self.image.shape[1])
            elif self.tileu == "mirror":
                u1 = np.remainder(np.absolute(u1),self.image.shape[1])
                u2 = np.remainder(np.absolute(u2),self.image.shape[1])

            v1 = np.floor(v)
            v2 = np.ceil(v)
            if self.tilev == "clamp":
                v1 = np.clip(v1,0,self.image.shape[0]-1)
                v2 = np.clip(v2,0,self.image.shape[0]-1)
            elif self.tilev == "wrap":
                v1 = np.remainder(v1,self.image.shape[0])
                v2 = np.remainder(v2,self.image.shape[0])
            elif self.tileu == "mirror":
                v1 = np.remainder(np.absolute(v1),self.image.shape[0])
                v2 = np.remainder(np.absolute(v2),self.image.shape[0])

            u1 = u1.astype(int)
            u2 = u2.astype(int)
            v1 = v1.astype(int)
            v2 = v2.astype(int)

            if self.tileu == "none":
                sumcolor =  np.where((u1 >= 0) & (u1 <= self.image.shape[1]-1), np.zeros([rgblen]), self.image[v1,u1] + self.image[v2,u1])
                sumcolor += np.where((u2 >= 0) & (u2 <= self.image.shape[1]-1), np.zeros([rgblen]), self.image[v1,u2] + self.image[v2,u2])
            elif self.tilev == "none":
                sumcolor =  np.where((v1 >= 0) & (v1 <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v1,u1] + self.image[v1,u2])
                sumcolor += np.where((v2 >= 0) & (v2 <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v2,u1] + self.image[v2,u2])
            elif self.tileu == "none" and self.tilev == "none":
                sumcolor =  np.where((u1 >= 0) & (u1 <= self.image.shape[1]-1) & (v1 >= 0) & (v1 <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v1,u1])
                sumcolor += np.where((u1 >= 0) & (u1 <= self.image.shape[1]-1) & (v2 >= 0) & (v2 <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v2,u1])
                sumcolor += np.where((u2 >= 0) & (u2 <= self.image.shape[1]-1) & (v1 >= 0) & (v1 <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v1,u2])
                sumcolor += np.where((u2 >= 0) & (u2 <= self.image.shape[1]-1) & (v2 >= 0) & (v2 <= self.image.shape[0]-1), np.zeros([rgblen]), self.image[v2,u2])
            else:
                sumcolor = self.image[v1,u1] + self.image[v1,u2] + self.image[v2,u1] + self.image[v2,u2]
            color = sumcolor * 0.25
        return color.T

    def get_color(self, u, v):
        if self.image.shape[2] == 4: #RGBA image
            color = self._gcolor(u,v,4)
            alpha = color[3]
            return [color[0:3], alpha]
        else: #RGB image
            color = self._gcolor(u,v,3)
            return [color, 1.]
        

class MixedTexture:
    def __init__(self, trianglecoords, blendmethod, multis):
        self.type = "MixedTexture"
        self.multis = multis
        bm = blendmethod.split(" ")
        bm.insert(0, "")
        extra = len(multis) - len(bm)
        for i in range(extra):
            bm.append("mix")
        self.bm = bm
    def update_barycentric(self, trianglecoords):
        for multi in self.multis:
            multi.update_barycentric(trianglecoords)
    def get_color(self, position):
        if position.ndim > 1:
            color = np.zeros([3,position.shape[1]])
            alpha = np.zeros([position.shape[1]])
        else:
            color = np.zeros([3])
            alpha = 1.
        for i in range(len(self.multis)):
            multi = self.multis[i]
            [newcolor, newalpha] = multi.get_color(position)
            if self.bm[i] == "mix":
                negalpha = (newalpha - 1)
                color = (newcolor * newalpha - color * negalpha)
                alpha = (newalpha - alpha * negalpha)
            elif self.bm[i] == "multiply":
                color = newcolor * color
                alpha = newalpha * alpha
            elif self.bm[i] == "":
                color = newcolor * newalpha
                alpha = newalpha
        return color, 1.

class parse3mf:
    def __init__(self, mesh_filename):
        self.mesh_filename = "stls/3mf/" + mesh_filename
        # Open the zip file
        self.zip = ZipFile(self.mesh_filename, 'r')
        zipstructure = self.zip.namelist()
        xmlfile = self.zip.read([i for i in zipstructure if i.startswith('3D/') and i.endswith(".model")][0])
        # Parse the file
        xmlroot = etree.fromstring(xmlfile)
        self.xmltree = etree.ElementTree(xmlroot)
        self.strip_ns_prefix()
        etree.cleanup_namespaces(self.xmltree)
        xmlroot = self.xmltree.getroot()
        # Get the units
        unit = xmlroot.attrib["unit"]
        assert unit in unitdefs.keys(), "Invalid 3mf file, Unknown Unit: " + unit
        self.scale = unitdefs[unit]
        # Process resources
        resource = xmlroot.find("resources")
        assert not resource is None, "Invalid 3mf file"
        self.colors = {}
        self.alpha = {}
        # Process basematerials
        basematerials = resource.find("basematerials")
        if basematerials != None:
            id = basematerials.attrib["id"]
            i = 0
            for base in basematerials.findall("base"):
                [color, alpha] = self.srgb_to_rgba(base.attrib["displaycolor"])
                self.colors[str([id,str(i)])] = color
                self.alpha[str([id,str(i)])] = alpha
                i += 1
        # Process colorgroups
        colorgroups = resource.findall("colorgroup")
        for colorgroup in colorgroups:
            colorelements = colorgroup.findall("color")
            id = colorgroup.attrib["id"]
            i = 0
            for colorelement in colorelements:
                [color, alpha] = self.srgb_to_rgba(colorelement.attrib["color"])
                self.colors[str([id,str(i)])] = color
                self.alpha[str([id,str(i)])] = alpha
                i += 1
        # Process textures
        self.textures = {}
        self.texturegroups = {}
        self.multiproperties = {}
        self.blendmethods = {}
        # Process texture2d
        texture2ds = resource.findall("texture2d")
        for texture2d in texture2ds:
            t2dattr = texture2d.attrib
            image = self.parse_image(t2dattr["path"])
            tileu = "wrap"
            tilev = "wrap"
            tfilter = "auto"
            if "tilestyleu" in t2dattr:
                tileu = t2dattr["tilestyleu"] # Tiling: wrap, mirror, clamp, or none
            if "tilestylev" in t2dattr:
                tilev = t2dattr["tilestylev"]
            if "filter" in t2dattr:
                tfilter = t2dattr["filter"] # Scaling: auto, linear, nearest
            self.textures[t2dattr["id"]] = [image, tileu, tilev, tfilter]
        # Process texture2dgroups
        texture2dgroups = resource.findall("texture2dgroup")
        for texturegroup in texture2dgroups:
            t2dattr = texturegroup.attrib
            id = t2dattr["id"]
            texture = self.textures[t2dattr["texid"]]
            tex2coords = texturegroup.getchildren()
            coords = []
            for tex2coord in tex2coords:
                coords.append([float(tex2coord.attrib["u"]), float(tex2coord.attrib["v"])])
            self.texturegroups[t2dattr["id"]] = [texture, coords]
        # Process multiproperties
        multiproperties = resource.findall("multiproperties")
        for multiproperty in multiproperties:
            mpattr = multiproperty.attrib
            id = mpattr["id"]
            property_ids = mpattr["pids"].split(" ")
            self.blendmethods[id] = "mix"
            if "blendmethods" in mpattr:
                self.blendmethods[id] = mpattr["blendmethods"]
            multiobjs = multiproperty.getchildren()
            multid = 0
            for multi in multiobjs:
                multis = multi.attrib["pindices"].split(" ")
                pindexes = []
                for i in range(len(property_ids)):
                    pindexes.append(str([property_ids[i], multis[i]]))
                self.multiproperties[str([id, str(multid)])] = pindexes
                multid += 1
        # Process objects
        self.objects = {}
        Mobjects = resource.findall("object")
        assert len(Mobjects) > 0, "Invalid 3mf file"
        for Mobject in Mobjects:
            self.objects[str(Mobject.attrib["id"])] = Mobject
        # Process build
        self.vertices = np.empty([0,3,3])
        self.normals = np.empty([0,3])
        self.styles = []
        build = xmlroot.find("build")
        assert not build is None, "Invalid 3mf file"
        builditems = build.getchildren()
        for item in builditems:
            itemid = item.attrib["objectid"]
            if 'transform' in item.attrib:
                itemtransform = item.attrib["transform"].split(" ")
                itransform = np.array([itemtransform[0:3] + [0], itemtransform[3:6] + [0], itemtransform[6:9] + [0], itemtransform[9:12] + [1]]).astype(np.float)
                [_vertices,_normals,_styles] = self.parse_object(itemid,itransform=itransform) # -itransform ?
                self.vertices = np.vstack((self.vertices, _vertices * self.scale))
                self.normals = np.vstack((self.normals, _normals))
                self.styles += _styles
            else:
                [_vertices,_normals,_styles] = self.parse_object(itemid)
                self.vertices = np.vstack((self.vertices, _vertices * self.scale))
                self.normals = np.vstack((self.normals, _normals))
                self.styles += _styles
        # Close the zip file
        self.zip.close()

    def strip_ns_prefix(self):
        tree = self.xmltree
        #xpath query for selecting all element nodes in namespace
        query = "descendant-or-self::*[namespace-uri()!='']"
        #for each element returned by the above xpath query...
        for element in tree.xpath(query):
            #replace element name with its local name
            element.tag = etree.QName(element).localname
        self.xmltree = tree

    def parse_image(self, path):
        assert path[1:] in self.zip.namelist(), "Invalid 3mf file"
        imfile = self.zip.read(path[1:])
        dataEnc = BytesIO(imfile)
        img = Image.open(dataEnc, 'r').transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM)
        return np.array(img) / 255


    def srgb_to_rgba(self, srgb):
        r = int(srgb[1:3], 16)
        g = int(srgb[3:5], 16)
        b = int(srgb[5:7], 16)
        a = int(srgb[7:9], 16)
        return [[r/255,g/255,b/255],a/255]

    def transform_perspective(self, matrix, pmatrix):
        ones = np.ones([pmatrix.shape[1]])
        pmatrix = np.vstack([pmatrix, ones]).T
        resultmatrix = pmatrix.dot(matrix).T
        resultmatrix /= resultmatrix[3]
        return np.array([resultmatrix[0],resultmatrix[1],resultmatrix[2]])

    def parse_object(self,objectid,itransform=None,basepid=None,basepindex=None):
        obj = self.objects[objectid]
        components = obj.find("components")
        mesh = obj.find("mesh")
        assert not (components is None and mesh is None), "Invalid 3mf file"
        vertices = np.empty([0,3,3])
        normals = np.empty([0,3])
        styles = []
        if "pid" in obj.attrib:
            basepid = obj.attrib["pid"]
        if "pindex" in obj.attrib:
            basepindex = obj.attrib["pindex"]
        # Choose whether obj is components or a mesh
        if not components is None:
            # Parse Components
            component_list = components.findall("component")
            for component in component_list:
                itemid = component.attrib["objectid"]
                if 'transform' in component.attrib:
                    comptransform = component.attrib["transform"].split(" ")
                    ctransform = np.array([comptransform[0:3] + [0], comptransform[3:6] + [0], comptransform[6:9] + [0], comptransform[9:12] + [1]]).astype(np.float)
                    if not itransform is None:
                        [_vertices,_normals,_styles] = self.parse_object(itemid, itransform=itransform*ctransform, basepid=basepid, basepindex=basepindex)
                    else:
                        [_vertices,_normals,_styles] = self.parse_object(itemid, itransform=ctransform, basepid=basepid, basepindex=basepindex)
                else:
                    if not itransform is None:
                        [_vertices,_normals,_styles] = self.parse_object(itemid, itransform=itransform, basepid=basepid, basepindex=basepindex)
                    else:
                        [_vertices,_normals,_styles] = self.parse_object(itemid, basepid=basepid, basepindex=basepindex)
                vertices = np.vstack((vertices, _vertices))
                normals = np.vstack((normals, _normals))
                styles += _styles
        else:
            # Parse Mesh
            # Parse Vertices
            all_vertices = []
            verticesobj = mesh.find("vertices")
            assert not verticesobj is None, "Invalid 3mf file"
            for vertex in verticesobj:
                vertexarr = vertex.attrib
                assert "x" in vertexarr and "y" in vertexarr and "z" in vertexarr, "Invalid 3mf file"
                all_vertices.append([float(vertexarr["x"]),float(vertexarr["y"]),float(vertexarr["z"])])
            all_vertices = np.array(all_vertices)
            if not itransform is None:
                all_vertices = self.transform_perspective(itransform,all_vertices.T).T
            # Parse Triangles
            trianglesobj = mesh.find("triangles")
            assert not trianglesobj is None, "Invalid 3mf file"
            for triangle in trianglesobj.getchildren():
                tarray = np.zeros([1,3,3])
                trianglearr = triangle.attrib
                assert "v1" in trianglearr and "v2" in trianglearr and "v3" in trianglearr, "Invalid 3mf file"
                v1 = all_vertices[int(trianglearr["v1"])]
                v2 = all_vertices[int(trianglearr["v2"])]
                v3 = all_vertices[int(trianglearr["v3"])]
                normal = np.cross(v2-v1, v3-v1)
                tarray[0,0] = v1
                tarray[0,1] = v2
                tarray[0,2] = v3
                vertices = np.vstack((vertices, tarray))
                normals = np.vstack((normals, np.array([normal])))
                _pid = basepid
                _pindex = basepindex
                if "pid" in trianglearr:
                    _pid = trianglearr["pid"]
                if "p1" in trianglearr:
                    _pindex = trianglearr["p1"]
                _pindex2 = _pindex
                _pindex3 = _pindex
                if "p2" in trianglearr:
                    _pindex2 = trianglearr["p2"]
                if "p3" in trianglearr:
                    _pindex3 = trianglearr["p3"]
                if _pindex == _pindex2 and _pindex == _pindex3 and str([_pid,_pindex]) in self.colors:
                    styles.append(FixedColor(self.colors[str([_pid,_pindex])], self.alpha[str([_pid,_pindex])]))
                else:
                    is_multi = str([_pid,_pindex]) in self.multiproperties and str([_pid,_pindex2]) in self.multiproperties and str([_pid,_pindex3]) in self.multiproperties
                    assert _pid in self.texturegroups or is_multi, "Invalid 3mf file"
                    if _pid in self.texturegroups:
                        [texture, coords] = self.texturegroups[_pid]
                        coords = np.array(coords)
                        styles.append(Texture(texture,tarray[0],coords[[int(_pindex), int(_pindex2), int(_pindex3)]]))
                    else:
                        bm = self.blendmethods[_pid]
                        m1 = self.multiproperties[str([_pid,_pindex])]
                        m2 = self.multiproperties[str([_pid,_pindex2])]
                        m3 = self.multiproperties[str([_pid,_pindex3])]
                        colormethod = self.parse_multi([v1,v2,v3],[m1,m2,m3])
                        styles.append(MixedTexture(tarray[0], bm, colormethod))
        return [vertices,normals,styles]
    def parse_multi(self, tcoords, methods):
        [m1,m2,m3] = methods
        colormethods = []
        for i in range(len(m1)):
            if m1[i] in self.colors:
                if m1[i] == m2[i] and m2[i] == m3[i]:
                    colormethods.append(FixedColor(self.colors[m1[i]], self.alpha[m1[i]]))
                else:
                    colormethods.append(UVColor(tcoords,[self.colors[m1[i]],self.colors[m2[i]],self.colors[m3[i]]],[self.alpha[m1[i]],self.alpha[m2[i]],self.alpha[m3[i]]]))
            elif m1[i].split("'")[1] in self.texturegroups:
                [texture, coords] = self.texturegroups[m1[i].split("'")[1]]
                coords = np.array(coords)
                uv1 = m1[i].split("'")[3]
                uv2 = m2[i].split("'")[3]
                uv3 = m3[i].split("'")[3]
                colormethods.append(Texture(texture,tcoords,coords[[int(uv1), int(uv2), int(uv3)]]))
            elif m1[i] in self.multiproperties:
                bm = self.blendmethods[m1[i].split("'")[1]]
                _m1 = self.multiproperties[m1[i]]
                _m2 = self.multiproperties[m2[i]]
                _m3 = self.multiproperties[m3[i]]
                colormethod = self.parse_multi(tcoords,[_m1,_m2,_m3])
                colormethods.append(MixedTexture(tarray[0], bm, colormethod))
            else:
                assert False, "Invalid 3mf file"
        return colormethods             

def run_main():
    p = parse3mf("cubetex2.3mf")