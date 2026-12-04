#!/usr/bin/env python3
"""
prep_assets.py  -  turns the raw Sketchfab GLBs into raylib-friendly ones.

Why this exists (raylib's glTF loader is deliberately simple):
  * it ignores KHR_materials_pbrSpecularGlossiness  -> the character would be untextured
  * it ignores KHR_texture_transform                -> the pen body texture would be offset
  * meshes use 16-bit indices                       -> every mesh must stay < 65536 vertices
  * it doesn't sort transparency                    -> handled in main.cpp, not here
  * node transforms / skins are a common source of "why is it sideways / tiny"

So this script BAKES everything down to plain world-space, un-skinned meshes with a
single base-colour texture per material:

  peter  : keep LOD0 only (the file ships 3 overlapping LODs), bake a relaxed
           arms-down pose from the skeleton (the original is a T-pose), drop skin
  cart   : drop the 460k-vertex heating coil that is hidden inside the metal,
           bake the texture offset into the UVs
  whiskey / nicvape : flatten transforms

Usage:  python3 tools/prep_assets.py  <folder-with-original-glbs>  <output-assets-folder>
Needs:  numpy   (pip install numpy)
"""
import json, struct, sys, os
import numpy as np

# ----------------------------------------------------------------------------- glb io
def read_glb(path):
    d = open(path, "rb").read()
    jlen, _ = struct.unpack("<I4s", d[12:20])
    j = json.loads(d[20:20 + jlen])
    off = 20 + jlen
    blen, _ = struct.unpack("<I4s", d[off:off + 8])
    return j, d[off + 8: off + 8 + blen]


NP_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_accessor(j, b, idx):
    a = j["accessors"][idx]
    bv = j["bufferViews"][a["bufferView"]]
    dt = np.dtype(NP_TYPES[a["componentType"]])
    n = NCOMP[a["type"]]
    base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * n
    raw = np.frombuffer(b, dtype=np.uint8)
    rows = base + np.arange(a["count"])[:, None] * stride + np.arange(dt.itemsize * n)[None, :]
    out = raw[rows].copy().view(dt).reshape(a["count"], n)
    if a.get("normalized"):
        out = out.astype(np.float32) / np.iinfo(dt).max
    return out


def image_bytes(j, b, img_idx):
    im = j["images"][img_idx]
    bv = j["bufferViews"][im["bufferView"]]
    o = bv.get("byteOffset", 0)
    return b[o:o + bv["byteLength"]], im.get("mimeType", "image/png")


class GlbWriter:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.accs, self.images, self.textures = [], [], [], []
        self.materials, self.meshes, self.nodes = [], [], []

    def _view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.bin += data
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, atype, target, with_minmax=False):
        v = self._view(arr.tobytes(), target)
        a = {"bufferView": v, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if with_minmax:
            a["min"] = arr.min(axis=0).astype(float).tolist()
            a["max"] = arr.max(axis=0).astype(float).tolist()
        self.accs.append(a)
        return len(self.accs) - 1

    def texture(self, data, mime):
        v = self._view(data)
        self.images.append({"bufferView": v, "mimeType": mime})
        self.textures.append({"source": len(self.images) - 1})
        return len(self.textures) - 1

    def save(self, path):
        j = {"asset": {"version": "2.0", "generator": "prep_assets.py"},
             "scene": 0, "scenes": [{"nodes": list(range(len(self.nodes)))}],
             "nodes": self.nodes, "meshes": self.meshes, "materials": self.materials,
             "accessors": self.accs, "bufferViews": self.views,
             "buffers": [{"byteLength": len(self.bin)}]}
        if self.textures:
            j["textures"], j["images"] = self.textures, self.images
        js = json.dumps(j, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        bn = bytes(self.bin) + b"\0" * ((4 - len(self.bin) % 4) % 4)
        total = 12 + 8 + len(js) + 8 + len(bn)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js)
            f.write(struct.pack("<I4s", len(bn), b"BIN\0") + bn)


# ----------------------------------------------------------------------------- math
def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    T = np.eye(4); T[:3, 3] = n.get("translation", [0, 0, 0])
    R = np.eye(4); R[:3, :3] = quat_to_mat(n.get("rotation", [0, 0, 0, 1]))
    S = np.diag(list(n.get("scale", [1, 1, 1])) + [1.0])
    return T @ R @ S


def world_matrices(j):
    nodes = j["nodes"]
    W = [None] * len(nodes)
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    def get(i):
        if W[i] is None:
            W[i] = (get(parent[i]) if i in parent else np.eye(4)) @ local_matrix(nodes[i])
        return W[i]
    for i in range(len(nodes)):
        get(i)
    return W, parent


def rot_about(pivot, axis, deg):
    """4x4 rotation of `deg` degrees about a world axis through `pivot`."""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    if axis == "x": R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == "y": R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    else: R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    M = np.eye(4); M[:3, :3] = R
    T1 = np.eye(4); T1[:3, 3] = pivot
    T2 = np.eye(4); T2[:3, 3] = -np.asarray(pivot)
    return T1 @ M @ T2


# ----------------------------------------------------------------------------- converter
def convert(src, dst, keep_mesh=None, drop_name_contains=(), pose_fn=None, label="", brighten=None):
    j, b = read_glb(src)
    W, parent = world_matrices(j)
    out = GlbWriter()

    # ---- materials -> (colour factor, texture index in out, uv offset)
    mat_cache = {}
    tex_cache = {}

    def get_material(mi):
        if mi in mat_cache:
            return mat_cache[mi]
        m = j["materials"][mi]
        pbr = m.get("pbrMetallicRoughness", {})
        sg = m.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
        factor = list(pbr.get("baseColorFactor") or sg.get("diffuseFactor") or [1, 1, 1, 1])
        if brighten and m.get("name") in brighten:       # raylib has no env-reflections, so dark "metal" reads as black
            factor[:3] = [min(1.0, c * brighten[m["name"]]) for c in factor[:3]]
        tinfo = pbr.get("baseColorTexture") or sg.get("diffuseTexture")
        tex_out, uvoff = None, (0.0, 0.0)
        if tinfo is not None:
            ti = tinfo["index"]
            if ti not in tex_cache:
                data, mime = image_bytes(j, b, j["textures"][ti]["source"])
                tex_cache[ti] = out.texture(data, mime)
            tex_out = tex_cache[ti]
            tt = tinfo.get("extensions", {}).get("KHR_texture_transform")
            if tt:
                if abs(tt.get("rotation", 0)) > 1e-6 or tt.get("scale", [1, 1]) != [1, 1]:
                    print(f"  [warn] {m.get('name')}: texture rotation/scale not baked (only offset)")
                uvoff = tuple(tt.get("offset", [0, 0]))
        new = {"name": m.get("name", f"mat{mi}"),
               "pbrMetallicRoughness": {"baseColorFactor": factor, "metallicFactor": 0.0, "roughnessFactor": 0.7},
               "doubleSided": True}
        if tex_out is not None:
            new["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_out}
        if m.get("alphaMode") in ("BLEND", "MASK") and (factor[3] < 0.999):
            new["alphaMode"] = "BLEND"
        out.materials.append(new)
        mat_cache[mi] = (len(out.materials) - 1, uvoff)
        return mat_cache[mi]

    # ---- optional skinning bake
    skin_mats = None
    if pose_fn is not None and j.get("skins"):
        skin = j["skins"][0]
        ibm = read_accessor(j, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)  # col-major -> 4x4
        joints = skin["joints"]
        # use the true BIND pose (inverse of the inverse-bind matrices): the node "rest" transforms in
        # Sketchfab exports can differ from it by a few mm, which would nudge the whole mesh
        rest = {n: np.linalg.inv(ibm[k]) for k, n in enumerate(joints)}
        posed = pose_fn(j, W, parent, joints, rest)
        skin_mats = np.array([posed[n] @ ibm[k] for k, n in enumerate(joints)])

    for ni, n in enumerate(j["nodes"]):
        if "mesh" not in n:
            continue
        mesh = j["meshes"][n["mesh"]]
        if keep_mesh is not None and n["mesh"] not in keep_mesh:
            continue
        if any(s in mesh.get("name", "") for s in drop_name_contains):
            continue
        for p in mesh["primitives"]:
            P = read_accessor(j, b, p["attributes"]["POSITION"]).astype(np.float64)
            N = read_accessor(j, b, p["attributes"]["NORMAL"]).astype(np.float64) if "NORMAL" in p["attributes"] else None
            UV = read_accessor(j, b, p["attributes"]["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in p["attributes"] else np.zeros((len(P), 2))
            idx = read_accessor(j, b, p["indices"]).reshape(-1).astype(np.uint32) if "indices" in p else np.arange(len(P), dtype=np.uint32)

            if skin_mats is not None and "JOINTS_0" in p["attributes"]:
                J = read_accessor(j, b, p["attributes"]["JOINTS_0"]).astype(int)
                Wt = read_accessor(j, b, p["attributes"]["WEIGHTS_0"]).astype(np.float64)
                Ph = np.c_[P, np.ones(len(P))]
                Pn = np.zeros_like(P); Nn = np.zeros_like(P)
                for k in range(4):
                    M = skin_mats[J[:, k]]                       # (n,4,4)
                    Pn += Wt[:, k:k + 1] * np.einsum("nij,nj->ni", M, Ph)[:, :3]
                    if N is not None:
                        Nn += Wt[:, k:k + 1] * np.einsum("nij,nj->ni", M[:, :3, :3], N)
                P, N = Pn, (Nn if N is not None else None)
            else:
                M = W[ni]
                P = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
                if N is not None:
                    N = N @ np.linalg.inv(M[:3, :3])             # == (M^-T n)^T, handles non-uniform scale
            if N is None:                                        # flat-ish fallback normals
                N = np.zeros_like(P)
                tri = idx.reshape(-1, 3)
                fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
                for k in range(3):
                    np.add.at(N, tri[:, k], fn)
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

            mat_idx, uvoff = get_material(p["material"]) if p.get("material") is not None else (None, (0, 0))
            UV = UV + np.array(uvoff)

            ia = out.accessor(P.astype(np.float32), 5126, "VEC3", 34962, True)
            na = out.accessor(N.astype(np.float32), 5126, "VEC3", 34962)
            ua = out.accessor(UV.astype(np.float32), 5126, "VEC2", 34962)
            if len(P) > 65535:
                raise SystemExit(f"mesh {mesh.get('name')} has {len(P)} verts (>65535); raylib can't draw it")
            ib = out.accessor(idx.astype(np.uint16), 5123, "SCALAR", 34963)
            prim = {"attributes": {"POSITION": ia, "NORMAL": na, "TEXCOORD_0": ua}, "indices": ib}
            if mat_idx is not None:
                prim["material"] = mat_idx
            out.meshes.append({"name": mesh.get("name", "mesh"), "primitives": [prim]})
            out.nodes.append({"name": mesh.get("name", "mesh"), "mesh": len(out.meshes) - 1})

    out.save(dst)
    allp = np.vstack([np.array(a["min"]) for a in out.accs if a["type"] == "VEC3" and "min" in a] +
                     [np.array(a["max"]) for a in out.accs if a["type"] == "VEC3" and "max" in a])
    size = allp.max(0) - allp.min(0)
    print(f"  -> {dst}  {os.path.getsize(dst) / 1e6:.2f} MB, {len(out.meshes)} meshes, size {np.round(size, 3).tolist()}")


# ----------------------------------------------------------------------------- Peter's pose
def relaxed_pose(j, W, parent, joints, rest):
    """Arms down with a little elbow bend. Everything is a world-space rotation about the joint's rest position."""
    names = {n: j["nodes"][n].get("name", "") for n in joints}
    find = lambda s: next(n for n in joints if s in names[n])
    children = lambda n: j["nodes"][n].get("children", [])

    def subtree(n):
        s = [n]
        for c in children(n):
            s += subtree(c)
        return s

    posed = {n: rest[n].copy() for n in joints}
    for side, sign in (("Left", -1), ("Right", +1)):
        arm, fore = find(f"{side}Arm_"), find(f"{side}ForeArm_")
        arm_p, fore_p = rest[arm][:3, 3], rest[fore][:3, 3]
        # sign: left arm sits on +X (facing +Z) so it rotates -Z to swing down; right arm mirrors
        D_fore = rot_about(fore_p, "y", sign * 38.0)             # elbow bends forward (+Z)
        D_arm = rot_about(arm_p, "z", sign * 76.0)               # arm swings down
        fore_set = set(subtree(fore))
        for n in subtree(arm):
            if n in posed:
                posed[n] = D_arm @ (D_fore @ rest[n] if n in fore_set else rest[n])
    return posed


# ----------------------------------------------------------------------------- main
def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    P = lambda f: os.path.join(src, f)
    D = lambda f: os.path.join(dst, f)

    print("peter");   convert(P("peter_-_lod_man_character.glb"), D("peter.glb"), keep_mesh=set(range(0, 7)), pose_fn=relaxed_pose, label="peter")
    print("cart");    convert(P("vape_pen.glb"), D("cart.glb"), drop_name_contains=("Flame",), brighten={"Metal": 2.2, "Material_499": 2.0, "Mesh": 1.5})
    print("whiskey"); convert(P("jack_daniels_-_whiskey_alcohol_-_by_smakologg.glb"), D("whiskey.glb"))
    print("nicvape"); convert(P("elf_bar_lost_mary_vape.glb"), D("nicvape.glb"))


if __name__ == "__main__":
    main()
