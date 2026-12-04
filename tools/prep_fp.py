#!/usr/bin/env python3
"""
prep_fp.py - builds Peter's FIRST-PERSON body.

Output (in <assets>):
  peter_fp.glb       torso + arms (head removed, so the camera can sit where his eyes are), REST pose
  peter_fp_keys.bin  vertex positions+normals for every key pose; the game blends between them

Key poses (right arm follows the item you hold; left arm relaxed):
  0 REST                       arms down (nothing equipped)
  1+2*i  HOLD of item i        2+2*i  USE of item i (item at the lips)       i = 0 cart, 1 whiskey, 2 nic vape

Arm poses are solved with 2-bone IK so the HAND actually lands on the item.

Usage: python3 tools/prep_fp.py <originals-folder> <assets-folder>
"""
import sys, os, struct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep_assets as pa

EYE = np.array([0.0, 168.0, 14.0])      # camera position in Peter's space (cm); +Z = forward, +X = his left

# camera-space item poses (metres, degrees) - MUST match the Item table in main.cpp
ITEMS = [  # name, len, holdPos, holdAx, holdAz, usePos, useAx, useAz, gripFrac
    ("cart",    0.16, (0.19, -0.16, -0.34), -12, 14, (0.02, -0.11, -0.24), 78, 0, 0.22),
    ("whiskey", 0.30, (0.25, -0.22, -0.42),  -8, 12, (0.04, -0.06, -0.34), 118, 0, 0.12),
    ("nicvape", 0.13, (0.20, -0.17, -0.32), -10, 12, (0.02, -0.12, -0.22), 72, 0, 0.10),
]
LEFT_TARGET = np.array([17.0, 146.0, 42.0])        # relaxed left hand, low-left of the view
REST_R = np.array([-24.0, 118.0, 14.0]); REST_L = np.array([24.0, 118.0, 14.0])


def cam_to_char(p):                      # camera space (m) -> Peter space (cm)
    return np.array([-p[0] * 100.0, EYE[1] + p[1] * 100.0, EYE[2] - p[2] * 100.0])


def item_axis_cam(ax, az):
    ax, az = np.radians(ax), np.radians(az)
    return np.array([-np.sin(az), np.cos(az) * np.cos(ax), np.cos(az) * np.sin(ax)])   # Rx(ax) * Rz(az) * (0,1,0)


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(np.dot(a, b))
    if s < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3) + 2 * np.outer(a, a)
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pivot_rot(pivot, R):
    M = np.eye(4); M[:3, :3] = R
    T1 = np.eye(4); T1[:3, 3] = pivot
    T2 = np.eye(4); T2[:3, 3] = -pivot
    return T1 @ M @ T2


def two_bone(S, T, L1, L2, pole):
    d = np.linalg.norm(T - S); d = min(d, (L1 + L2) * 0.995)
    dirv = (T - S) / np.linalg.norm(T - S)
    a = (L1 * L1 - L2 * L2 + d * d) / (2 * d)
    h = np.sqrt(max(L1 * L1 - a * a, 0.0))
    perp = pole - dirv * np.dot(pole, dirv); perp /= np.linalg.norm(perp)
    E = S + dirv * a + perp * h
    W = S + dirv * d
    return E, W


def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]
    j, b = pa.read_glb(os.path.join(src, "peter_-_lod_man_character.glb"))
    skin = j["skins"][0]; joints = skin["joints"]
    ibm = pa.read_accessor(j, b, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    rest = {n: np.linalg.inv(ibm[k]) for k, n in enumerate(joints)}
    names = {n: j["nodes"][n].get("name", "") for n in joints}
    find = lambda s: next(n for n in joints if s in names[n])
    kids = lambda n: j["nodes"][n].get("children", [])
    def subtree(n):
        out = [n]
        for c in kids(n): out += subtree(c)
        return out

    arms = {}
    for side in ("Left", "Right"):
        a, f, h = find(f"{side}Arm_"), find(f"{side}ForeArm_"), find(f"{side}Hand_")
        S, E, W = rest[a][:3, 3], rest[f][:3, 3], rest[h][:3, 3]
        arms[side] = dict(arm=a, fore=f, S=S, E=E, W=W, L1=np.linalg.norm(E - S), L2=np.linalg.norm(W - E),
                          sub_arm=set(subtree(a)), sub_fore=set(subtree(f)))
        print(side, "arm lengths", round(arms[side]["L1"], 1), round(arms[side]["L2"], 1), "shoulder", np.round(S, 1))

    def arm_delta(side, wrist_target, pole):
        A = arms[side]
        E, W = two_bone(A["S"], wrist_target, A["L1"], A["L2"], pole)
        u = (E - A["S"]) / A["L1"]; f = (W - E) / np.linalg.norm(W - E)
        R_arm = rot_between(A["E"] - A["S"], u)
        D_arm = pivot_rot(A["S"], R_arm)
        f_pre = R_arm.T @ f
        D_fore = pivot_rot(A["E"], rot_between(A["W"] - A["E"], f_pre))
        return D_arm, D_fore, W

    FINGERS = {"Index": (62, 72, 50), "Middle": (68, 78, 52), "Ring": (72, 80, 55), "Pinky": (75, 80, 55), "Thumb": (18, 28, 22)}

    def make_pose(right_wrist, left_wrist, curl=1.0):
        posed = {n: rest[n].copy() for n in joints}
        for side, tgt, pole in (("Right", right_wrist, np.array([-0.35, -1.0, -0.25])),
                                ("Left", left_wrist, np.array([0.35, -1.0, -0.25]))):
            D_arm, D_fore, _ = arm_delta(side, tgt, pole)
            A = arms[side]
            sign = 1.0 if side == "Right" else -1.0          # right hand points -X: +Z rotation curls it down/palm-ward
            # per-joint "extra" rotation (finger curls), nested proximal -> distal
            extra = {n: np.eye(4) for n in joints}
            for fname, angs in FINGERS.items():
                chain = [find(f"{side}Hand{fname}{i}_") for i in (1, 2, 3)]
                Ds = [pivot_rot(rest[jn][:3, 3], rot_z(sign * np.radians(ang) * curl)) for jn, ang in zip(chain, angs)]
                for k, jn in enumerate(chain):          # joint k and everything below it gets D0..Dk (proximal first)
                    M = np.eye(4)
                    for q in range(k + 1):
                        M = M @ Ds[q]
                    below = set(subtree(chain[k + 1])) if k < 2 else set()
                    for n in subtree(jn):
                        if n not in below:
                            extra[n] = M
            for n in A["sub_arm"]:
                base = rest[n]
                e = extra[n]
                posed[n] = D_arm @ ((D_fore @ e @ base) if n in A["sub_fore"] else base)
        return posed

    def fist_center(posed, side):
        pts = [posed[find(f"{side}HandMiddle{i}_")][:3, 3] for i in (1, 2, 3)] + [posed[find(f"{side}HandIndex2_")][:3, 3]]
        return np.mean(pts, axis=0)

    def wrist_for_grip(grip):
        """move the wrist until the curled FIST (not the wrist) sits on the grip point"""
        w = grip - np.array([0, 0, 0.0])
        for _ in range(6):
            fc = fist_center(make_pose(w, LEFT_TARGET), "Right")
            w = w + (grip - fc)
        return w

    # ------------------------------------------------------------------ key poses
    keys = [("REST", make_pose(REST_R, REST_L))]
    grips = {}
    for (name, ln, hp, hax, haz, up, uax, uaz, gf) in ITEMS:
        for tag, pos, ax, az in (("HOLD", hp, hax, haz), ("USE", up, uax, uaz)):
            center = np.array(pos); axis = item_axis_cam(ax, az)
            grip_cam = center - axis * (gf * ln)
            grip = cam_to_char(grip_cam)
            grips[(name, tag)] = grip
            keys.append((f"{name}_{tag}", make_pose(wrist_for_grip(grip), LEFT_TARGET)))
    print("keys:", [k[0] for k in keys])

    # ------------------------------------------------------------------ skin the kept meshes
    KEEP = [2, 3]                                          # Body (arms, hands, torso, neck, head) + Tops (tank top)
    skin_cache = {}
    def skin_mesh(mi, posed):
        p = j["meshes"][mi]["primitives"][0]
        P = pa.read_accessor(j, b, p["attributes"]["POSITION"]).astype(np.float64)
        N = pa.read_accessor(j, b, p["attributes"]["NORMAL"]).astype(np.float64)
        J = pa.read_accessor(j, b, p["attributes"]["JOINTS_0"]).astype(int)
        Wt = pa.read_accessor(j, b, p["attributes"]["WEIGHTS_0"]).astype(np.float64)
        mats = np.array([posed[n] @ ibm[k] for k, n in enumerate(joints)])
        Ph = np.c_[P, np.ones(len(P))]
        Pn = np.zeros_like(P); Nn = np.zeros_like(P)
        for k in range(4):
            M = mats[J[:, k]]
            Pn += Wt[:, k:k + 1] * np.einsum("nij,nj->ni", M, Ph)[:, :3]
            Nn += Wt[:, k:k + 1] * np.einsum("nij,nj->ni", M[:, :3, :3], N)
        Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-9)
        return Pn, Nn

    # ---- which vertices survive: drop head/neck (REST y > 150) so the camera isn't inside a skull
    rest_pose = keys[0][1]
    meshes_out = []
    for mi in KEEP:
        p = j["meshes"][mi]["primitives"][0]
        Prest, _ = skin_mesh(mi, rest_pose)
        idx = pa.read_accessor(j, b, p["indices"]).reshape(-1, 3).astype(int)
        cy = Prest[idx][:, :, 1].mean(axis=1)
        keep_tri = ~(cy > 150.0) if mi == 2 else np.ones(len(idx), bool)
        idx = idx[keep_tri]
        used = np.unique(idx.reshape(-1))
        remap = -np.ones(len(Prest), int); remap[used] = np.arange(len(used))
        meshes_out.append(dict(mi=mi, used=used, idx=remap[idx], mat=p["material"],
                               uv=pa.read_accessor(j, b, p["attributes"]["TEXCOORD_0"]).astype(np.float64)[used]))
        print(f"mesh {mi}: {len(used)} verts, {len(idx)} tris")

    # ---- key data
    key_blobs = []
    for kname, posed in keys:
        per = []
        for m in meshes_out:
            P, N = skin_mesh(m["mi"], posed)
            per.append((P[m["used"]].astype(np.float32), N[m["used"]].astype(np.float32)))
        key_blobs.append(per)

    # ---- write REST glb (positions/normals from key 0)
    out = pa.GlbWriter()
    tex_cache, mat_cache = {}, {}
    def get_mat(mi):
        if mi in mat_cache: return mat_cache[mi]
        m = j["materials"][mi]
        sg = m["extensions"]["KHR_materials_pbrSpecularGlossiness"]
        ti = sg["diffuseTexture"]["index"]
        if ti not in tex_cache:
            data, mime = pa.image_bytes(j, b, j["textures"][ti]["source"])
            tex_cache[ti] = out.texture(data, mime)
        out.materials.append({"name": m.get("name", "m"), "doubleSided": True,
                              "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                       "roughnessFactor": 0.7, "baseColorTexture": {"index": tex_cache[ti]}}})
        mat_cache[mi] = len(out.materials) - 1
        return mat_cache[mi]

    for k, m in enumerate(meshes_out):
        P, N = key_blobs[0][k]
        pa_ = out.accessor(P, 5126, "VEC3", 34962, True)
        na = out.accessor(N, 5126, "VEC3", 34962)
        ua = out.accessor(m["uv"].astype(np.float32), 5126, "VEC2", 34962)
        ia = out.accessor(m["idx"].reshape(-1).astype(np.uint16), 5123, "SCALAR", 34963)
        out.meshes.append({"name": f"fp{k}", "primitives": [{"attributes": {"POSITION": pa_, "NORMAL": na, "TEXCOORD_0": ua},
                                                              "indices": ia, "material": get_mat(m["mat"])}]})
        out.nodes.append({"name": f"fp{k}", "mesh": len(out.meshes) - 1})
    os.makedirs(dst, exist_ok=True)
    out.save(os.path.join(dst, "peter_fp.glb"))

    # ---- write keys.bin:  int numKeys, int numMeshes, int counts[numMeshes], then per key per mesh: pos[3n] normal[3n]
    with open(os.path.join(dst, "peter_fp_keys.bin"), "wb") as f:
        f.write(struct.pack("<ii", len(keys), len(meshes_out)))
        f.write(struct.pack("<" + "i" * len(meshes_out), *[len(m["used"]) for m in meshes_out]))
        for per in key_blobs:
            for P, N in per:
                f.write(P.tobytes()); f.write(N.tobytes())
    print("wrote", os.path.getsize(os.path.join(dst, "peter_fp.glb")) // 1000, "KB glb,",
          os.path.getsize(os.path.join(dst, "peter_fp_keys.bin")) // 1000, "KB keys")
    np.save("/tmp/prev/fp_grips.npy", {"grips": {f"{k[0]}_{k[1]}": v for k, v in grips.items()}}, allow_pickle=True)


if __name__ == "__main__":
    main()
