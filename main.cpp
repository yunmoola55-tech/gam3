// =================================================================================================
//  CHILL VOID  -  a tiny first-person sandbox.  raylib 5.x  /  C++17
//
//  An empty dark space. YOU are Peter: you see his arms and hands, and they animate as you grab,
//  raise and use the three things on the pedestals:
//      1  CART      (long pen, real draining oil)    slow, dreamy, trailing, glowy
//      2  WHISKEY   (bottle)      warm, woozy, double vision, swaying
//      3  NIC VAPE  (boxy)        instant head-rush, crisp + jittery, gone fast
//
//  Controls
//      WASD move | Shift sprint | Mouse look | E pick up | 1 2 3 equip | Q holster
//      Hold LEFT MOUSE to inhale / sip, release to finish | R sober up | F1 help | ESC pause
// =================================================================================================
#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// =================================================================================================
//  SHADERS  (GLSL 330)
// =================================================================================================

// ---- shared vertex shader for every 3D mesh --------------------------------------------------
static const char* kLitVS = R"GLSL(#version 330
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec3 vertexNormal;
in vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matModel;
uniform mat4 matNormal;
out vec3 fragPosition;
out vec2 fragTexCoord;
out vec4 fragColor;
out vec3 fragNormal;
void main()
{
    fragPosition = vec3(matModel*vec4(vertexPosition, 1.0));
    fragTexCoord = vertexTexCoord;
    fragColor    = vertexColor;
    fragNormal   = normalize(vec3(matNormal*vec4(vertexNormal, 1.0)));
    gl_Position  = mvp*vec4(vertexPosition, 1.0);
}
)GLSL";

// ---- simple lighting: directional + hemisphere ambient + a little spec and rim ----------------
static const char* kLitFS = R"GLSL(#version 330
in vec3 fragPosition;
in vec2 fragTexCoord;
in vec4 fragColor;
in vec3 fragNormal;
uniform sampler2D texture0;
uniform vec4  colDiffuse;
uniform vec3  viewPos;
uniform vec3  lightDir;     // direction the light travels
uniform float alphaCut;     // 1 = hard cut-out (hair / lashes), 0 = normal blending
out vec4 finalColor;
void main()
{
    vec4 tex = texture(texture0, fragTexCoord)*colDiffuse*fragColor;
    if (alphaCut > 0.5) { if (tex.a < 0.5) discard; tex.a = 1.0; }

    vec3 n = normalize(fragNormal);
    if (!gl_FrontFacing) n = -n;                       // everything is drawn two-sided
    vec3 V = normalize(viewPos - fragPosition);
    vec3 L = normalize(-lightDir);
    vec3 H = normalize(L + V);

    float ndl  = max(dot(n, L), 0.0);
    vec3  amb  = mix(vec3(0.17, 0.17, 0.23), vec3(0.48, 0.49, 0.58), n.y*0.5 + 0.5);
    float spec = pow(max(dot(n, H), 0.0), 40.0)*0.22;
    float rim  = pow(1.0 - max(dot(n, V), 0.0), 3.0)*0.18;

    vec3 lit = tex.rgb*(amb + vec3(1.0, 0.96, 0.90)*ndl*0.95) + vec3(spec) + vec3(0.45, 0.6, 1.0)*rim;
    finalColor = vec4(lit, tex.a);
}
)GLSL";

// ---- the floor: an infinite-looking grid that fades into the void -----------------------------
static const char* kFloorFS = R"GLSL(#version 330
in vec3 fragPosition;
uniform vec3 viewPos;
out vec4 finalColor;
float gridLine(vec2 p, float scale)
{
    vec2 q = p/scale;
    vec2 g = abs(fract(q - 0.5) - 0.5)/max(fwidth(q), vec2(1e-5));
    return 1.0 - min(min(g.x, g.y), 1.0);
}
void main()
{
    vec2  p    = fragPosition.xz;
    float d    = length(p - viewPos.xz);
    float fade = exp(-d*0.045);
    float pool = exp(-length(p - vec2(0.0, 1.5))*0.14);

    vec3 col = vec3(0.030, 0.034, 0.050) + vec3(0.040, 0.050, 0.075)*pool;
    col += vec3(0.10, 0.12, 0.18)*gridLine(p, 1.0)*0.55*fade;
    col += vec3(0.20, 0.26, 0.40)*gridLine(p, 5.0)*0.65*fade;
    col  = mix(vec3(0.020, 0.022, 0.034), col, clamp(fade*1.6, 0.0, 1.0));   // fog -> void colour
    finalColor = vec4(col, 1.0);
}
)GLSL";

// ---- pass A: feedback.  mixes in the previous frame => motion trails ---------------------------
static const char* kTrailFS = R"GLSL(#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;   // this frame's scene
uniform sampler2D texture1;   // last frame's accumulated image
uniform float trail;          // 0 = off, ~0.6 = long smeary trails
uniform float zoom;           // tiny outward drift of the echo
out vec4 finalColor;
void main()
{
    vec3 cur  = texture(texture0, fragTexCoord).rgb;
    vec2 puv  = 0.5 + (fragTexCoord - 0.5)*(1.0 - zoom);
    vec3 prev = texture(texture1, puv).rgb;
    finalColor = vec4(mix(cur, prev, trail), 1.0);
}
)GLSL";

// ---- pass B: the "feels" -----------------------------------------------------------------------
//   weed  : breathing zoom, liquid wobble, soft blur + glow, saturated warm-green, red-eye edges
//   booze : sideways sway, double vision, amber wash, heavy eyelids, darkened edges
//   nic   : crisp contrast, cool tint, tremor + white glare + tunnel vision on the head-rush,
//           faint heartbeat pulse while it lasts
static const char* kPostFS = R"GLSL(#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform vec4  colDiffuse;
uniform float time;
uniform float weed;
uniform float booze;
uniform float nic;
uniform float rush;
out vec4 finalColor;

vec3 saturateColor(vec3 c, float s)
{
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    return mix(vec3(l), c, s);
}

void main()
{
    vec2  uv = fragTexCoord;
    vec2  c  = uv - 0.5;
    float r  = length(c);

    // ---------- warp ----------
    vec2 d = uv;
    d = 0.5 + (d - 0.5)*(1.0 - weed*0.030*sin(time*0.7));
    d += weed*0.009*vec2(sin(uv.y*9.0 + time*0.8), cos(uv.x*8.0 + time*0.6));
    d.x += booze*0.020*sin(uv.y*5.0 + time*1.4)*(1.3 - uv.y);
    d.y += booze*0.007*sin(uv.x*4.0 + time*1.1);
    d += rush*0.0030*vec2(sin(time*95.0 + uv.y*60.0), cos(time*87.0 + uv.x*60.0));

    // ---------- sample: chromatic aberration + soft blur ----------
    float blur = weed*0.0030 + booze*0.0045;
    float ca   = weed*0.0020 + booze*0.0020 + rush*0.0060;
    vec3 col;
    col.r = texture(texture0, d + c*ca).r;
    col.g = texture(texture0, d).g;
    col.b = texture(texture0, d - c*ca).b;
    if (blur > 0.0004)
    {
        vec3 acc = col;
        acc += texture(texture0, d + vec2( blur, 0.0)).rgb;
        acc += texture(texture0, d + vec2(-blur, 0.0)).rgb;
        acc += texture(texture0, d + vec2(0.0,  blur)).rgb;
        acc += texture(texture0, d + vec2(0.0, -blur)).rgb;
        acc += texture(texture0, d + vec2( blur,  blur)*0.7).rgb;
        acc += texture(texture0, d + vec2(-blur,  blur)*0.7).rgb;
        acc += texture(texture0, d + vec2( blur, -blur)*0.7).rgb;
        acc += texture(texture0, d + vec2(-blur, -blur)*0.7).rgb;
        col = acc/9.0;
    }
    col += max(col - 0.6, 0.0)*weed*0.5;                       // soft glow on bright things

    // ---------- booze: double vision ----------
    vec2 off = vec2(0.010 + 0.008*sin(time*0.7), 0.003*sin(time*1.3))*booze*(0.6 + r*2.0);
    col = mix(col, texture(texture0, d + off).rgb, 0.5*booze);

    // ---------- colour grading ----------
    col = saturateColor(col, 1.0 + weed*0.55 + nic*0.10 - booze*0.15);
    col *= mix(vec3(1.0), vec3(1.03, 1.07, 0.88), weed);                                    // warm-green haze
    col  = mix(col, col*vec3(1.14, 0.95, 0.76) + vec3(0.025, 0.012, 0.0), booze*0.85);      // amber
    col  = mix(col, (col - 0.5)*1.18 + 0.5, nic*0.6);                                       // crisp
    col *= mix(vec3(1.0), vec3(0.95, 1.00, 1.07), nic*0.7);                                 // cool
    col += rush*rush*0.22*vec3(0.9, 0.95, 1.0)*(1.0 - smoothstep(0.0, 0.9, r));             // head-rush glare

    // ---------- vignettes / lids ----------
    float vig = smoothstep(0.30, 0.95, r);
    col = mix(col, col*vec3(0.55, 0.28, 0.28), vig*weed*0.6);                               // red-eye edges
    float breath = 0.5 + 0.5*sin(time*0.9);
    col *= 1.0 - vig*booze*(0.45 + 0.25*breath);                                            // woozy dark edges
    float lid = booze*(0.10 + 0.05*sin(time*0.55) + 0.03*sin(time*1.7));                    // heavy eyelids
    col *= 1.0 - smoothstep(0.5 - lid - 0.10, 0.5 - lid, abs(c.y));
    float beat = pow(max(sin(time*9.0), 0.0), 6.0);                                         // heartbeat
    float tun  = rush*0.55 + nic*0.16*beat;                                                 // tunnel vision
    col *= 1.0 - tun*smoothstep(0.22, 0.85, r);

    finalColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
)GLSL";

// =================================================================================================
//  DATA
// =================================================================================================
enum Sub { SUB_CART = 0, SUB_WHISKEY = 1, SUB_NIC = 2, SUB_COUNT = 3 };

// One "feel".  `target` jumps up when you use the item and drains away on its own;
// `level` chases `target` with time-constant `tau` => that is the onset speed.
struct Substance {
    float target;
    float level;
    float tau;      // seconds. small = hits instantly, big = creeps in
    float decay;    // target lost per second
};

struct Prop {
    Model   model{};
    bool    ok     = false;
    Vector3 center{0, 0, 0};
    Vector3 size{1, 1, 1};
    float   minY   = 0.0f;
    float   maxDim = 1.0f;
};

struct Item {
    const char* name   = "";
    const char* file   = "";
    const char* feel   = "";
    Color       accent{255, 255, 255, 255};
    float       heldLen = 0.15f;                // longest side while in your hand (metres)
    float       dispLen = 0.5f;                 // longest side while spinning on its pedestal
    Vector3     holdPos{0, 0, 0};  float holdAx = 0, holdAz = 0;   // camera-space pose, degrees
    Vector3     usePos{0, 0, 0};   float useAx  = 0, useAz  = 0;   // pose while at your lips
    float       raiseTime = 0.4f;               // seconds to bring it up
    float       maxHold   = 2.0f;               // longest single inhale / sip
    float       dose      = 0.3f;               // how much of the feel one go adds
    float       exhale    = 0.0f;               // seconds of exhale cloud
    float       puffSize  = 0.0f;               // 0 = no cloud
    Color       puffTint{255, 255, 255, 255};
    Vector3     pedestal{0, 0, 0};
    bool        owned = false;
    bool        procedural = false;             // built in code (the cart) instead of loaded
    Prop        prop;
};

// one blob of smoke living in the WORLD (billboard), so it hangs in the air when you turn away
struct Puff {
    Vector3 pos, vel;
    float   age, life, size0, size1, rot, rotVel, seed;
    int     tex;
    Color   tint;
};

// =================================================================================================
//  HELPERS
// =================================================================================================
static float Smooth01(float x) { x = Clamp(x, 0.0f, 1.0f); return x * x * (3.0f - 2.0f * x); }
static float Rand01()          { return (float)GetRandomValue(0, 10000) / 10000.0f; }
static float RandRange(float a, float b) { return a + (b - a) * Rand01(); }

static float WrapPi(float a)
{
    a = fmodf(a + PI, 2.0f * PI);
    if (a < 0) a += 2.0f * PI;
    return a - PI;
}

static std::string FindAsset(const char* name)
{
    const std::string app = GetApplicationDirectory();
    const std::string tries[] = {
        std::string("assets/") + name,
        std::string("../assets/") + name,
        app + "assets/" + name,
        app + "../assets/" + name,
        app + "../../assets/" + name,
    };
    for (const std::string& t : tries)
        if (FileExists(t.c_str())) return t;
    return std::string("assets/") + name;
}

static Prop LoadProp(const char* file, Shader lit)
{
    Prop p;
    const std::string path = FindAsset(file);
    p.model = LoadModel(path.c_str());
    if (p.model.meshCount > 0) {
        p.ok = true;
    } else {
        TraceLog(LOG_WARNING, "CHILLVOID: could not load '%s' - using a placeholder box", path.c_str());
        p.model = LoadModelFromMesh(GenMeshCube(1.0f, 1.0f, 1.0f));
    }
    for (int i = 0; i < p.model.materialCount; i++) p.model.materials[i].shader = lit;

    const BoundingBox bb = GetModelBoundingBox(p.model);
    p.center = Vector3{ (bb.min.x + bb.max.x) * 0.5f, (bb.min.y + bb.max.y) * 0.5f, (bb.min.z + bb.max.z) * 0.5f };
    p.size   = Vector3Subtract(bb.max, bb.min);
    p.minY   = bb.min.y;
    p.maxDim = fmaxf(p.size.x, fmaxf(p.size.y, p.size.z));
    if (p.maxDim <= 0.0f) p.maxDim = 1.0f;
    return p;
}

// Draw every mesh of a prop.  Opaque meshes first, then see-through ones (glass, e-liquid)
// with depth-writes off, because raylib does not sort transparency for us.
static void DrawProp(const Prop& p, Matrix xf)
{
    for (int i = 0; i < p.model.meshCount; i++) {
        const Material& mat = p.model.materials[p.model.meshMaterial[i]];
        if (mat.maps[MATERIAL_MAP_ALBEDO].color.a == 255) DrawMesh(p.model.meshes[i], mat, xf);
    }
    rlDisableDepthMask();
    for (int i = 0; i < p.model.meshCount; i++) {
        const Material& mat = p.model.materials[p.model.meshMaterial[i]];
        if (mat.maps[MATERIAL_MAP_ALBEDO].color.a != 255) DrawMesh(p.model.meshes[i], mat, xf);
    }
    rlEnableDepthMask();
}

// "centre it, scale it to `len` metres on its longest side"
static Matrix PlaceMatrix(const Prop& p, float len)
{
    const float s = len / p.maxDim;
    Matrix m = MatrixTranslate(-p.center.x, -p.center.y, -p.center.z);
    return MatrixMultiply(m, MatrixScale(s, s, s));
}

static Matrix CamToWorld(const Camera3D& cam) { return MatrixInvert(MatrixLookAt(cam.position, cam.target, cam.up)); }

// pose is in CAMERA space (x right, y up, -z forward) so the item rides along with your view
static Matrix HeldMatrix(Matrix base, Vector3 pos, float axRad, float azRad, const Camera3D& cam)
{
    Matrix m = MatrixMultiply(base, MatrixRotateZ(azRad));
    m = MatrixMultiply(m, MatrixRotateX(axRad));
    m = MatrixMultiply(m, MatrixTranslate(pos.x, pos.y, pos.z));
    return MatrixMultiply(m, CamToWorld(cam));
}

static Matrix DisplayMatrix(Matrix base, Vector3 at, float spin)
{
    Matrix m = MatrixMultiply(base, MatrixRotateY(spin));
    m = MatrixMultiply(m, MatrixRotateZ(0.28f));
    return MatrixMultiply(m, MatrixTranslate(at.x, at.y, at.z));
}

// ---------------------------------------------------------------------------------------------
//  THE CART  -  built in code so the oil level is real.  Local units = metres, origin = pen centre,
//  total length 0.13 m, +Y = mouthpiece end.
// ---------------------------------------------------------------------------------------------
static const float kCartLen = 0.13f;

struct CartGfx {
    Mesh     cyl{};          // unit cylinder: radius 1, height 1, base at y = 0
    Material mat{};
};

static void CartPart(CartGfx& g, Matrix xf, float r, float h, float y0, Color c)
{
    Matrix m = MatrixMultiply(MatrixScale(r, h, r), MatrixTranslate(0.0f, y0, 0.0f));
    g.mat.maps[MATERIAL_MAP_ALBEDO].color = c;
    DrawMesh(g.cyl, g.mat, MatrixMultiply(m, xf));
}

static void DrawCart(CartGfx& g, Matrix xf, Color body, Color oilCol, float oil)
{
    const float y = -0.065f;                                     // pen bottom
    CartPart(g, xf, 0.0050f, 0.066f, y,           body);                         // battery
    CartPart(g, xf, 0.0053f, 0.003f, y + 0.066f,  Color{185, 188, 195, 255});    // ring
    CartPart(g, xf, 0.0034f, 0.006f, y + 0.069f,  Color{150, 152, 160, 255});    // connector
    CartPart(g, xf, 0.0012f, 0.036f, y + 0.069f,  Color{55, 55, 62, 255});       // wick (seen through the oil)
    CartPart(g, xf, 0.0050f, 0.004f, y + 0.105f,  Color{185, 188, 195, 255});    // tank cap
    CartPart(g, xf, 0.0043f, 0.012f, y + 0.109f,  Color{245, 245, 248, 255});    // mouthpiece
    CartPart(g, xf, 0.0034f, 0.009f, y + 0.121f,  Color{245, 245, 248, 255});    // mouthpiece tip
    // see-through parts last, no depth writes
    rlDisableDepthMask();
    if (oil > 0.01f)
        CartPart(g, xf, 0.0041f, 0.034f * Clamp(oil, 0.0f, 1.0f), y + 0.070f, Color{oilCol.r, oilCol.g, oilCol.b, 225});
    CartPart(g, xf, 0.0047f, 0.036f, y + 0.069f, Color{190, 225, 235, 70});     // glass tank
    rlEnableDepthMask();
}

// ---------------------------------------------------------------------------------------------
//  PETER'S BODY (first person).  peter_fp.glb = torso + arms in a rest pose.  peter_fp_keys.bin = vertex
//  positions/normals for every key pose; each frame we blend  REST -> HOLD -> USE  and re-upload.
// ---------------------------------------------------------------------------------------------
struct FPBody {
    Model model{};
    bool  ok = false;
    int   numKeys = 0;
    std::vector<int> counts;
    std::vector<std::vector<std::vector<float>>> pos, nrm;     // [key][mesh][3*count]
};

static FPBody LoadFPBody(Shader lit)
{
    FPBody b;
    b.model = LoadModel(FindAsset("peter_fp.glb").c_str());
    if (b.model.meshCount <= 0) { TraceLog(LOG_WARNING, "CHILLVOID: peter_fp.glb missing - no arms"); return b; }
    for (int i = 0; i < b.model.materialCount; i++) b.model.materials[i].shader = lit;

    int size = 0;
    unsigned char* d = LoadFileData(FindAsset("peter_fp_keys.bin").c_str(), &size);
    if (!d || size < 8) { TraceLog(LOG_WARNING, "CHILLVOID: peter_fp_keys.bin missing - arms won't animate"); if (d) UnloadFileData(d); return b; }

    int numKeys = 0, numMeshes = 0;
    memcpy(&numKeys, d, 4); memcpy(&numMeshes, d + 4, 4);
    size_t o = 8;
    b.counts.resize((size_t)numMeshes);
    memcpy(b.counts.data(), d + o, 4 * (size_t)numMeshes); o += 4 * (size_t)numMeshes;
    bool good = (numMeshes == b.model.meshCount);
    for (int m = 0; good && m < numMeshes; m++) good = (b.counts[(size_t)m] == b.model.meshes[m].vertexCount);
    if (!good) { TraceLog(LOG_WARNING, "CHILLVOID: arm data doesn't match the arm model"); UnloadFileData(d); return b; }

    b.numKeys = numKeys;
    b.pos.assign((size_t)numKeys, std::vector<std::vector<float>>((size_t)numMeshes));
    b.nrm.assign((size_t)numKeys, std::vector<std::vector<float>>((size_t)numMeshes));
    for (int k = 0; k < numKeys; k++)
        for (int m = 0; m < numMeshes; m++) {
            const size_t n = 3 * (size_t)b.counts[(size_t)m];
            b.pos[(size_t)k][(size_t)m].resize(n); b.nrm[(size_t)k][(size_t)m].resize(n);
            memcpy(b.pos[(size_t)k][(size_t)m].data(), d + o, 4 * n); o += 4 * n;
            memcpy(b.nrm[(size_t)k][(size_t)m].data(), d + o, 4 * n); o += 4 * n;
        }
    UnloadFileData(d);
    b.ok = true;
    return b;
}

// pose = lerp( lerp(REST, HOLD, eq), USE, use )
static void PoseFPBody(FPBody& b, int keyHold, int keyUse, float eq, float use)
{
    if (!b.ok) return;
    for (int m = 0; m < b.model.meshCount; m++) {
        Mesh& mesh = b.model.meshes[m];
        const size_t n = 3 * (size_t)b.counts[(size_t)m];
        const std::vector<float>& r  = b.pos[0][(size_t)m];
        const std::vector<float>& h  = b.pos[(size_t)keyHold][(size_t)m];
        const std::vector<float>& u  = b.pos[(size_t)keyUse][(size_t)m];
        const std::vector<float>& rn = b.nrm[0][(size_t)m];
        const std::vector<float>& hn = b.nrm[(size_t)keyHold][(size_t)m];
        const std::vector<float>& un = b.nrm[(size_t)keyUse][(size_t)m];
        for (size_t i = 0; i < n; i++) {
            mesh.vertices[i] = Lerp(Lerp(r[i], h[i], eq), u[i], use);
            mesh.normals[i]  = Lerp(Lerp(rn[i], hn[i], eq), un[i], use);
        }
        UpdateMeshBuffer(mesh, 0, mesh.vertices, (int)(n * sizeof(float)), 0);
        UpdateMeshBuffer(mesh, 2, mesh.normals,  (int)(n * sizeof(float)), 0);
    }
}

static float LookDot(Vector3 eye, Vector3 fwd, Vector3 point)
{
    return Vector3DotProduct(fwd, Vector3Normalize(Vector3Subtract(point, eye)));
}

// ---- procedural smoke sprites: domain-warped fractal noise, soft edges => wispy, billowy clouds ------
static float Hash21(int x, int y, unsigned seed)
{
    unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (float)(h & 0xFFFFu) / 65535.0f;
}

static float ValueNoise(float x, float y, unsigned seed)
{
    const int xi = (int)floorf(x), yi = (int)floorf(y);
    const float xf = x - (float)xi, yf = y - (float)yi;
    const float u = xf * xf * (3.0f - 2.0f * xf), v = yf * yf * (3.0f - 2.0f * yf);
    return Lerp(Lerp(Hash21(xi, yi, seed), Hash21(xi + 1, yi, seed), u),
                Lerp(Hash21(xi, yi + 1, seed), Hash21(xi + 1, yi + 1, seed), u), v);
}

static float Fbm(float x, float y, unsigned seed)
{
    float sum = 0.0f, amp = 0.5f, freq = 1.0f;
    for (int i = 0; i < 5; i++) { sum += amp * ValueNoise(x * freq, y * freq, seed + (unsigned)i * 17u); freq *= 2.0f; amp *= 0.5f; }
    return sum;
}

static Texture2D MakeSmokeTexture(int n, unsigned seed)
{
    std::vector<Color> px((size_t)n * (size_t)n);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            const float fx = (float)x / (float)n * 3.5f, fy = (float)y / (float)n * 3.5f;
            const float qx = Fbm(fx, fy, seed), qy = Fbm(fx + 5.2f, fy + 1.3f, seed + 7u);      // domain warp = swirly
            const float dens = Clamp((Fbm(fx + 1.9f * qx, fy + 1.9f * qy, seed + 3u) - 0.30f) * 2.3f, 0.0f, 1.0f);
            const float nx = ((float)x + 0.5f) / (float)n * 2.0f - 1.0f, ny = ((float)y + 0.5f) / (float)n * 2.0f - 1.0f;
            float edge = Clamp((1.0f - sqrtf(nx * nx + ny * ny)) / 0.70f, 0.0f, 1.0f);          // fade to nothing at the rim
            edge = edge * edge * (3.0f - 2.0f * edge);
            px[(size_t)y * (size_t)n + (size_t)x] = Color{255, 255, 255, (unsigned char)(255.0f * dens * edge)};
        }
    Image img{ px.data(), n, n, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 };
    Texture2D t = LoadTextureFromImage(img);                   // copies to the GPU; `px` frees itself
    SetTextureFilter(t, TEXTURE_FILTER_BILINEAR);
    return t;
}

static void MakeTargets(RenderTexture2D* rt, int count, int w, int h)
{
    for (int i = 0; i < count; i++) {
        rt[i] = LoadRenderTexture(w, h);
        SetTextureFilter(rt[i].texture, TEXTURE_FILTER_BILINEAR);   // smooth warping needs linear sampling
        SetTextureWrap(rt[i].texture, TEXTURE_WRAP_CLAMP);
        BeginTextureMode(rt[i]);
        ClearBackground(Color{5, 6, 9, 255});
        EndTextureMode();
    }
}

static void DrawTextShadow(const char* text, int x, int y, int size, Color c)
{
    DrawText(text, x + 1, y + 1, size, Color{0, 0, 0, 170});
    DrawText(text, x, y, size, c);
}

static void DrawTextCentered(const char* text, int cx, int y, int size, Color c)
{
    DrawTextShadow(text, cx - MeasureText(text, size) / 2, y, size, c);
}

// =================================================================================================
//  MAIN
// =================================================================================================
int main()
{
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT | FLAG_MSAA_4X_HINT);
    InitWindow(1280, 720, "Chill Void");
    SetExitKey(KEY_NULL);               // ESC pauses instead of quitting
    SetTargetFPS(144);

    // ---------------------------------------------------------------- shaders
    Shader lit     = LoadShaderFromMemory(kLitVS, kLitFS);
    Shader floorSh = LoadShaderFromMemory(kLitVS, kFloorFS);
    Shader trailSh = LoadShaderFromMemory(nullptr, kTrailFS);
    Shader postSh  = LoadShaderFromMemory(nullptr, kPostFS);
    for (const Shader* s : { &lit, &floorSh, &trailSh, &postSh })
        if (s->id == rlGetShaderIdDefault()) TraceLog(LOG_ERROR, "CHILLVOID: a shader failed to compile (see log above)");

    const int locViewPos  = GetShaderLocation(lit, "viewPos");
    const int locLightDir = GetShaderLocation(lit, "lightDir");
    const int locAlphaCut = GetShaderLocation(lit, "alphaCut");
    const int locFloorView = GetShaderLocation(floorSh, "viewPos");

    const int locTrail   = GetShaderLocation(trailSh, "trail");
    const int locZoom    = GetShaderLocation(trailSh, "zoom");
    const int locPrevTex = GetShaderLocation(trailSh, "texture1");

    const int locTime  = GetShaderLocation(postSh, "time");
    const int locWeed  = GetShaderLocation(postSh, "weed");
    const int locBooze = GetShaderLocation(postSh, "booze");
    const int locNic   = GetShaderLocation(postSh, "nic");
    const int locRush  = GetShaderLocation(postSh, "rush");

    {
        const Vector3 L = Vector3Normalize(Vector3{-0.45f, -0.85f, -0.35f});
        SetShaderValue(lit, locLightDir, &L, SHADER_UNIFORM_VEC3);
        const float zero = 0.0f;
        SetShaderValue(lit, locAlphaCut, &zero, SHADER_UNIFORM_FLOAT);
    }

    // ---------------------------------------------------------------- world
    FPBody body = LoadFPBody(lit);                    // YOU: Peter's arms, seen from his eyes

    CartGfx cartGfx;
    cartGfx.cyl = GenMeshCylinder(1.0f, 1.0f, 28);
    cartGfx.mat = LoadMaterialDefault();
    cartGfx.mat.shader = lit;
    // flavours: pen body colour / oil colour
    struct Flavor { const char* name; Color body; Color oil; };
    const Flavor flavors[3] = {
        { "Mango",      Color{225, 90, 40, 255},  Color{255, 175, 45, 255} },
        { "Blue Dream", Color{70, 80, 200, 255},  Color{150, 120, 255, 255} },
        { "Lime",       Color{40, 150, 90, 255},  Color{170, 255, 80, 255} },
    };
    int   cartFlavor = 0;                             // flavour of the cart in hand / on the pedestal
    float cartOil = 1.0f;                             // 1 = full tank, 0 = dry

    Mesh  floorMesh = GenMeshPlane(400.0f, 400.0f, 1, 1);
    Material floorMat = LoadMaterialDefault();
    floorMat.shader = floorSh;

    Model pedModel = LoadModelFromMesh(GenMeshCylinder(0.38f, 0.95f, 40));
    pedModel.materials[0].shader = lit;

    // ---------------------------------------------------------------- the three items
    Item items[SUB_COUNT];

    {   // 1 - CART : the long pen
        Item& it = items[SUB_CART];
        it.name = "Cart"; it.file = ""; it.feel = "dreamy"; it.procedural = true;
        it.accent = Color{120, 235, 150, 255};
        it.heldLen = 0.16f; it.dispLen = 0.60f;
        it.holdPos = Vector3{0.19f, -0.16f, -0.34f}; it.holdAx = -12; it.holdAz = 14;
        it.usePos  = Vector3{0.02f, -0.11f, -0.24f}; it.useAx  = 78;  it.useAz  = 0;
        it.raiseTime = 0.45f; it.maxHold = 2.2f; it.dose = 0.36f;
        it.exhale = 2.4f; it.puffSize = 1.0f; it.puffTint = Color{225, 240, 222, 255};
        it.pedestal = Vector3{-2.25f, 0.0f, 2.68f};
    }
    {   // 2 - WHISKEY : the bottle
        Item& it = items[SUB_WHISKEY];
        it.name = "Whiskey"; it.file = "whiskey.glb"; it.feel = "woozy";
        it.accent = Color{255, 170, 70, 255};
        it.heldLen = 0.30f; it.dispLen = 0.55f;
        it.holdPos = Vector3{0.25f, -0.22f, -0.42f}; it.holdAx = -8;  it.holdAz = 12;
        it.usePos  = Vector3{0.04f, -0.06f, -0.34f}; it.useAx  = 118; it.useAz  = 0;
        it.raiseTime = 0.70f; it.maxHold = 2.0f; it.dose = 0.30f;
        it.exhale = 0.0f; it.puffSize = 0.0f;
        it.pedestal = Vector3{0.0f, 0.0f, 3.5f};
    }
    {   // 3 - NIC VAPE : the boxy one
        Item& it = items[SUB_NIC];
        it.name = "Nic Vape"; it.file = "nicvape.glb"; it.feel = "buzz";
        it.accent = Color{110, 215, 255, 255};
        it.heldLen = 0.13f; it.dispLen = 0.45f;
        it.holdPos = Vector3{0.20f, -0.17f, -0.32f}; it.holdAx = -10; it.holdAz = 12;
        it.usePos  = Vector3{0.02f, -0.12f, -0.22f}; it.useAx  = 72;  it.useAz  = 0;
        it.raiseTime = 0.30f; it.maxHold = 1.3f; it.dose = 0.50f;
        it.exhale = 1.5f; it.puffSize = 0.8f; it.puffTint = Color{235, 240, 255, 255};
        it.pedestal = Vector3{2.25f, 0.0f, 2.68f};
    }
    for (Item& it : items) if (!it.procedural) it.prop = LoadProp(it.file, lit);
    items[SUB_CART].owned = false;

    // feels:  creeping & long  /  medium wave  /  instant & short
    Substance sub[SUB_COUNT] = {
        { 0, 0, 4.5f, 1.0f / 95.0f  },     // cart
        { 0, 0, 2.2f, 1.0f / 110.0f },     // whiskey
        { 0, 0, 0.35f, 1.0f / 24.0f },     // nic
    };
    float rush = 0.0f;                     // transient nic head-rush, 0..1

    // ---------------------------------------------------------------- player
    Vector3 pos{0.0f, 0.0f, 8.0f};
    Vector3 vel{0, 0, 0};
    float yaw = PI;                        // PI => looking down -Z, toward Peter
    float pitch = -0.05f;
    Vector2 lookSmooth{0, 0};
    float walkPhase = 0.0f, speedNorm = 0.0f;
    const float eyeHeight = 1.68f;

    int   equipped = -1, lastEquipped = -1;
    float equipAmt = 1.0f;
    float useAmt = 0.0f, holdTime = 0.0f, cooldown = 0.0f;
    bool  inhaling = false;
    float exhaleTimer = 0.0f, exhaleTotal = 1.0f, exhaleSize = 0.0f; Color exhaleTint = WHITE;

    std::vector<Puff> puffs;
    Texture2D smokeTex[3] = { MakeSmokeTexture(256, 11u), MakeSmokeTexture(256, 47u), MakeSmokeTexture(256, 93u) };

    std::string toast;                                 // little on-screen messages
    float toastTimer = 0.0f;
    int   pedFlavor = 0;                               // flavour waiting on the cart pedestal

    bool paused = false, quit = false, showHelp = true;
    int  skipMouse = 3;
    DisableCursor();

    // ---------------------------------------------------------------- render targets
    int rtW = GetScreenWidth(), rtH = GetScreenHeight();
    RenderTexture2D sceneRT[1], accumRT[2];
    MakeTargets(sceneRT, 1, rtW, rtH);
    MakeTargets(accumRT, 2, rtW, rtH);
    RenderTexture2D scene = sceneRT[0], accum = accumRT[0], prev = accumRT[1];

    // =============================================================================================
    //  LOOP
    // =============================================================================================
    while (!WindowShouldClose() && !quit) {
        const float  dt = fminf(GetFrameTime(), 0.05f);
        const double tt = GetTime();
        const float  t  = (float)tt;

        // ---- window resized => rebuild the screen-sized targets
        if (GetScreenWidth() != rtW || GetScreenHeight() != rtH) {
            UnloadRenderTexture(scene); UnloadRenderTexture(accum); UnloadRenderTexture(prev);
            rtW = GetScreenWidth(); rtH = GetScreenHeight();
            MakeTargets(sceneRT, 1, rtW, rtH);
            MakeTargets(accumRT, 2, rtW, rtH);
            scene = sceneRT[0]; accum = accumRT[0]; prev = accumRT[1];
        }
        const float sw = (float)rtW, sh = (float)rtH;

        // ---- pause
        if (IsKeyPressed(KEY_ESCAPE)) {
            paused = !paused;
            if (paused) EnableCursor(); else { DisableCursor(); skipMouse = 3; }
        }
        if (paused) {
            if (IsKeyPressed(KEY_Q)) quit = true;
            if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) { paused = false; DisableCursor(); skipMouse = 3; }
        }
        if (IsKeyPressed(KEY_F1)) showHelp = !showHelp;

        const Vector3 fwdFlat{ sinf(yaw), 0.0f, cosf(yaw) };
        const Vector3 rightV { -cosf(yaw), 0.0f, sinf(yaw) };
        std::string prompt;                       // (TextFormat's buffer is recycled, so keep our own copy)

        // =========================================================================================
        //  UPDATE
        // =========================================================================================
        if (!paused) {
            // ---- feels: chase targets, drain over time
            for (Substance& s : sub) {
                s.target = fmaxf(0.0f, s.target - s.decay * dt);
                s.level += (s.target - s.level) * (1.0f - expf(-dt / s.tau));
            }
            rush = fmaxf(0.0f, rush - dt / 2.6f);
            if (IsKeyPressed(KEY_R)) { for (Substance& s : sub) { s.target = 0; s.level = 0; } rush = 0; }

            const float weed = sub[SUB_CART].level, booze = sub[SUB_WHISKEY].level, nic = sub[SUB_NIC].level;

            // ---- mouse look.  Smoothing = floaty & laggy when high, snappy when buzzed
            Vector2 md = GetMouseDelta();
            if (skipMouse > 0) { skipMouse--; md = Vector2{0, 0}; }
            float lookRate = 90.0f;
            lookRate = Lerp(lookRate, 7.0f, weed);
            lookRate = Lerp(lookRate, 10.0f, booze);
            lookRate = Lerp(lookRate, 160.0f, nic);
            const float a = 1.0f - expf(-dt * lookRate);
            lookSmooth.x += (md.x - lookSmooth.x) * a;
            lookSmooth.y += (md.y - lookSmooth.y) * a;
            yaw   -= lookSmooth.x * 0.0022f;
            pitch -= lookSmooth.y * 0.0022f;
            pitch = Clamp(pitch, -1.5f, 1.5f);

            // ---- movement.  weed = floaty & slow, booze = stumbly, nic = snappy & quick
            Vector3 wish{0, 0, 0};
            if (IsKeyDown(KEY_W)) wish = Vector3Add(wish, fwdFlat);
            if (IsKeyDown(KEY_S)) wish = Vector3Subtract(wish, fwdFlat);
            if (IsKeyDown(KEY_D)) wish = Vector3Add(wish, rightV);
            if (IsKeyDown(KEY_A)) wish = Vector3Subtract(wish, rightV);
            const bool moving = Vector3LengthSqr(wish) > 0.0001f;
            if (moving) wish = Vector3Normalize(wish);

            float speed = IsKeyDown(KEY_LEFT_SHIFT) ? 5.2f : 3.2f;
            speed *= 1.0f - 0.28f * weed - 0.12f * booze + 0.18f * nic;
            Vector3 desired = Vector3Scale(wish, speed);
            const float stumble = booze * (1.1f * sinf(t * 0.9f) + 0.6f * sinf(t * 2.3f)) * (moving ? 1.0f : 0.35f);
            desired = Vector3Add(desired, Vector3Scale(rightV, stumble));

            float k = 14.0f;
            k = Lerp(k, 2.6f, weed);
            k = Lerp(k, 5.0f, booze);
            k = Lerp(k, 20.0f, nic);
            const float va = 1.0f - expf(-k * dt);
            vel.x += (desired.x - vel.x) * va;
            vel.z += (desired.z - vel.z) * va;
            pos.x += vel.x * dt;
            pos.z += vel.z * dt;

            // ---- collisions (flat circles) + soft arena edge
            auto pushOut = [&](Vector3 c, float rad) {
                const float dx = pos.x - c.x, dz = pos.z - c.z;
                const float len = sqrtf(dx * dx + dz * dz);
                if (len < rad && len > 0.0001f) { pos.x = c.x + dx / len * rad; pos.z = c.z + dz / len * rad; }
            };
            for (const Item& it : items) pushOut(it.pedestal, 0.60f);
            const float edge = sqrtf(pos.x * pos.x + pos.z * pos.z);
            if (edge > 45.0f) { pos.x *= 45.0f / edge; pos.z *= 45.0f / edge; }

            const float spd = sqrtf(vel.x * vel.x + vel.z * vel.z);
            speedNorm = Clamp(spd / 3.5f, 0.0f, 1.2f);
            walkPhase += spd * dt * 2.1f;

            // ---- aiming (uses the not-yet-rolled camera basis, good enough for targeting)
            const Vector3 eye{ pos.x, eyeHeight, pos.z };
            const Vector3 fwd{ cosf(pitch) * sinf(yaw), sinf(pitch), cosf(pitch) * cosf(yaw) };

            // ---- pick up  (the cart pedestal always has a fresh one: swap whenever you like)
            int   pickIdx = -1; float bestDot = 0.90f;
            for (int i = 0; i < SUB_COUNT; i++) {
                if (items[i].owned && i != SUB_CART) continue;
                const Vector3 p = Vector3{ items[i].pedestal.x, 1.35f, items[i].pedestal.z };
                const float dist = Vector2Distance(Vector2{pos.x, pos.z}, Vector2{p.x, p.z});
                const float d = LookDot(eye, fwd, p);
                if (dist < 2.7f && d > bestDot) { bestDot = d; pickIdx = i; }
            }
            if (pickIdx >= 0) {
                if (pickIdx == SUB_CART)
                    prompt = std::string(items[SUB_CART].owned ? "[E]  Swap for a fresh cart  (" : "[E]  Pick up  Cart  (") + flavors[pedFlavor].name + ")";
                else
                    prompt = std::string("[E]  Pick up  ") + items[pickIdx].name;
                if (IsKeyPressed(KEY_E)) {
                    if (pickIdx == SUB_CART) { cartFlavor = pedFlavor; pedFlavor = (pedFlavor + 1) % 3; cartOil = 1.0f; }
                    items[pickIdx].owned = true; equipped = pickIdx;
                }
            }
            toastTimer = fmaxf(0.0f, toastTimer - dt);

            // ---- equip / holster (not mid-inhale)
            if (!inhaling) {
                if (IsKeyPressed(KEY_ONE)   && items[0].owned) equipped = 0;
                if (IsKeyPressed(KEY_TWO)   && items[1].owned) equipped = 1;
                if (IsKeyPressed(KEY_THREE) && items[2].owned) equipped = 2;
                if (IsKeyPressed(KEY_Q)) equipped = -1;
            }
            if (equipped != lastEquipped) { equipAmt = 0.0f; lastEquipped = equipped; useAmt = 0.0f; holdTime = 0.0f; }
            equipAmt = fminf(1.0f, equipAmt + dt * 3.5f);

            // ---- use: hold to inhale / sip, release to finish
            cooldown = fmaxf(0.0f, cooldown - dt);
            if (equipped >= 0) {
                Item& it = items[equipped];
                if (!inhaling && cooldown <= 0.0f && equipAmt >= 1.0f && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) inhaling = true;
                if (inhaling) {
                    useAmt = fminf(1.0f, useAmt + dt / it.raiseTime);
                    if (useAmt >= 1.0f) holdTime += dt;
                    const bool release = !IsMouseButtonDown(MOUSE_BUTTON_LEFT) || holdTime >= it.maxHold;
                    if (release) {
                        if (useAmt > 0.85f) {                                   // a proper go
                            const float full = Clamp(holdTime / it.maxHold, 0.0f, 1.0f);
                            float dose = it.dose * (0.6f + 0.4f * full);
                            bool  dry = false;
                            if (equipped == SUB_CART) {                         // every pull drains real oil
                                if (cartOil <= 0.02f) {
                                    dry = true; toast = "Cart is empty - grab a fresh one from the pedestal"; toastTimer = 3.0f;
                                } else {
                                    const float used = 0.11f * (0.6f + 0.4f * full);
                                    dose *= fminf(1.0f, cartOil / used);
                                    cartOil = fmaxf(0.0f, cartOil - used);
                                    if (cartOil <= 0.02f) { cartOil = 0.0f; toast = "That's the last of it - cart is dry"; toastTimer = 3.0f; }
                                }
                            }
                            if (!dry) {
                                Substance& s = sub[equipped];
                                s.target = fminf(1.0f, s.target + dose);
                                if (equipped == SUB_NIC) rush = 1.0f;
                                if (it.puffSize > 0.0f) {
                                    exhaleTimer = exhaleTotal = it.exhale * (0.6f + 0.4f * full);
                                    exhaleSize = it.puffSize * (0.7f + 0.5f * full);
                                    exhaleTint = it.puffTint;
                                }
                            }
                            cooldown = 1.1f;
                        }
                        inhaling = false;
                        holdTime = 0.0f;
                    }
                } else {
                    useAmt = fmaxf(0.0f, useAmt - dt / 0.35f);
                }
            } else {
                inhaling = false; useAmt = 0.0f; holdTime = 0.0f;
            }

            // ---- exhale: a burst from your mouth that thins out, then drifts / curls / rises on its own
            if (exhaleTimer > 0.0f) {
                exhaleTimer -= dt;
                const float k = Clamp(exhaleTimer / fmaxf(exhaleTotal, 0.01f), 0.0f, 1.0f);       // 1 = start of the exhale
                const float rate = 140.0f * (0.30f + 0.70f * k) * (0.5f + exhaleSize);
                int n = (int)(rate * dt);
                if (Rand01() < rate * dt - (float)n) n++;
                const Vector3 up{0.0f, 1.0f, 0.0f};
                const Vector3 rightV2 = Vector3Normalize(Vector3CrossProduct(fwd, up));
                const Vector3 mouth = Vector3Add(Vector3Add(eye, Vector3Scale(fwd, 0.30f)), Vector3{0.0f, -0.09f, 0.0f});
                for (int i = 0; i < n; i++) {
                    Puff p;
                    p.pos = Vector3Add(mouth, Vector3Add(Vector3Scale(rightV2, RandRange(-0.02f, 0.02f)), Vector3{0.0f, RandRange(-0.02f, 0.02f), 0.0f}));
                    Vector3 dir = Vector3Add(fwd, Vector3Add(Vector3Scale(rightV2, RandRange(-0.20f, 0.20f)), Vector3{0.0f, RandRange(-0.02f, 0.22f), 0.0f}));
                    dir = Vector3Normalize(dir);
                    const float spd = RandRange(0.45f, 1.20f) * (0.55f + 0.45f * k);
                    p.vel = Vector3Add(Vector3Scale(dir, spd), Vector3{vel.x * 0.6f, 0.0f, vel.z * 0.6f});
                    p.age = 0.0f; p.life = RandRange(3.4f, 5.8f);
                    p.size0 = RandRange(0.05f, 0.10f);
                    p.size1 = RandRange(0.55f, 1.15f) * (0.6f + 0.5f * exhaleSize);
                    p.rot = RandRange(0.0f, 360.0f); p.rotVel = RandRange(-16.0f, 16.0f);
                    p.seed = RandRange(0.0f, 6.28f);
                    p.tex = GetRandomValue(0, 2);
                    p.tint = exhaleTint;
                    puffs.push_back(p);
                }
            }
            for (Puff& p : puffs) {
                p.age += dt;
                p.vel = Vector3Scale(p.vel, expf(-1.25f * dt));                                   // air drag: it stalls in front of you
                p.vel.y += 0.09f * dt;                                                           // warm breath rises
                p.vel.x += sinf(p.pos.y * 2.7f + p.age * 1.3f + p.seed) * 0.22f * dt;           // slow turbulence = curling
                p.vel.z += cosf(p.pos.x * 2.3f + p.age * 1.1f + p.seed * 1.7f) * 0.22f * dt;
                p.vel.y += sinf(p.pos.z * 2.9f + p.age * 0.9f + p.seed * 2.3f) * 0.06f * dt;
                p.pos = Vector3Add(p.pos, Vector3Scale(p.vel, dt));
                p.rot += p.rotVel * dt;
            }
            puffs.erase(std::remove_if(puffs.begin(), puffs.end(), [](const Puff& p) { return p.age >= p.life; }), puffs.end());
        }

        // =========================================================================================
        //  CAMERA  (feels bend the camera too)
        // =========================================================================================
        const float weed = sub[SUB_CART].level, booze = sub[SUB_WHISKEY].level, nic = sub[SUB_NIC].level;
        const float rushE = Smooth01(rush);

        const float bobY = sinf(walkPhase * 2.0f) * 0.028f * speedNorm;
        const float bobX = cosf(walkPhase) * 0.014f * speedNorm;

        float yawWob   = booze * 0.035f * sinf(t * 0.7f) + weed * 0.015f * sinf(t * 0.4f);
        float pitchWob = weed * 0.020f * sinf(t * 0.55f) + booze * 0.020f * sinf(t * 1.1f) + rushE * 0.004f * sinf(t * 80.0f);
        float roll     = booze * DEG2RAD * (7.0f * sinf(t * 0.9f) + 3.0f * sinf(t * 2.1f)) + weed * DEG2RAD * 2.0f * sinf(t * 0.5f);
        float fov      = 72.0f + weed * 5.0f * sinf(t * 0.6f) + booze * (3.0f + 4.0f * sinf(t * 0.4f)) - rushE * 9.0f;

        const float cy = yaw + yawWob, cp = Clamp(pitch + pitchWob, -1.5f, 1.5f);
        Camera3D cam{};
        const Vector3 fwdCam{ cosf(cp) * sinf(cy), sinf(cp), cosf(cp) * cosf(cy) };
        const Vector3 rightCam = Vector3Normalize(Vector3CrossProduct(fwdCam, Vector3{0, 1, 0}));
        cam.position   = Vector3{ pos.x + rightCam.x * bobX, eyeHeight + bobY, pos.z + rightCam.z * bobX };
        cam.target     = Vector3Add(cam.position, fwdCam);
        cam.up         = Vector3RotateByAxisAngle(Vector3{0, 1, 0}, fwdCam, roll);
        cam.fovy       = fov;
        cam.projection = CAMERA_PERSPECTIVE;

        // per-frame uniforms
        {
            const float vp[3] = { cam.position.x, cam.position.y, cam.position.z };
            SetShaderValue(lit, locViewPos, vp, SHADER_UNIFORM_VEC3);
            SetShaderValue(floorSh, locFloorView, vp, SHADER_UNIFORM_VEC3);
        }

        // =========================================================================================
        //  RENDER  -  scene -> (trail feedback) -> (warp/grade) -> screen
        // =========================================================================================
        BeginTextureMode(scene);
            ClearBackground(Color{5, 6, 9, 255});
            BeginMode3D(cam);
                rlDisableBackfaceCulling();

                DrawMesh(floorMesh, floorMat, MatrixIdentity());

                // pedestals + spinning items
                for (int i = 0; i < SUB_COUNT; i++) {
                    const Item& it = items[i];
                    Material pm = pedModel.materials[0];
                    pm.maps[MATERIAL_MAP_ALBEDO].color = Color{ (unsigned char)(it.accent.r / 9 + 18),
                                                                (unsigned char)(it.accent.g / 9 + 18),
                                                                (unsigned char)(it.accent.b / 9 + 20), 255 };
                    DrawMesh(pedModel.meshes[0], pm, MatrixTranslate(it.pedestal.x, 0.0f, it.pedestal.z));

                    DrawCircle3D(Vector3{it.pedestal.x, 0.02f, it.pedestal.z}, 0.62f, Vector3{1, 0, 0}, 90.0f, Fade(it.accent, 0.85f));
                    DrawCircle3D(Vector3{it.pedestal.x, 0.02f, it.pedestal.z}, 0.66f, Vector3{1, 0, 0}, 90.0f, Fade(it.accent, 0.35f));

                    if (!it.owned || i == SUB_CART) {
                        const Vector3 at{ it.pedestal.x, 1.35f + 0.05f * sinf(t * 1.8f + (float)i), it.pedestal.z };
                        if (it.procedural) {
                            const float sc = it.dispLen / kCartLen;
                            DrawCart(cartGfx, DisplayMatrix(MatrixScale(sc, sc, sc), at, t * 0.9f + (float)i),
                                     flavors[pedFlavor].body, flavors[pedFlavor].oil, 1.0f);
                        } else {
                            DrawProp(it.prop, DisplayMatrix(PlaceMatrix(it.prop, it.dispLen), at, t * 0.9f + (float)i));
                        }
                    }
                }

                // YOUR arms + the item in your hand (both ride in camera space and share one pose blend)
                {
                    const int   eqIdx = equipped;
                    const float e  = (eqIdx >= 0) ? Smooth01(useAmt) : 0.0f;
                    const float eq = (eqIdx >= 0) ? Smooth01(equipAmt) : 0.0f;
                    Vector3 off{ cosf(walkPhase) * 0.005f * speedNorm * (1.0f - e),
                                 sinf(t * 1.6f) * 0.0025f + sinf(walkPhase * 2.0f) * 0.007f * speedNorm * (1.0f - e), 0.0f };

                    // arms: REST -> HOLD -> USE of the equipped item (key 0 = rest, 1+2i = hold, 2+2i = use)
                    if (body.ok) {
                        const int i = (eqIdx >= 0) ? eqIdx : 0;
                        PoseFPBody(body, 1 + 2 * i, 2 + 2 * i, eq, e);
                        Matrix bm = MatrixTranslate(0.0f, -168.0f, -14.0f);     // eyes -> origin (Peter space is cm)
                        bm = MatrixMultiply(bm, MatrixScale(0.01f, 0.01f, 0.01f));
                        bm = MatrixMultiply(bm, MatrixRotateY(PI));              // Peter looks +Z, camera looks -Z
                        bm = MatrixMultiply(bm, MatrixTranslate(off.x, off.y, off.z));
                        bm = MatrixMultiply(bm, CamToWorld(cam));
                        for (int m = 0; m < body.model.meshCount; m++)
                            DrawMesh(body.model.meshes[m], body.model.materials[body.model.meshMaterial[m]], bm);
                    }

                    if (eqIdx >= 0) {
                        const Item& it = items[eqIdx];
                        const Vector3 restPos{ 0.22f, -0.50f, -0.12f };
                        Vector3 hp = Vector3Lerp(restPos, Vector3Lerp(it.holdPos, it.usePos, e), eq);
                        hp = Vector3Add(hp, off);
                        const float ax = Lerp(it.holdAx, it.useAx, e) * DEG2RAD;
                        const float az = Lerp(it.holdAz, it.useAz, e) * DEG2RAD;
                        if (it.procedural) {
                            const float sc = it.heldLen / kCartLen;
                            DrawCart(cartGfx, HeldMatrix(MatrixScale(sc, sc, sc), hp, ax, az, cam),
                                     flavors[cartFlavor].body, flavors[cartFlavor].oil, cartOil);
                        } else {
                            DrawProp(it.prop, HeldMatrix(PlaceMatrix(it.prop, it.heldLen), hp, ax, az, cam));
                        }
                    }
                }

                // smoke: sorted far -> near, depth-tested but not depth-writing, so it layers like real haze
                if (!puffs.empty()) {
                    std::sort(puffs.begin(), puffs.end(), [&](const Puff& a, const Puff& b) {
                        return Vector3DistanceSqr(a.pos, cam.position) > Vector3DistanceSqr(b.pos, cam.position);
                    });
                    rlDisableDepthMask();
                    for (const Puff& p : puffs) {
                        const float u = p.age / p.life;
                        const float size = Lerp(p.size0, p.size1, sqrtf(u));
                        float alpha = (u < 0.10f ? u / 0.10f : powf(1.0f - (u - 0.10f) / 0.90f, 1.4f)) * 0.17f;
                        alpha *= Clamp((sqrtf(Vector3DistanceSqr(p.pos, cam.position)) - 0.10f) / 0.30f, 0.0f, 1.0f);   // no popping at the lens
                        DrawBillboardPro(cam, smokeTex[p.tex], Rectangle{0, 0, 256, 256}, p.pos, cam.up,
                                         Vector2{size, size}, Vector2{size * 0.5f, size * 0.5f}, p.rot, Fade(p.tint, alpha));
                    }
                    rlEnableDepthMask();
                }

                rlEnableBackfaceCulling();
            EndMode3D();
        EndTextureMode();

        // ---- pass A: feedback trails (cart = long smear, whiskey = light smear)
        {
            const float persist = Clamp(weed * 0.58f + booze * 0.30f, 0.0f, 0.66f);
            const float trail = powf(persist, dt * 60.0f);             // frame-rate independent
            const float zoom  = weed * 0.006f * dt * 60.0f;
            SetShaderValue(trailSh, locTrail, &trail, SHADER_UNIFORM_FLOAT);
            SetShaderValue(trailSh, locZoom, &zoom, SHADER_UNIFORM_FLOAT);

            BeginTextureMode(accum);
                BeginShaderMode(trailSh);
                    SetShaderValueTexture(trailSh, locPrevTex, prev.texture);
                    DrawTextureRec(scene.texture, Rectangle{0, 0, sw, -sh}, Vector2{0, 0}, WHITE);
                EndShaderMode();
            EndTextureMode();
        }

        // ---- pass B + HUD
        {
            const float tm = t;
            SetShaderValue(postSh, locTime,  &tm,    SHADER_UNIFORM_FLOAT);
            SetShaderValue(postSh, locWeed,  &weed,  SHADER_UNIFORM_FLOAT);
            SetShaderValue(postSh, locBooze, &booze, SHADER_UNIFORM_FLOAT);
            SetShaderValue(postSh, locNic,   &nic,   SHADER_UNIFORM_FLOAT);
            SetShaderValue(postSh, locRush,  &rushE, SHADER_UNIFORM_FLOAT);
        }
        BeginDrawing();
            ClearBackground(BLACK);
            BeginShaderMode(postSh);
                DrawTextureRec(accum.texture, Rectangle{0, 0, sw, -sh}, Vector2{0, 0}, WHITE);
            EndShaderMode();

            // ---- HUD
            const int cx = (int)(sw * 0.5f), cyy = (int)(sh * 0.5f);
            DrawCircleV(Vector2{(float)cx, (float)cyy}, 2.5f, Color{255, 255, 255, 150});

            // floating labels over un-picked items
            for (int i = 0; i < SUB_COUNT; i++) {
                const Item& it = items[i];
                if (it.owned) continue;
                const Vector3 p{ it.pedestal.x, 1.95f, it.pedestal.z };
                if (LookDot(cam.position, fwdCam, p) < 0.3f) continue;
                const Vector2 sp = GetWorldToScreen(p, cam);
                const int w = MeasureText(it.name, 22);
                DrawTextShadow(it.name, (int)sp.x - w / 2, (int)sp.y, 22, it.accent);
                const char* f = TextFormat("(%s)", it.feel);
                DrawTextShadow(f, (int)sp.x - MeasureText(f, 16) / 2, (int)sp.y + 24, 16, Color{200, 200, 215, 200});
            }

            if (!prompt.empty()) DrawTextCentered(prompt.c_str(), cx, (int)(sh * 0.62f), 26, WHITE);
            if (toastTimer > 0.0f && !toast.empty()) {
                const float a = Clamp(toastTimer / 0.6f, 0.0f, 1.0f);
                DrawTextCentered(toast.c_str(), cx, (int)(sh * 0.17f), 26, Fade(Color{255, 225, 140, 255}, a));
            }
            if (equipped >= 0 && !inhaling && cooldown <= 0.0f && equipAmt >= 1.0f)
                DrawTextCentered("hold LEFT MOUSE", cx, (int)(sh * 0.93f), 18, Color{255, 255, 255, 110});

            // feel meters
            {
                const int bx = 20, bw = 170, bh = 8;
                int by = (int)sh - 28 - 36 * (SUB_COUNT - 1);
                for (int i = 0; i < SUB_COUNT; i++) {
                    const Item& it = items[i];
                    DrawTextShadow(TextFormat("%s - %s", it.name, it.feel), bx, by - 18, 16, Color{it.accent.r, it.accent.g, it.accent.b, 230});
                    DrawRectangle(bx, by, bw, bh, Color{255, 255, 255, 40});
                    DrawRectangle(bx, by, (int)(bw * Clamp(sub[i].level, 0.0f, 1.0f)), bh, it.accent);
                    if (i == SUB_CART && items[SUB_CART].owned) {              // oil left in the cart you hold
                        DrawRectangle(bx, by + 11, bw, 4, Color{255, 255, 255, 30});
                        DrawRectangle(bx, by + 11, (int)(bw * Clamp(cartOil, 0.0f, 1.0f)), 4, flavors[cartFlavor].oil);
                        DrawTextShadow("oil", bx + bw + 8, by + 6, 12, Color{255, 255, 255, 150});
                    }
                    by += 36;
                }
            }

            if (showHelp) {
                const int x = 20, y = 16;
                DrawTextShadow("CHILL VOID", x, y, 24, WHITE);
                DrawTextShadow("WASD move   Shift sprint   Mouse look", x, y + 30, 16, Color{210, 210, 225, 220});
                DrawTextShadow("E pick up    1 2 3 equip    Q holster", x, y + 50, 16, Color{210, 210, 225, 220});
                DrawTextShadow("Hold LEFT MOUSE to inhale / sip, release to finish", x, y + 70, 16, Color{210, 210, 225, 220});
                DrawTextShadow("R sober up    F1 hide help    ESC pause", x, y + 90, 16, Color{210, 210, 225, 220});
            }

            if (paused) {
                DrawRectangle(0, 0, (int)sw, (int)sh, Color{0, 0, 0, 150});
                DrawTextCentered("PAUSED", cx, cyy - 50, 48, WHITE);
                DrawTextCentered("click or ESC to resume    -    Q to quit", cx, cyy + 14, 22, Color{220, 220, 235, 255});
            }
        EndDrawing();

        std::swap(accum, prev);   // this frame's result is next frame's "previous"
    }

    // the OS cleans up models / shaders / textures on exit
    CloseWindow();
    return 0;
}
