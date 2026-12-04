#include "fake_device.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gpu {

namespace {

struct HVertex {
    float x, y, z, w;
    float u, v;
    float r, g, b, a;
    float sr, sg, sb, sa;
};

struct alignas(16) D3DUniforms {
    float mvp[16];
    uint32_t pretransformed;
    uint32_t textured;
    uint32_t texblend;
    uint32_t alphatest;
    uint32_t alphafunc;
    float alpharef;
    uint32_t specular;
    uint32_t texture_has_alpha;
    uint32_t fogmode;
    float fogstart, fogend, fogdensity;
    float fogr, fogg, fogb;
    float pointsize;
    uint32_t terrain_detail;
};

struct CompositorQuad {
    float rect[4];
    float uv[4];
    float drawable[2];
    uint32_t opaque;
    uint32_t pad;
};

float wrap_coord(float c, Address mode) {
    switch (mode) {
    case Address::Repeat:
        return c - std::floor(c);
    case Address::MirrorRepeat: {
        int i = static_cast<int>(std::floor(c));
        float f = c - std::floor(c);
        return (i & 1) ? (1.0f - f) : f;
    }
    case Address::ClampToEdge:
    case Address::ClampToBorder:
    default:
        return std::clamp(c, 0.0f, 1.0f);
    }
}

int wrap_texel(int i, int n, Address mode) {
    if (n <= 1)
        return 0;
    switch (mode) {
    case Address::Repeat: {
        int m = i % n;
        return m < 0 ? m + n : m;
    }
    case Address::MirrorRepeat: {
        int period = 2 * n;
        int m = i % period;
        if (m < 0)
            m += period;
        return m < n ? m : (period - 1 - m);
    }
    case Address::ClampToEdge:
    case Address::ClampToBorder:
    default:
        return std::clamp(i, 0, n - 1);
    }
}

void fetch_texel_rgba(const uint8_t *data, Format fmt, int w, int h, int x, int y, float *r,
                      float *g, float *b, float *a) {
    const uint8_t *px = data + (static_cast<size_t>(y) * w + x) * (fmt == Format::R8 ? 1 : 4);
    if (fmt == Format::BGRA8) {
        *b = px[0] * (1.0f / 255.0f);
        *g = px[1] * (1.0f / 255.0f);
        *r = px[2] * (1.0f / 255.0f);
        *a = px[3] * (1.0f / 255.0f);
    } else if (fmt == Format::RGBA8) {
        *r = px[0] * (1.0f / 255.0f);
        *g = px[1] * (1.0f / 255.0f);
        *b = px[2] * (1.0f / 255.0f);
        *a = px[3] * (1.0f / 255.0f);
    } else if (fmt == Format::R8) {
        *r = *px * (1.0f / 255.0f);
        *g = *b = 0.0f;
        *a = 1.0f;
    } else {
        *r = *g = *b = *a = 1.0f;
    }
}

void sample_texture(const uint8_t *data, Format fmt, int w, int h, float u, float v,
                    const SamplerState &samp, float *r, float *g, float *b, float *a) {
    if (!data || w <= 0 || h <= 0) {
        *r = *g = *b = *a = 1.0f;
        return;
    }
    if (samp.mag == Filter::Nearest && samp.min == Filter::Nearest) {
        float wu = wrap_coord(u, samp.u);
        float wv = wrap_coord(v, samp.v);
        int ix = std::clamp(static_cast<int>( std::floor(wu * w)), 0, w - 1);
        int iy = std::clamp(static_cast<int>(std::floor(wv * h)), 0, h - 1);
        fetch_texel_rgba(data, fmt, w, h, ix, iy, r, g, b, a);
        return;
    }
    float wu = (samp.u == Address::ClampToEdge || samp.u == Address::ClampToBorder)
                   ? std::clamp(u, 0.0f, 1.0f)
                   : u;
    float wv = (samp.v == Address::ClampToEdge || samp.v == Address::ClampToBorder)
                   ? std::clamp(v, 0.0f, 1.0f)
                   : v;
    float fx = wu * w - 0.5f;
    float fy = wv * h - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float tx = fx - x0;
    float ty = fy - y0;
    int x0w = wrap_texel(x0, w, samp.u);
    int x1w = wrap_texel(x0 + 1, w, samp.u);
    int y0w = wrap_texel(y0, h, samp.v);
    int y1w = wrap_texel(y0 + 1, h, samp.v);
    float r00, g00, b00, a00, r10, g10, b10, a10;
    float r01, g01, b01, a01, r11, g11, b11, a11;
    fetch_texel_rgba(data, fmt, w, h, x0w, y0w, &r00, &g00, &b00, &a00);
    fetch_texel_rgba(data, fmt, w, h, x1w, y0w, &r10, &g10, &b10, &a10);
    fetch_texel_rgba(data, fmt, w, h, x0w, y1w, &r01, &g01, &b01, &a01);
    fetch_texel_rgba(data, fmt, w, h, x1w, y1w, &r11, &g11, &b11, &a11);
    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;
    *r = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
    *g = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11;
    *b = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
    *a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
}

bool depth_pass(float z, float old_z, Compare cmp) {
    switch (cmp) {
    case Compare::Never:
        return false;
    case Compare::Less:
        return z < old_z;
    case Compare::Equal:
        return std::abs(z - old_z) <= 1e-6f;
    case Compare::LessEqual:
        return z <= old_z;
    case Compare::Greater:
        return z > old_z;
    case Compare::NotEqual:
        return std::abs(z - old_z) > 1e-6f;
    case Compare::GreaterEqual:
        return z >= old_z;
    case Compare::Always:
    default:
        return true;
    }
}

void eval_blend_factor(Blend mode, float sr, float sg, float sb, float sa, float dr, float dg,
                       float db, float da, float *fr, float *fg, float *fb) {
    switch (mode) {
    case Blend::Zero:
        *fr = *fg = *fb = 0.0f;
        break;
    case Blend::One:
        *fr = *fg = *fb = 1.0f;
        break;
    case Blend::SrcAlpha:
        *fr = *fg = *fb = sa;
        break;
    case Blend::OneMinusSrcAlpha:
        *fr = *fg = *fb = 1.0f - sa;
        break;
    case Blend::DstAlpha:
        *fr = *fg = *fb = da;
        break;
    case Blend::OneMinusDstAlpha:
        *fr = *fg = *fb = 1.0f - da;
        break;
    case Blend::SrcColor:
        *fr = sr;
        *fg = sg;
        *fb = sb;
        break;
    case Blend::OneMinusSrcColor:
        *fr = 1.0f - sr;
        *fg = 1.0f - sg;
        *fb = 1.0f - sb;
        break;
    case Blend::DstColor:
        *fr = dr;
        *fg = dg;
        *fb = db;
        break;
    case Blend::OneMinusDstColor:
        *fr = 1.0f - dr;
        *fg = 1.0f - dg;
        *fb = 1.0f - db;
        break;
    case Blend::SrcAlphaSaturated: {
        float f = std::min(sa, 1.0f - da);
        *fr = *fg = *fb = f;
        break;
    }
    }
}

} // namespace

int FakeDevice::bytes_per_pixel(Format f) {
    switch (f) {
    case Format::R8:
        return 1;
    case Format::Depth32F:
        return 4;
    default:
        return 4;
    }
}
FakeDevice::Tex *FakeDevice::tex(Texture t) {
    auto it = textures_.find(t.id);
    return it == textures_.end() ? nullptr : &it->second;
}

Texture FakeDevice::create_texture(const TextureDesc &desc) {
    std::lock_guard lock(mutex_);
    if (desc.width <= 0 || desc.height <= 0)
        return {};
    if (fail_allocations_ > 0) {
        --fail_allocations_;
        return {};
    }
    Tex t;
    t.desc = desc;
    int w = desc.width, h = desc.height;
    for (int level = 0; level < std::max(1, desc.mip_levels); ++level) {
        t.levels.emplace_back(size_t(w) * h * bytes_per_pixel(desc.format), 0);
        w = std::max(1, w / 2);
        h = std::max(1, h / 2);
    }
    uint64_t id = next_id_++;
    textures_[id] = std::move(t);
    return {id};
}
bool FakeDevice::upload(Texture tex_handle, Region r, const void *bytes, int pitch, int level) {
    std::lock_guard lock(mutex_);
    Tex *t = tex(tex_handle);
    if (!t || level < 0 || level >= int(t->levels.size()) || !bytes)
        return false;
    int w = std::max(1, t->desc.width >> level), h = std::max(1, t->desc.height >> level);
    if (r.x < 0 || r.y < 0 || r.x + r.w > w || r.y + r.h > h)
        return false;
    const int bpp = bytes_per_pixel(t->desc.format);
    for (int y = 0; y < r.h; ++y)
        memcpy(&t->levels[level][(size_t(r.y + y) * w + r.x) * bpp],
               static_cast<const uint8_t *>(bytes) + size_t(y) * pitch, size_t(r.w) * bpp);
    return true;
}
bool FakeDevice::readback(Texture tex_handle, Region r, void *bytes, int pitch) {
    std::lock_guard lock(mutex_);
    Tex *t = tex(tex_handle);
    if (!t || !bytes || r.x < 0 || r.y < 0 || r.x + r.w > t->desc.width ||
        r.y + r.h > t->desc.height)
        return false;
    const int bpp = bytes_per_pixel(t->desc.format);
    for (int y = 0; y < r.h; ++y)
        memcpy(static_cast<uint8_t *>(bytes) + size_t(y) * pitch,
               &t->levels[0][(size_t(r.y + y) * t->desc.width + r.x) * bpp], size_t(r.w) * bpp);
    return true;
}
void FakeDevice::destroy(Texture t) {
    std::lock_guard lock(mutex_);
    textures_.erase(t.id);
}
TextureDesc FakeDevice::describe(Texture t) {
    std::lock_guard lock(mutex_);
    Tex *p = tex(t);
    return p ? p->desc : TextureDesc{};
}
uint64_t FakeDevice::allocated_bytes(Texture t) {
    std::lock_guard lock(mutex_);
    Tex *p = tex(t);
    uint64_t total = 0;
    if (p)
        for (auto &level : p->levels)
            total += level.size();
    return total;
}

Buffer FakeDevice::create_buffer(uint64_t bytes, const void *contents) {
    std::lock_guard lock(mutex_);
    Buf b;
    b.bytes.assign(bytes, 0);
    if (contents)
        memcpy(b.bytes.data(), contents, bytes);
    uint64_t id = next_id_++;
    buffers_[id] = std::move(b);
    return {id};
}
void FakeDevice::update(Buffer b, uint64_t offset, const void *bytes, uint64_t count) {
    std::lock_guard lock(mutex_);
    auto it = buffers_.find(b.id);
    if (it != buffers_.end() && offset + count <= it->second.bytes.size())
        memcpy(it->second.bytes.data() + offset, bytes, count);
}
const void *FakeDevice::map_read(Buffer b) {
    std::lock_guard lock(mutex_);
    auto it = buffers_.find(b.id);
    return it == buffers_.end() ? nullptr : it->second.bytes.data();
}
uint64_t FakeDevice::buffer_bytes(Buffer b) {
    std::lock_guard lock(mutex_);
    auto it = buffers_.find(b.id);
    return it == buffers_.end() ? 0 : it->second.bytes.size();
}
void FakeDevice::destroy(Buffer b) {
    std::lock_guard lock(mutex_);
    buffers_.erase(b.id);
}

Pipeline FakeDevice::render_pipeline(const std::string &shader, const RenderState &state) {
    std::lock_guard lock(mutex_);
    auto &by_key = render_pipelines_[shader];
    auto it = by_key.find(state.key());
    if (it != by_key.end())
        return it->second;
    Pipeline p{next_id_++};
    by_key[state.key()] = p;
    pipeline_info_[p.id] = PipeInfo{shader, state, false};
    return p;
}
Pipeline FakeDevice::compute_pipeline(const std::string &shader) {
    std::lock_guard lock(mutex_);
    auto it = compute_pipelines_.find(shader);
    if (it != compute_pipelines_.end())
        return it->second;
    Pipeline p{next_id_++};
    compute_pipelines_[shader] = p;
    pipeline_info_[p.id] = PipeInfo{shader, RenderState{}, true};
    return p;
}
int FakeDevice::thread_execution_width(Pipeline) {
    return 32;
}

CommandBuffer FakeDevice::begin() {
    std::lock_guard lock(mutex_);
    uint64_t id = next_id_++;
    commands_[id] = Cmd{};
    return {id};
}
void FakeDevice::begin_render_pass(CommandBuffer cb, const RenderPass &pass) {
    std::lock_guard lock(mutex_);
    auto &c = commands_[cb.id];
    c.pass = pass;
    c.in_pass = true;
    for (int i = 0; i < pass.color_count; ++i) {
        Tex *t = tex(pass.color[i].texture);
        if (!t || pass.color[i].load != Load::Clear)
            continue;
        if (t->desc.format == Format::R8) {
            uint8_t v = uint8_t(std::clamp(pass.color[i].clear[0], 0.0f, 1.0f) * 255.0f + 0.5f);
            memset(t->levels[0].data(), v, t->levels[0].size());
            continue;
        }
        const int bpp = bytes_per_pixel(t->desc.format);
        uint8_t px[4] = {0, 0, 0, 0};
        if (t->desc.format == Format::BGRA8) {
            px[0] = uint8_t(std::clamp(pass.color[i].clear[2], 0.0f, 1.0f) * 255.0f + 0.5f);
            px[1] = uint8_t(std::clamp(pass.color[i].clear[1], 0.0f, 1.0f) * 255.0f + 0.5f);
            px[2] = uint8_t(std::clamp(pass.color[i].clear[0], 0.0f, 1.0f) * 255.0f + 0.5f);
            px[3] = uint8_t(std::clamp(pass.color[i].clear[3], 0.0f, 1.0f) * 255.0f + 0.5f);
        } else {
            for (int k = 0; k < 4; ++k)
                px[k] = uint8_t(std::clamp(pass.color[i].clear[k], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        for (size_t at = 0; at + bpp <= t->levels[0].size(); at += bpp)
            memcpy(&t->levels[0][at], px, bpp);
    }
    if (pass.depth.texture && pass.depth.load == Load::Clear) {
        Tex *dt = tex(pass.depth.texture);
        if (dt && dt->desc.format == Format::Depth32F) {
            float clear_z = pass.depth.clear;
            float *zf = reinterpret_cast<float *>(dt->levels[0].data());
            size_t n = dt->levels[0].size() / sizeof(float);
            for (size_t i = 0; i < n; ++i)
                zf[i] = clear_z;
        }
    }
}
void FakeDevice::set_pipeline(CommandBuffer cb, Pipeline p) {
    std::lock_guard lock(mutex_);
    commands_[cb.id].pipeline = p;
}
void FakeDevice::set_depth(CommandBuffer cb, const DepthState &d) {
    std::lock_guard lock(mutex_);
    commands_[cb.id].depth_state = d;
}
void FakeDevice::set_cull(CommandBuffer cb, Cull c) {
    std::lock_guard lock(mutex_);
    commands_[cb.id].cull_mode = c;
}
void FakeDevice::set_viewport(CommandBuffer cb, const Viewport &v) {
    std::lock_guard lock(mutex_);
    commands_[cb.id].viewport = v;
    commands_[cb.id].viewport_set = true;
}
void FakeDevice::set_vertex_buffer(CommandBuffer cb, int slot, Buffer b, uint64_t offset) {
    std::lock_guard lock(mutex_);
    if (slot >= 0 && slot < 4) {
        commands_[cb.id].vertex_buffers[slot] = {b, offset};
        commands_[cb.id].stage_bytes[int(Stage::Vertex)][slot].clear();
    }
}
void FakeDevice::set_bytes(CommandBuffer cb, Stage stage, int slot, const void *bytes,
                           uint64_t count) {
    std::lock_guard lock(mutex_);
    int st = int(stage);
    if (st >= 0 && st < 3 && slot >= 0 && slot < 4) {
        auto &vec = commands_[cb.id].stage_bytes[st][slot];
        if (bytes && count > 0) {
            vec.resize(count);
            memcpy(vec.data(), bytes, count);
        } else {
            vec.clear();
        }
        if (stage == Stage::Vertex)
            commands_[cb.id].vertex_buffers[slot] = {};
    }
}
void FakeDevice::set_buffer(CommandBuffer cb, Stage stage, int slot, Buffer b, uint64_t offset) {
    std::lock_guard lock(mutex_);
    int st = int(stage);
    if (st >= 0 && st < 3 && slot >= 0 && slot < 4) {
        commands_[cb.id].stage_buffers[st][slot] = {b, offset};
        if (stage == Stage::Vertex)
            commands_[cb.id].vertex_buffers[slot] = {b, offset};
    }
}
void FakeDevice::set_texture(CommandBuffer cb, Stage stage, int slot, Texture t) {
    std::lock_guard lock(mutex_);
    int st = int(stage);
    if (st >= 0 && st < 3 && slot >= 0 && slot < 4)
        commands_[cb.id].stage_textures[st][slot] = t;
}
void FakeDevice::set_sampler(CommandBuffer cb, Stage stage, int slot, const SamplerState &s) {
    std::lock_guard lock(mutex_);
    int st = int(stage);
    if (st >= 0 && st < 3 && slot >= 0 && slot < 4)
        commands_[cb.id].stage_samplers[st][slot] = s;
}
void FakeDevice::draw(CommandBuffer cb, Primitive primitive, int first, int count) {
    std::lock_guard lock(mutex_);
    auto &c = commands_[cb.id];
    ++c.draws;
    if (!c.in_pass || count <= 0)
        return;
    auto pit = pipeline_info_.find(c.pipeline.id);
    if (pit == pipeline_info_.end())
        return;
    const std::string &shader = pit->second.shader;
    const RenderState &rstate = pit->second.state;

    if (shader == "surface_upload") {
        Tex *dst = tex(c.pass.color[0].texture);
        auto bit = buffers_.find(c.stage_buffers[int(Stage::Fragment)][0].buf.id);
        const auto &p_bytes = c.stage_bytes[int(Stage::Fragment)][1];
        const auto &pal_bytes = c.stage_bytes[int(Stage::Fragment)][2];
        if (!dst || dst->desc.format != Format::BGRA8 || bit == buffers_.end() ||
            p_bytes.size() < 80)
            return;
        const uint8_t *pixels =
            bit->second.bytes.data() + c.stage_buffers[int(Stage::Fragment)][0].offset;
        size_t pixels_len =
            bit->second.bytes.size() - c.stage_buffers[int(Stage::Fragment)][0].offset;
        const uint32_t *p = reinterpret_cast<const uint32_t *>(p_bytes.data());
        const uint32_t *palette =
            pal_bytes.size() >= 1024 ? reinterpret_cast<const uint32_t *>(pal_bytes.data()) : nullptr;
        uint32_t gw = p[0], gh = p[1], nw = p[2], nh = p[3];
        uint32_t pitch = p[4], bpp = p[5], has_pal = p[6];
        uint32_t rm = p[8], gm = p[9], bm = p[10];
        uint32_t rs = p[12], gs = p[13], bs = p[14];
        uint32_t rmax = p[16], gmax = p[17], bmax = p[18];
        uint32_t pel_bytes = (bpp == 8) ? 1u : (bpp <= 16 ? 2u : 4u);
        for (int y = 0; y < dst->desc.height; ++y) {
            for (int x = 0; x < dst->desc.width; ++x) {
                uint32_t gx = nw ? (uint32_t(x) * gw / nw) : 0;
                uint32_t gy = nh ? (uint32_t(y) * gh / nh) : 0;
                size_t off = size_t(gy) * pitch + size_t(gx) * pel_bytes;
                if (off + pel_bytes > pixels_len)
                    continue;
                uint32_t r = 0, g = 0, b = 0;
                if (bpp == 8) {
                    uint8_t idx = pixels[off];
                    uint32_t col = (has_pal && palette) ? palette[idx] : uint32_t(idx) * 0x010101u;
                    r = (col >> 16) & 255u;
                    g = (col >> 8) & 255u;
                    b = col & 255u;
                } else {
                    uint32_t val = uint32_t(pixels[off]) | (uint32_t(pixels[off + 1]) << 8);
                    if (bpp > 16)
                        val |= (uint32_t(pixels[off + 2]) << 16) | (uint32_t(pixels[off + 3]) << 24);
                    r = rmax ? (((val & rm) >> rs) * 255u / rmax) : 0u;
                    g = gmax ? (((val & gm) >> gs) * 255u / gmax) : 0u;
                    b = bmax ? (((val & bm) >> bs) * 255u / bmax) : 0u;
                }
                uint8_t *out = &dst->levels[0][(size_t(y) * dst->desc.width + x) * 4];
                out[0] = uint8_t(b);
                out[1] = uint8_t(g);
                out[2] = uint8_t(r);
                out[3] = 255;
            }
        }
        return;
    }

    if (shader == "compositor") {
        Tex *dst = tex(c.pass.color[0].texture);
        Tex *src = tex(c.stage_textures[int(Stage::Fragment)][0]);
        const auto &q_bytes = !c.stage_bytes[int(Stage::Fragment)][0].empty()
                                  ? c.stage_bytes[int(Stage::Fragment)][0]
                                  : c.stage_bytes[int(Stage::Vertex)][0];
        if (!dst || !src || q_bytes.size() < sizeof(CompositorQuad))
            return;
        CompositorQuad q;
        memcpy(&q, q_bytes.data(), sizeof(q));
        int x0 = std::max(0, int(std::floor(q.rect[0])));
        int y0 = std::max(0, int(std::floor(q.rect[1])));
        int x1 = std::min(dst->desc.width, int(std::ceil(q.rect[0] + q.rect[2])));
        int y1 = std::min(dst->desc.height, int(std::ceil(q.rect[1] + q.rect[3])));
        if (q.rect[2] <= 0.0f || q.rect[3] <= 0.0f)
            return;
        SamplerState nearest;
        nearest.u = Address::ClampToEdge;
        nearest.v = Address::ClampToEdge;
        nearest.mag = Filter::Nearest;
        nearest.min = Filter::Nearest;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                float tx = (float(x) + 0.5f - q.rect[0]) / q.rect[2];
                float ty = (float(y) + 0.5f - q.rect[1]) / q.rect[3];
                if (tx < 0.0f || tx > 1.0f || ty < 0.0f || ty > 1.0f)
                    continue;
                float u = q.uv[0] + tx * q.uv[2];
                float v = q.uv[1] + ty * q.uv[3];
                float sr, sg, sb, sa;
                sample_texture(src->levels[0].data(), src->desc.format, src->desc.width,
                               src->desc.height, u, v, nearest, &sr, &sg, &sb, &sa);
                if (q.opaque)
                    sa = 1.0f;
                uint8_t *out = &dst->levels[0][(size_t(y) * dst->desc.width + x) * 4];
                if (dst->desc.format == Format::BGRA8) {
                    out[0] = uint8_t(std::clamp(sb, 0.0f, 1.0f) * 255.0f + 0.5f);
                    out[1] = uint8_t(std::clamp(sg, 0.0f, 1.0f) * 255.0f + 0.5f);
                    out[2] = uint8_t(std::clamp(sr, 0.0f, 1.0f) * 255.0f + 0.5f);
                    out[3] = uint8_t(std::clamp(sa, 0.0f, 1.0f) * 255.0f + 0.5f);
                } else {
                    out[0] = uint8_t(std::clamp(sr, 0.0f, 1.0f) * 255.0f + 0.5f);
                    out[1] = uint8_t(std::clamp(sg, 0.0f, 1.0f) * 255.0f + 0.5f);
                    out[2] = uint8_t(std::clamp(sb, 0.0f, 1.0f) * 255.0f + 0.5f);
                    out[3] = uint8_t(std::clamp(sa, 0.0f, 1.0f) * 255.0f + 0.5f);
                }
            }
        }
        return;
    }

    if (shader != "d3d")
        return;

    Tex *color_target = tex(c.pass.color[0].texture);
    if (!color_target || color_target->desc.format != Format::BGRA8)
        return;
    Tex *cov_target = (c.pass.color_count > 1) ? tex(c.pass.color[1].texture) : nullptr;
    Tex *depth_target = c.pass.depth.texture ? tex(c.pass.depth.texture) : nullptr;

    const uint8_t *vbytes = nullptr;
    size_t vbytes_len = 0;
    if (!c.stage_bytes[int(Stage::Vertex)][0].empty()) {
        vbytes = c.stage_bytes[int(Stage::Vertex)][0].data();
        vbytes_len = c.stage_bytes[int(Stage::Vertex)][0].size();
    } else if (c.vertex_buffers[0].buf.id) {
        auto bit = buffers_.find(c.vertex_buffers[0].buf.id);
        if (bit != buffers_.end() && c.vertex_buffers[0].offset < bit->second.bytes.size()) {
            vbytes = bit->second.bytes.data() + c.vertex_buffers[0].offset;
            vbytes_len = bit->second.bytes.size() - c.vertex_buffers[0].offset;
        }
    }
    if (!vbytes || size_t(first + count) * sizeof(HVertex) > vbytes_len)
        return;

    const auto &ubytes = !c.stage_bytes[int(Stage::Fragment)][1].empty()
                             ? c.stage_bytes[int(Stage::Fragment)][1]
                             : c.stage_bytes[int(Stage::Vertex)][1];
    if (ubytes.size() < sizeof(D3DUniforms))
        return;
    D3DUniforms u;
    memcpy(&u, ubytes.data(), sizeof(u));

    Tex *tex0 = tex(c.stage_textures[int(Stage::Fragment)][0]);
    const SamplerState &samp0 = c.stage_samplers[int(Stage::Fragment)][0];
    Viewport vp = c.viewport_set ? c.viewport
                                 : Viewport{0.0,
                                            0.0,
                                            double(color_target->desc.width),
                                            double(color_target->desc.height),
                                            0.0,
                                            1.0};

    struct VOut {
        float cx, cy, cz, cw;
        float sx, sy, sz, inv_w;
        float u, v;
        float r, g, b, a;
        float sr, sg, sb, sa;
        float fogdist;
    };

    const HVertex *in_verts = reinterpret_cast<const HVertex *>(vbytes);
    std::vector<VOut> vout(count);
    for (int i = 0; i < count; ++i) {
        const HVertex &s = in_verts[first + i];
        VOut &o = vout[i];
        if (u.pretransformed) {
            o.cx = s.x;
            o.cy = s.y;
            o.cz = s.z;
            o.cw = s.w;
        } else {
            o.cx = u.mvp[0] * s.x + u.mvp[4] * s.y + u.mvp[8] * s.z + u.mvp[12];
            o.cy = u.mvp[1] * s.x + u.mvp[5] * s.y + u.mvp[9] * s.z + u.mvp[13];
            o.cz = u.mvp[2] * s.x + u.mvp[6] * s.y + u.mvp[10] * s.z + u.mvp[14];
            o.cw = u.mvp[3] * s.x + u.mvp[7] * s.y + u.mvp[11] * s.z + u.mvp[15];
        }
        o.inv_w = (std::abs(o.cw) > 1e-7f) ? (1.0f / o.cw) : 1.0f;
        float ndc_x = o.cx * o.inv_w;
        float ndc_y = o.cy * o.inv_w;
        float ndc_z = o.cz * o.inv_w;
        o.sx = float(vp.x + (ndc_x + 1.0) * 0.5 * vp.w);
        o.sy = float(vp.y + (1.0 - ndc_y) * 0.5 * vp.h);
        o.sz = float(vp.near_z + ndc_z * (vp.far_z - vp.near_z));
        o.u = s.u;
        o.v = s.v;
        o.r = s.r;
        o.g = s.g;
        o.b = s.b;
        o.a = s.a;
        o.sr = s.sr;
        o.sg = s.sg;
        o.sb = s.sb;
        o.sa = s.sa;
        o.fogdist = std::abs(o.cw);
    }

    const int dst_w = color_target->desc.width;
    const int dst_h = color_target->desc.height;
    uint8_t *color_bytes = color_target->levels[0].data();
    uint8_t *cov_bytes =
        (cov_target && cov_target->desc.format == Format::R8 &&
         cov_target->desc.width == dst_w && cov_target->desc.height == dst_h)
            ? cov_target->levels[0].data()
            : nullptr;
    float *depth_floats =
        (depth_target && depth_target->desc.format == Format::Depth32F &&
         depth_target->desc.width == dst_w && depth_target->desc.height == dst_h)
            ? reinterpret_cast<float *>(depth_target->levels[0].data())
            : nullptr;

    auto shade_and_write = [&](int x, int y, float z, float tu, float tv, float r, float g, float b,
                               float a, float sr, float sg, float sb, float sa, float fogdist) {
        size_t pix_idx = size_t(y) * dst_w + x;
        if (depth_floats && !depth_pass(z, depth_floats[pix_idx], c.depth_state.compare))
            return;
        float cr = r, cg = g, cb_col = b, ca = a;
        if (u.textured != 0 && tex0 && !tex0->levels.empty()) {
            float tr, tg, tb, ta;
            sample_texture(tex0->levels[0].data(), tex0->desc.format, tex0->desc.width,
                           tex0->desc.height, tu, tv, samp0, &tr, &tg, &tb, &ta);
            switch (u.texblend) {
            case 1:
            case 7: // DECAL, COPY
                cr = tr;
                cg = tg;
                cb_col = tb;
                ca = ta;
                break;
            case 2: // MODULATE
                cr = tr * r;
                cg = tg * g;
                cb_col = tb * b;
                ca = (u.texture_has_alpha != 0) ? ta : a;
                break;
            case 3: // DECALALPHA
                cr = r + (tr - r) * ta;
                cg = g + (tg - g) * ta;
                cb_col = b + (tb - b) * ta;
                ca = a;
                break;
            case 5: // DECALMASK
                cr = tr;
                cg = tg;
                cb_col = tb;
                ca = a;
                break;
            case 8: // ADD
                cr = std::clamp(tr + r, 0.0f, 1.0f);
                cg = std::clamp(tg + g, 0.0f, 1.0f);
                cb_col = std::clamp(tb + b, 0.0f, 1.0f);
                ca = a;
                break;
            case 4: // MODULATEALPHA
                cr = tr * r;
                cg = tg * g;
                cb_col = tb * b;
                ca = ta * a;
                break;
            default:
                cr = tr * r;
                cg = tg * g;
                cb_col = tb * b;
                ca = (u.texture_has_alpha != 0) ? ta : a;
                break;
            }
        }
        if (u.specular != 0) {
            cr = std::clamp(cr + sr, 0.0f, 1.0f);
            cg = std::clamp(cg + sg, 0.0f, 1.0f);
            cb_col = std::clamp(cb_col + sb, 0.0f, 1.0f);
        }
        if (u.alphatest != 0) {
            bool pass = true;
            switch (u.alphafunc) {
            case 1:
                pass = false;
                break;
            case 2:
                pass = ca < u.alpharef;
                break;
            case 3:
                pass = std::abs(ca - u.alpharef) <= (0.5f / 255.0f);
                break;
            case 4:
                pass = ca <= u.alpharef;
                break;
            case 5:
                pass = ca > u.alpharef;
                break;
            case 6:
                pass = std::abs(ca - u.alpharef) > (0.5f / 255.0f);
                break;
            case 7:
                pass = ca >= u.alpharef;
                break;
            default:
                pass = true;
                break;
            }
            if (!pass)
                return;
        }
        if (u.fogmode != 0) {
            float f = 1.0f;
            switch (u.fogmode) {
            case 1:
                f = sa;
                break;
            case 2:
                f = std::exp(-u.fogdensity * fogdist);
                break;
            case 3: {
                float t = u.fogdensity * fogdist;
                f = std::exp(-t * t);
                break;
            }
            default:
                f = (u.fogend - fogdist) / std::max(u.fogend - u.fogstart, 1e-6f);
                break;
            }
            f = std::clamp(f, 0.0f, 1.0f);
            cr = u.fogr + (cr - u.fogr) * f;
            cg = u.fogg + (cg - u.fogg) * f;
            cb_col = u.fogb + (cb_col - u.fogb) * f;
        }
        if (depth_floats && c.depth_state.write)
            depth_floats[pix_idx] = z;
        if (!rstate.write_color)
            return;
        uint8_t *dst_px = color_bytes + pix_idx * 4;
        float out_r = cr, out_g = cg, out_b = cb_col, out_a = ca;
        if (rstate.blend_enabled) {
            if (rstate.src_rgb == Blend::SrcAlpha && rstate.dst_rgb == Blend::OneMinusSrcAlpha) {
                if (ca <= (0.5f / 255.0f))
                    return;
                if (ca >= (254.5f / 255.0f)) {
                    dst_px[0] = uint8_t( std::clamp(cb_col, 0.0f, 1.0f) * 255.0f + 0.5f);
                    dst_px[1] = uint8_t(std::clamp(cg, 0.0f, 1.0f) * 255.0f + 0.5f);
                    dst_px[2] = uint8_t(std::clamp(cr, 0.0f, 1.0f) * 255.0f + 0.5f);
                    dst_px[3] = 255;
                    if (cov_bytes)
                        cov_bytes[pix_idx] = 255;
                    return;
                }
                float db = dst_px[0] * (1.0f / 255.0f);
                float dg = dst_px[1] * (1.0f / 255.0f);
                float dr = dst_px[2] * (1.0f / 255.0f);
                float da = dst_px[3] * (1.0f / 255.0f);
                out_r = std::clamp(dr + (cr - dr) * ca, 0.0f, 1.0f);
                out_g = std::clamp(dg + (cg - dg) * ca, 0.0f, 1.0f);
                out_b = std::clamp(db + (cb_col - db) * ca, 0.0f, 1.0f);
                out_a = std::clamp(da + (ca - da) * ca, 0.0f, 1.0f);
            } else {
                float db = dst_px[0] * (1.0f / 255.0f);
                float dg = dst_px[1] * (1.0f / 255.0f);
                float dr = dst_px[2] * (1.0f / 255.0f);
                float da = dst_px[3] * (1.0f / 255.0f);
                float srf, sgf, sbf, drf, dgf, dbf;
                eval_blend_factor(rstate.src_rgb, cr, cg, cb_col, ca, dr, dg, db, da, &srf, &sgf, &sbf);
                eval_blend_factor(rstate.dst_rgb, cr, cg, cb_col, ca, dr, dg, db, da, &drf, &dgf, &dbf);
                float saf_r, saf_g, saf_b, daf_r, daf_g, daf_b;
                eval_blend_factor(rstate.src_alpha, cr, cg, cb_col, ca, dr, dg, db, da, &saf_r, &saf_g,
                                  &saf_b);
                eval_blend_factor(rstate.dst_alpha, cr, cg, cb_col, ca, dr, dg, db, da, &daf_r, &daf_g,
                                  &daf_b);
                out_r = std::clamp(cr * srf + dr * drf, 0.0f, 1.0f);
                out_g = std::clamp(cg * sgf + dg * dgf, 0.0f, 1.0f);
                out_b = std::clamp(cb_col * sbf + db * dbf, 0.0f, 1.0f);
                out_a = std::clamp(ca * saf_r + da * daf_r, 0.0f, 1.0f);
            }
        } else {
            out_r = std::clamp(out_r, 0.0f, 1.0f);
            out_g = std::clamp(out_g, 0.0f, 1.0f);
            out_b = std::clamp(out_b, 0.0f, 1.0f);
            out_a = std::clamp(out_a, 0.0f, 1.0f);
        }
        dst_px[0] = uint8_t(out_b * 255.0f + 0.5f);
        dst_px[1] = uint8_t(out_g * 255.0f + 0.5f);
        dst_px[2] = uint8_t(out_r * 255.0f + 0.5f);
        dst_px[3] = uint8_t(out_a * 255.0f + 0.5f);
        if (cov_bytes)
            cov_bytes[pix_idx] = 255;
    };

    auto raster_triangle = [&](VOut v0, VOut v1, VOut v2) {
        if (!u.pretransformed && (v0.cw <= 1e-4f || v1.cw <= 1e-4f || v2.cw <= 1e-4f))
            return;
        float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
        if (std::abs(area) < 1e-5f)
            return;
        if (c.cull_mode == Cull::Front && area > 0.0f)
            return;
        if (c.cull_mode == Cull::Back && area < 0.0f)
            return;
        if (area < 0.0f) {
            std::swap(v1, v2);
            area = -area;
        }
        int vp_x0 = std::max(0, static_cast<int>(std::floor(vp.x)));
        int vp_y0 = std::max(0, static_cast<int>(std::floor(vp.y)));
        int vp_x1 = std::min(dst_w - 1, static_cast<int>(std::ceil(vp.x + vp.w)) - 1);
        int vp_y1 = std::min(dst_h - 1, static_cast<int>(std::ceil(vp.y + vp.h)) - 1);
        int min_x = std::max(vp_x0, static_cast<int>(std::floor(std::min({v0.sx, v1.sx, v2.sx}))));
        int max_x =
            std::min(vp_x1, static_cast<int>(std::ceil(std::max({v0.sx, v1.sx, v2.sx}))));
        int min_y = std::max(vp_y0, static_cast<int>(std::floor(std::min({v0.sy, v1.sy, v2.sy}))));
        int max_y =
            std::min(vp_y1, static_cast<int>(std::ceil(std::max({v0.sy, v1.sy, v2.sy}))));
        if (min_x > max_x || min_y > max_y)
            return;

        float dx12 = v2.sx - v1.sx, dy12 = v2.sy - v1.sy;
        float dx20 = v0.sx - v2.sx, dy20 = v0.sy - v2.sy;
        float dx01 = v1.sx - v0.sx, dy01 = v1.sy - v0.sy;
        bool tl0 = (dy12 < 0.0f) || (dy12 == 0.0f && dx12 > 0.0f);
        bool tl1 = (dy20 < 0.0f) || (dy20 == 0.0f && dx20 > 0.0f);
        bool tl2 = (dy01 < 0.0f) || (dy01 == 0.0f && dx01 > 0.0f);
        float inv_area = 1.0f / area;
        const bool ortho_rhw =
            std::abs(v0.inv_w - 1.0f) < 1e-5f &&
            std::abs(v1.inv_w - 1.0f) < 1e-5f &&
            std::abs(v2.inv_w - 1.0f) < 1e-5f;
        const bool const_color =
            v0.r == v1.r && v1.r == v2.r && v0.g == v1.g && v1.g == v2.g &&
            v0.b == v1.b && v1.b == v2.b && v0.a == v1.a && v1.a == v2.a;
        const bool need_spec = (u.specular != 0);
        const bool need_fog = (u.fogmode != 0);
        const bool fast_sprite_2d =
            ortho_rhw && const_color && !depth_floats && !need_spec && !need_fog &&
            u.alphatest == 0 && u.textured != 0 && tex0 && !tex0->levels.empty() &&
            tex0->desc.format == Format::RGBA8 &&
            samp0.min == Filter::Nearest && samp0.mag == Filter::Nearest &&
            (samp0.u == Address::ClampToEdge || samp0.u == Address::ClampToBorder) &&
            (samp0.v == Address::ClampToEdge || samp0.v == Address::ClampToBorder) &&
            rstate.write_color && rstate.blend_enabled &&
            rstate.src_rgb == Blend::SrcAlpha && rstate.dst_rgb == Blend::OneMinusSrcAlpha &&
            (u.texblend == 4 || u.texblend == 2 || u.texblend == 0);

        if (fast_sprite_2d) {
            const uint8_t *tbytes = tex0->levels[0].data();
            const int tw = tex0->desc.width;
            const int th = tex0->desc.height;
            const float ftw = float(tw), fth = float(th);
            const uint32_t vr8 = uint32_t(std::clamp(v0.r, 0.0f, 1.0f) * 255.0f + 0.5f);
            const uint32_t vg8 = uint32_t(std::clamp(v0.g, 0.0f, 1.0f) * 255.0f + 0.5f);
            const uint32_t vb8 = uint32_t(std::clamp(v0.b, 0.0f, 1.0f) * 255.0f + 0.5f);
            const uint32_t va8 = uint32_t(std::clamp(v0.a, 0.0f, 1.0f) * 255.0f + 0.5f);
            const bool white_vcol = (vr8 == 255 && vg8 == 255 && vb8 == 255);
            const bool mod_alpha = (u.texblend == 4) || (u.texture_has_alpha == 0);
            const float db0_dx = -dy12 * inv_area;
            const float db1_dx = -dy20 * inv_area;
            const float db2_dx = -dy01 * inv_area;
            const float du_dx = db0_dx * v0.u + db1_dx * v1.u + db2_dx * v2.u;
            const float dv_dx = db0_dx * v0.v + db1_dx * v1.v + db2_dx * v2.v;

            for (int y = min_y; y <= max_y; ++y) {
                float py = float(y) + 0.5f;
                float px0 = float(min_x) + 0.5f;
                float w0 = dx12 * (py - v1.sy) - dy12 * (px0 - v1.sx);
                float w1 = dx20 * (py - v2.sy) - dy20 * (px0 - v2.sx);
                float w2 = dx01 * (py - v0.sy) - dy01 * (px0 - v0.sx);
                float b0 = w0 * inv_area, b1 = w1 * inv_area, b2 = w2 * inv_area;
                float tu = b0 * v0.u + b1 * v1.u + b2 * v2.u;
                float tv = b0 * v0.v + b1 * v1.v + b2 * v2.v;
                size_t row_off = size_t(y) * dst_w;
                for (int x = min_x; x <= max_x; ++x, w0 -= dy12, w1 -= dy20, w2 -= dy01, tu += du_dx, tv += dv_dx) {
                    if (!((w0 > 0.0f || (w0 == 0.0f && tl0)) &&
                          (w1 > 0.0f || (w1 == 0.0f && tl1)) &&
                          (w2 > 0.0f || (w2 == 0.0f && tl2))))
                        continue;
                    int ix = int(tu * ftw);
                    int iy = int(tv * fth);
                    if (ix < 0) ix = 0; else if (ix >= tw) ix = tw - 1;
                    if (iy < 0) iy = 0; else if (iy >= th) iy = th - 1;
                    const uint8_t *tp = tbytes + (size_t(iy) * tw + ix) * 4;
                    uint32_t ta = tp[3];
                    uint32_t ca = mod_alpha ? ((ta * va8 + 127u) >> 8) : (u.texture_has_alpha ? ta : va8);
                    if (ca == 0)
                        continue;
                    uint32_t cr = white_vcol ? tp[0] : ((tp[0] * vr8 + 127u) >> 8);
                    uint32_t cg = white_vcol ? tp[1] : ((tp[1] * vg8 + 127u) >> 8);
                    uint32_t cb_c = white_vcol ? tp[2] : ((tp[2] * vb8 + 127u) >> 8);
                    size_t pix_idx = row_off + x;
                    uint8_t *dst_px = color_bytes + pix_idx * 4;
                    if (ca >= 255u) {
                        dst_px[0] = uint8_t(cb_c);
                        dst_px[1] = uint8_t(cg);
                        dst_px[2] = uint8_t(cr);
                        dst_px[3] = 255u;
                    } else {
                        uint32_t inv_a = 255u - ca;
                        dst_px[0] = uint8_t((dst_px[0] * inv_a + cb_c * ca + 127u) >> 8);
                        dst_px[1] = uint8_t((dst_px[1] * inv_a + cg * ca + 127u) >> 8);
                        dst_px[2] = uint8_t((dst_px[2] * inv_a + cr * ca + 127u) >> 8);
                        dst_px[3] = 255u;
                    }
                    if (cov_bytes)
                        cov_bytes[pix_idx] = 255u;
                }
            }
            return;
        }

        for (int y = min_y; y <= max_y; ++y) {
            float py = float(y) + 0.5f;
            float px0 = float(min_x) + 0.5f;
            float w0_row = dx12 * (py - v1.sy) - dy12 * (px0 - v1.sx);
            float w1_row = dx20 * (py - v2.sy) - dy20 * (px0 - v2.sx);
            float w2_row = dx01 * (py - v0.sy) - dy01 * (px0 - v0.sx);
            for (int x = min_x; x <= max_x; ++x, w0_row -= dy12, w1_row -= dy20, w2_row -= dy01) {
                float w0 = w0_row, w1 = w1_row, w2 = w2_row;
                if (!((w0 > 0.0f || (w0 == 0.0f && tl0)) && (w1 > 0.0f || (w1 == 0.0f && tl1)) &&
                      (w2 > 0.0f || (w2 == 0.0f && tl2))))
                    continue;
                float b0 = w0 * inv_area;
                float b1 = w1 * inv_area;
                float b2 = w2 * inv_area;
                float z = b0 * v0.sz + b1 * v1.sz + b2 * v2.sz;
                float p0 = b0, p1 = b1, p2 = b2;
                if (!ortho_rhw) {
                    p0 = b0 * v0.inv_w;
                    p1 = b1 * v1.inv_w;
                    p2 = b2 * v2.inv_w;
                    float p_sum = p0 + p1 + p2;
                    float inv_p = (std::abs(p_sum) > 1e-8f) ? (1.0f / p_sum) : 1.0f;
                    p0 *= inv_p;
                    p1 *= inv_p;
                    p2 *= inv_p;
                }
                float cr = const_color ? v0.r : (p0 * v0.r + p1 * v1.r + p2 * v2.r);
                float cg = const_color ? v0.g : (p0 * v0.g + p1 * v1.g + p2 * v2.g);
                float cb_col = const_color ? v0.b : (p0 * v0.b + p1 * v1.b + p2 * v2.b);
                float ca = const_color ? v0.a : (p0 * v0.a + p1 * v1.a + p2 * v2.a);
                float sr = need_spec ? (p0 * v0.sr + p1 * v1.sr + p2 * v2.sr) : 0.0f;
                float sg = need_spec ? (p0 * v0.sg + p1 * v1.sg + p2 * v2.sg) : 0.0f;
                float sb = need_spec ? (p0 * v0.sb + p1 * v1.sb + p2 * v2.sb) : 0.0f;
                float sa = need_fog ? (p0 * v0.sa + p1 * v1.sa + p2 * v2.sa) : 0.0f;
                float fogd = need_fog ? (p0 * v0.fogdist + p1 * v1.fogdist + p2 * v2.fogdist) : 0.0f;
                shade_and_write(x, y, z, p0 * v0.u + p1 * v1.u + p2 * v2.u,
                                p0 * v0.v + p1 * v1.v + p2 * v2.v,
                                cr, cg, cb_col, ca, sr, sg, sb, sa, fogd);
            }
        }
    };

    if (primitive == Primitive::Triangles) {
        for (int i = 0; i + 2 < count; i += 3)
            raster_triangle(vout[i], vout[i + 1], vout[i + 2]);
    } else if (primitive == Primitive::TriangleStrip) {
        for (int i = 0; i + 2 < count; ++i) {
            if (i & 1)
                raster_triangle(vout[i + 1], vout[i], vout[i + 2]);
            else
                raster_triangle(vout[i], vout[i + 1], vout[i + 2]);
        }
    } else if (primitive == Primitive::Lines) {
        for (int i = 0; i + 1 < count; i += 2) {
            const VOut &a = vout[i], &b = vout[i + 1];
            float dx = b.sx - a.sx, dy = b.sy - a.sy;
            int steps = static_cast<int>(std::ceil(std::max(std::abs(dx), std::abs(dy))));
            for (int s = 0; s < steps; ++s) {
                float t = float(s) / float(steps);
                int x = static_cast<int>(std::floor(a.sx + dx * t));
                int y = static_cast<int>(std::floor(a.sy + dy * t));
                if (x < 0 || x >= dst_w || y < 0 || y >= dst_h)
                    continue;
                shade_and_write(x, y, a.sz + (b.sz - a.sz) * t, a.u + (b.u - a.u) * t,
                                a.v + (b.v - a.v) * t, a.r + (b.r - a.r) * t,
                                a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t,
                                a.a + (b.a - a.a) * t, a.sr + (b.sr - a.sr) * t,
                                a.sg + (b.sg - a.sg) * t, a.sb + (b.sb - a.sb) * t,
                                a.sa + (b.sa - a.sa) * t,
                                a.fogdist + (b.fogdist - a.fogdist) * t);
            }
        }
    } else if (primitive == Primitive::Points) {
        for (int i = 0; i < count; ++i) {
            const VOut &a = vout[i];
            int x = static_cast<int>(std::floor(a.sx));
            int y = static_cast<int>(std::floor(a.sy));
            if (x >= 0 && x < dst_w && y >= 0 && y < dst_h)
                shade_and_write(x, y, a.sz, a.u, a.v, a.r, a.g, a.b, a.a, a.sr, a.sg, a.sb, a.sa,
                                a.fogdist);
        }
    }
}
void FakeDevice::end_render_pass(CommandBuffer cb) {
    std::lock_guard lock(mutex_);
    commands_[cb.id].in_pass = false;
}
void FakeDevice::begin_compute_pass(CommandBuffer) {}
void FakeDevice::dispatch_threads(CommandBuffer cb, int tx, int ty, int, int) {
    std::lock_guard lock(mutex_);
    auto &c = commands_[cb.id];
    ++c.dispatches;
    auto pit = pipeline_info_.find(c.pipeline.id);
    if (pit == pipeline_info_.end())
        return;
    const std::string &shader = pit->second.shader;
    if (shader == "guest_readback" || shader == "guest_readback_fused") {
        Tex *color = tex(c.stage_textures[int(Stage::Compute)][0]);
        Tex *coverage = tex(c.stage_textures[int(Stage::Compute)][1]);
        auto out_it = buffers_.find(c.stage_buffers[int(Stage::Compute)][0].buf.id);
        const auto &p_bytes = c.stage_bytes[int(Stage::Compute)][1];
        if (!color || !coverage || out_it == buffers_.end() || p_bytes.size() < 48)
            return;
        const uint32_t *p = reinterpret_cast<const uint32_t *>(p_bytes.data());
        uint32_t x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3];
        uint32_t native_w = p[4], native_h = p[5], guest_w = p[6], guest_h = p[7];
        uint32_t out_offset = p[8], lim_x = p[9], lim_y = p[10];
        uint32_t span_x = x1 > x0 ? (x1 - x0) : 0;
        uint32_t span_y = y1 > y0 ? (y1 - y0) : 0;
        uint64_t buf_off = c.stage_buffers[int(Stage::Compute)][0].offset;
        if (buf_off >= out_it->second.bytes.size())
            return;
        uint32_t *output = reinterpret_cast<uint32_t *>(out_it->second.bytes.data() + buf_off);
        size_t max_u32 = (out_it->second.bytes.size() - buf_off) / sizeof(uint32_t);
        bool fused = (shader == "guest_readback_fused");
        for (uint32_t uy = 0; uy < span_y && int(uy) < ty; ++uy) {
            for (uint32_t ux = 0; ux < span_x && int(ux) < tx; ++ux) {
                uint32_t gx = x0 + ux, gy = y0 + uy;
                uint32_t px = guest_w ? ((2 * gx + 1) * native_w) / (2 * guest_w) : 0;
                uint32_t py = guest_h ? ((2 * gy + 1) * native_h) / (2 * guest_h) : 0;
                if (lim_x > 0)
                    px = std::min(px, lim_x - 1);
                if (lim_y > 0)
                    py = std::min(py, lim_y - 1);
                px = std::min<uint32_t>(px, std::max(0, color->desc.width - 1));
                py = std::min<uint32_t>(py, std::max(0, color->desc.height - 1));
                const uint8_t *bgra =
                    &color->levels[0][(size_t(py) * color->desc.width + px) * 4];
                uint32_t b = bgra[0], g = bgra[1], r = bgra[2];
                uint32_t cov_px = std::min<uint32_t>(px, std::max(0, coverage->desc.width - 1));
                uint32_t cov_py = std::min<uint32_t>(py, std::max(0, coverage->desc.height - 1));
                uint32_t covered =
                    coverage->levels[0][size_t(cov_py) * coverage->desc.width + cov_px] > 0 ? 1u
                                                                                            : 0u;
                uint32_t lit = (b > 8 || g > 8 || r > 8) ? 1u : 0u;
                size_t idx = size_t(out_offset + uy * span_x + ux) * 2;
                if (idx + 1 < max_u32) {
                    output[idx] = b | (g << 8) | (r << 16) | (covered << 24);
                    output[idx + 1] = fused ? lit : 0u;
                }
            }
        }
    }
}
void FakeDevice::dispatch_groups(CommandBuffer cb, int, int, int, int) {
    std::lock_guard lock(mutex_);
    ++commands_[cb.id].dispatches;
}
void FakeDevice::end_compute_pass(CommandBuffer) {}
void FakeDevice::blit(CommandBuffer, Texture src, Region r, Texture dst, int dx, int dy) {
    std::lock_guard lock(mutex_);
    Tex *s = tex(src), *d = tex(dst);
    if (!s || !d || s->desc.format != d->desc.format)
        return;
    const int bpp = bytes_per_pixel(s->desc.format);
    for (int y = 0; y < r.h; ++y) {
        if (r.y + y >= s->desc.height || dy + y >= d->desc.height)
            break;
        int w = std::min({r.w, s->desc.width - r.x, d->desc.width - dx});
        if (w <= 0)
            break;
        memcpy(&d->levels[0][(size_t(dy + y) * d->desc.width + dx) * bpp],
               &s->levels[0][(size_t(r.y + y) * s->desc.width + r.x) * bpp], size_t(w) * bpp);
    }
}
void FakeDevice::copy_buffer_to_texture(CommandBuffer, Buffer src, uint64_t offset, int pitch,
                                        Texture dst, Region r) {
    std::lock_guard lock(mutex_);
    Tex *d = tex(dst);
    auto b = buffers_.find(src.id);
    if (!d || b == buffers_.end() || r.x < 0 || r.y < 0 || r.x + r.w > d->desc.width ||
        r.y + r.h > d->desc.height)
        return;
    const int bpp = bytes_per_pixel(d->desc.format);
    for (int y = 0; y < r.h; ++y) {
        const uint64_t at = offset + uint64_t(y) * pitch;
        if (at + uint64_t(r.w) * bpp > b->second.bytes.size())
            break;
        memcpy(&d->levels[0][(size_t(r.y + y) * d->desc.width + r.x) * bpp], &b->second.bytes[at],
               size_t(r.w) * bpp);
    }
}
void FakeDevice::copy_texture_to_buffer(CommandBuffer, Texture src, Region r, Buffer dst,
                                        uint64_t offset, int pitch) {
    std::lock_guard lock(mutex_);
    Tex *s = tex(src);
    auto b = buffers_.find(dst.id);
    if (!s || b == buffers_.end() || r.x < 0 || r.y < 0 || r.x + r.w > s->desc.width ||
        r.y + r.h > s->desc.height)
        return;
    const int bpp = bytes_per_pixel(s->desc.format);
    for (int y = 0; y < r.h; ++y) {
        const uint64_t at = offset + uint64_t(y) * pitch;
        if (at + uint64_t(r.w) * bpp > b->second.bytes.size())
            break;
        memcpy(&b->second.bytes[at], &s->levels[0][(size_t(r.y + y) * s->desc.width + r.x) * bpp],
               size_t(r.w) * bpp);
    }
}
void FakeDevice::generate_mipmaps(CommandBuffer, Texture t_handle) {
    std::lock_guard lock(mutex_);
    Tex *t = tex(t_handle);
    if (!t || t->levels.size() <= 1 || bytes_per_pixel(t->desc.format) != 4)
        return;
    int pw = t->desc.width, ph = t->desc.height;
    for (size_t level = 1; level < t->levels.size(); ++level) {
        int w = std::max(1, pw / 2), h = std::max(1, ph / 2);
        const uint8_t *src = t->levels[level - 1].data();
        uint8_t *dst = t->levels[level].data();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int x0 = std::min(pw - 1, x * 2), x1 = std::min(pw - 1, x * 2 + 1);
                int y0 = std::min(ph - 1, y * 2), y1 = std::min(ph - 1, y * 2 + 1);
                for (int c = 0; c < 4; ++c) {
                    uint32_t sum = uint32_t(src[(size_t(y0) * pw + x0) * 4 + c]) +
                                   uint32_t(src[(size_t(y0) * pw + x1) * 4 + c]) +
                                   uint32_t(src[(size_t(y1) * pw + x0) * 4 + c]) +
                                   uint32_t(src[(size_t(y1) * pw + x1) * 4 + c]);
                    dst[(size_t(y) * w + x) * 4 + c] = uint8_t((sum + 2) / 4);
                }
            }
        }
        pw = w;
        ph = h;
    }
}
void FakeDevice::on_complete(CommandBuffer cb, std::function<void(CommandStatus, double)> fn) {
    std::lock_guard lock(mutex_);
    commands_[cb.id].on_complete.push_back(std::move(fn));
}
void FakeDevice::commit(CommandBuffer cb) {
    std::vector<std::function<void(CommandStatus, double)>> run;
    std::function<void()> present;
    {
        std::lock_guard lock(mutex_);
        auto &c = commands_[cb.id];
        c.committed = true;
        committed_order_.push_back(cb.id);
        if (manual_completion_)
            return;
        run.swap(c.on_complete);
        present = std::move(c.deferred_present);
        while (committed_order_.size() > 64) {
            uint64_t old_id = committed_order_.front();
            committed_order_.erase(committed_order_.begin());
            commands_.erase(old_id);
        }
    }
    if (present)
        present();
    for (auto &fn : run)
        fn(CommandStatus::Completed, 0.0);
}
void FakeDevice::complete_all() {
    std::vector<std::function<void(CommandStatus, double)>> run;
    std::vector<std::function<void()>> presents;
    CommandStatus status;
    {
        std::lock_guard lock(mutex_);
        status = completion_status_;
        for (uint64_t id : committed_order_) {
            auto &c = commands_[id];
            for (auto &fn : c.on_complete)
                run.push_back(std::move(fn));
            c.on_complete.clear();
            if (c.deferred_present)
                presents.push_back(std::move(c.deferred_present));
        }
    }
    for (auto &p : presents)
        p();
    for (auto &fn : run)
        fn(status, 0.0);
}
void FakeDevice::wait(CommandBuffer) {}
CommandStatus FakeDevice::status(CommandBuffer cb) {
    std::lock_guard lock(mutex_);
    auto it = commands_.find(cb.id);
    if (it == commands_.end())
        return CommandStatus::Completed;
    return it->second.committed && !manual_completion_ ? CommandStatus::Completed
                                                       : CommandStatus::Pending;
}

Swapchain FakeDevice::create_swapchain(void *, int width, int height) {
    std::lock_guard lock(mutex_);
    if (width <= 0 || height <= 0)
        return {};
    uint64_t id = next_id_++;
    swapchains_[id] = Chain{width, height, Format::BGRA8, {}};
    return {id};
}
void FakeDevice::resize(Swapchain s, int width, int height) {
    std::lock_guard lock(mutex_);
    auto it = swapchains_.find(s.id);
    if (it != swapchains_.end()) {
        it->second.w = width;
        it->second.h = height;
    }
}
Format FakeDevice::swapchain_format(Swapchain s) {
    std::lock_guard lock(mutex_);
    auto it = swapchains_.find(s.id);
    return it == swapchains_.end() ? Format::BGRA8 : it->second.format;
}
Texture FakeDevice::acquire(Swapchain s) {
    int w, h;
    Format f;
    {
        std::lock_guard lock(mutex_);
        auto it = swapchains_.find(s.id);
        if (it == swapchains_.end())
            return {};
        w = it->second.w;
        h = it->second.h;
        f = it->second.format;
    }
    Texture t = create_texture({w, h, f, UsageRenderTarget | UsageCpu});
    std::lock_guard lock(mutex_);
    swapchains_[s.id].acquired.push_back(t);
    return t;
}
void FakeDevice::release_drawable(Swapchain, Texture t) {
    destroy(t);
}
void FakeDevice::present(CommandBuffer cb, Swapchain, Texture t, double min_duration,
                         std::function<void(double)> presented) {
    std::lock_guard lock(mutex_);
    last_min_duration_ = min_duration;
    last_presented_ = presented;
    auto self = this;
    commands_[cb.id].deferred_present = [self, presented, t] {
        double now;
        {
            std::lock_guard lock(self->mutex_);
            now = self->clock_;
        }
        if (presented)
            presented(now);
        self->destroy(t);
    };
}
void FakeDevice::fire_presented(double presented_seconds) {
    std::function<void(double)> fn;
    {
        std::lock_guard lock(mutex_);
        fn = last_presented_;
    }
    if (fn)
        fn(presented_seconds);
}
double FakeDevice::refresh_period(Swapchain) {
    return 1.0 / 60;
}
void FakeDevice::destroy(Swapchain s) {
    std::lock_guard lock(mutex_);
    swapchains_.erase(s.id);
}
double FakeDevice::now_seconds() {
    std::lock_guard lock(mutex_);
    return clock_;
}
void FakeDevice::advance_clock(double seconds) {
    std::lock_guard lock(mutex_);
    clock_ += seconds;
}
void FakeDevice::set_clock(double seconds) {
    std::lock_guard lock(mutex_);
    clock_ = seconds;
}
int FakeDevice::draws_recorded(CommandBuffer cb) const {
    std::lock_guard lock(mutex_);
    auto it = commands_.find(cb.id);
    return it == commands_.end() ? 0 : it->second.draws;
}
int FakeDevice::dispatches_recorded(CommandBuffer cb) const {
    std::lock_guard lock(mutex_);
    auto it = commands_.find(cb.id);
    return it == commands_.end() ? 0 : it->second.dispatches;
}
int FakeDevice::live_textures() const {
    std::lock_guard lock(mutex_);
    return int(textures_.size());
}

} // namespace gpu
