#pragma once
#include "../dx/host_api.h"
#include <cstdint>
#include <vector>

// DirectDraw uses four bytes of storage even for nominal 24-bit surfaces.
inline int texture_storage_bytes(int bpp) {
    return bpp == 8 ? 1 : bpp == 16 ? 2 : (bpp == 24 || bpp == 32) ? 4 : 0;
}
inline bool texture_layout_valid(const HostD3DTexture &t) {
    const int stride = texture_storage_bytes(t.bpp);
    return t.pixels && stride && t.width > 0 && t.height > 0 && t.width <= 4096 &&
           t.height <= 4096 && t.pitch >= int64_t(t.width) * stride &&
           uint64_t(t.pitch) * t.height <= 256ull * 1024 * 1024;
}
inline uint32_t texture_raw(const uint8_t *row, int x, int bpp) {
    const int n = texture_storage_bytes(bpp);
    row += size_t(x) * n;
    uint32_t v = row[0];
    if (n >= 2)
        v |= uint32_t(row[1]) << 8;
    if (n == 4)
        v |= (uint32_t(row[2]) << 16) | (uint32_t(row[3]) << 24);
    return v;
}
inline uint8_t texture_channel(uint32_t raw, uint32_t mask) {
    if (!mask)
        return 0;
    const unsigned shift = __builtin_ctz(mask);
    return uint8_t(uint64_t((raw & mask) >> shift) * 255 / (mask >> shift));
}
inline bool texture_decode_rgba(const HostD3DTexture &t, std::vector<uint8_t> &rgba,
                                bool *alpha = nullptr) {
    if (!texture_layout_valid(t))
        return false;
    rgba.resize(size_t(t.width) * t.height * 4);
    bool translucent = false;
    uint32_t rm = t.rmask, gm = t.gmask, bm = t.bmask;
    if (!(rm | gm | bm)) {
        if (t.bpp <= 16) {
            rm = 0xf800;
            gm = 0x07e0;
            bm = 0x001f;
        } else {
            rm = 0xff0000;
            gm = 0xff00;
            bm = 0xff;
        }
    }
    const uint8_t *base = static_cast<const uint8_t *>(t.pixels);
    uint32_t *dst32 = reinterpret_cast<uint32_t *>(rgba.data());
    const int w = t.width;
    const int h = t.height;
    const bool has_ck = t.has_colorkey;
    const uint32_t ck_lo = t.colorkey_lo;
    const uint32_t ck_hi = t.colorkey_hi;

    // Fast path 1: 32-bit BGRA8 / BGRX8 (0x00ff0000, 0x0000ff00, 0x000000ff)
    if (t.bpp == 32 && rm == 0x00ff0000u && gm == 0x0000ff00u && bm == 0x000000ffu &&
        (t.amask == 0xff000000u || t.amask == 0u)) {
        const uint32_t force_alpha = (t.amask == 0u) ? 0xff000000u : 0u;
        uint32_t alpha_and = 0xff000000u;
        if (!has_ck) {
            for (int y = 0; y < h; ++y) {
                const uint32_t *src_row =
                    reinterpret_cast<const uint32_t *>(base + size_t(y) * t.pitch);
                uint32_t *out_row = dst32 + size_t(y) * w;
                for (int x = 0; x < w; ++x) {
                    const uint32_t raw = src_row[x];
                    const uint32_t px = ((raw & 0xff00ff00u) | ((raw >> 16) & 0xffu) |
                                         ((raw & 0xffu) << 16)) |
                                        force_alpha;
                    out_row[x] = px;
                    alpha_and &= px;
                }
            }
        } else {
            for (int y = 0; y < h; ++y) {
                const uint32_t *src_row =
                    reinterpret_cast<const uint32_t *>(base + size_t(y) * t.pitch);
                uint32_t *out_row = dst32 + size_t(y) * w;
                for (int x = 0; x < w; ++x) {
                    const uint32_t raw = src_row[x];
                    uint32_t px = ((raw & 0xff00ff00u) | ((raw >> 16) & 0xffu) |
                                   ((raw & 0xffu) << 16)) |
                                  force_alpha;
                    if (raw >= ck_lo && raw <= ck_hi)
                        px &= 0x00ffffffu;
                    out_row[x] = px;
                    alpha_and &= px;
                }
            }
        }
        translucent = (alpha_and & 0xff000000u) != 0xff000000u;
        if (alpha)
            *alpha = translucent;
        return true;
    }

    // Fast path 2: 16-bit RGB565 (0xf800, 0x07e0, 0x001f, amask == 0)
    if (t.bpp == 16 && rm == 0xf800u && gm == 0x07e0u && bm == 0x001fu && t.amask == 0u) {
        static constexpr uint8_t lut5[32] = {
            0,   8,   16,  24,  32,  41,  49,  57,  65,  74,  82,  90,  98,  106, 115, 123,
            131, 139, 148, 156, 164, 172, 180, 189, 197, 205, 213, 222, 230, 238, 246, 255};
        static constexpr uint8_t lut6[64] = {
            0,   4,   8,   12,  16,  20,  24,  28,  32,  36,  40,  44,  48,  52,  56,  60,
            64,  68,  72,  76,  80,  85,  89,  93,  97,  101, 105, 109, 113, 117, 121, 125,
            129, 133, 137, 141, 145, 149, 153, 157, 161, 165, 170, 174, 178, 182, 186, 190,
            194, 198, 202, 206, 210, 214, 218, 222, 226, 230, 234, 238, 242, 246, 250, 255};
        if (!has_ck) {
            for (int y = 0; y < h; ++y) {
                const uint16_t *src_row =
                    reinterpret_cast<const uint16_t *>(base + size_t(y) * t.pitch);
                uint32_t *out_row = dst32 + size_t(y) * w;
                for (int x = 0; x < w; ++x) {
                    const uint32_t raw = src_row[x];
                    out_row[x] = uint32_t(lut5[(raw >> 11) & 0x1fu]) |
                                 (uint32_t(lut6[(raw >> 5) & 0x3fu]) << 8) |
                                 (uint32_t(lut5[raw & 0x1fu]) << 16) | 0xff000000u;
                }
            }
        } else {
            uint32_t alpha_and = 0xff000000u;
            for (int y = 0; y < h; ++y) {
                const uint16_t *src_row =
                    reinterpret_cast<const uint16_t *>(base + size_t(y) * t.pitch);
                uint32_t *out_row = dst32 + size_t(y) * w;
                for (int x = 0; x < w; ++x) {
                    const uint32_t raw = src_row[x];
                    uint32_t px = uint32_t(lut5[(raw >> 11) & 0x1fu]) |
                                  (uint32_t(lut6[(raw >> 5) & 0x3fu]) << 8) |
                                  (uint32_t(lut5[raw & 0x1fu]) << 16) | 0xff000000u;
                    if (raw >= ck_lo && raw <= ck_hi)
                        px &= 0x00ffffffu;
                    out_row[x] = px;
                    alpha_and &= px;
                }
            }
            translucent = (alpha_and & 0xff000000u) != 0xff000000u;
        }
        if (alpha)
            *alpha = translucent;
        return true;
    }

    // Fast path 3: 8-bit palettized
    if (t.bpp == 8 && t.amask == 0u) {
        uint32_t pal_rgba[256];
        for (uint32_t i = 0; i < 256; ++i) {
            const uint32_t c = t.palette ? t.palette[i] : i * 0x010101u;
            const uint32_t a = (has_ck && i >= ck_lo && i <= ck_hi) ? 0u : 0xff000000u;
            pal_rgba[i] = ((c >> 16) & 0xffu) | (c & 0xff00u) | ((c & 0xffu) << 16) | a;
        }
        uint32_t alpha_and = 0xff000000u;
        for (int y = 0; y < h; ++y) {
            const uint8_t *src_row = base + size_t(y) * t.pitch;
            uint32_t *out_row = dst32 + size_t(y) * w;
            for (int x = 0; x < w; ++x) {
                const uint32_t px = pal_rgba[src_row[x]];
                out_row[x] = px;
                alpha_and &= px;
            }
        }
        translucent = (alpha_and & 0xff000000u) != 0xff000000u;
        if (alpha)
            *alpha = translucent;
        return true;
    }

    // General fallback for arbitrary channel masks
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint32_t raw = texture_raw(base + size_t(y) * t.pitch, x, t.bpp);
            uint8_t *out = rgba.data() + (size_t(y) * w + x) * 4;
            if (t.bpp == 8) {
                const uint32_t c = t.palette ? t.palette[raw] : raw * 0x010101;
                out[0] = c >> 16;
                out[1] = c >> 8;
                out[2] = c;
            } else {
                out[0] = texture_channel(raw, rm);
                out[1] = texture_channel(raw, gm);
                out[2] = texture_channel(raw, bm);
            }
            out[3] = t.amask ? texture_channel(raw, t.amask) : 255;
            if (has_ck && raw >= ck_lo && raw <= ck_hi)
                out[3] = 0;
            translucent |= out[3] != 255;
        }
    if (alpha)
        *alpha = translucent;
    return true;
}
