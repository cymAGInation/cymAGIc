import Foundation

/// Metal source compiled at runtime. Keeps the build to a plain SwiftPM
/// executable — no .metallib step, no Xcode project.
enum Shaders {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct VOut {
        float4 pos [[position]];
        float2 uv;
    };

    // Fullscreen triangle. No vertex buffer.
    vertex VOut vsQuad(uint vid [[vertex_id]]) {
        float2 p[3] = { float2(-1, -3), float2(-1, 1), float2(3, 1) };
        VOut o;
        o.pos = float4(p[vid], 0, 1);
        o.uv = float2((p[vid].x + 1.0) * 0.5, 1.0 - (p[vid].y + 1.0) * 0.5);
        return o;
    }

    fragment float4 fsBlit(VOut in [[stage_in]],
                           texture2d<float> tex [[texture(0)]]) {
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        return tex.sample(s, in.uv);
    }

    fragment float4 fsGray(VOut in [[stage_in]],
                           texture2d<float> tex [[texture(0)]]) {
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        float v = tex.sample(s, in.uv).r;
        return float4(v, v, v, 1.0);
    }

    struct CropParams {
        float2 origin;   // uv of the crop's top-left
        float2 size;     // uv extent of the crop
    };

    // Blit a sub-rectangle of the source — used to zoom the dish copy to the ROI.
    fragment float4 fsBlitCrop(VOut in [[stage_in]],
                               texture2d<float> tex [[texture(0)]],
                               constant CropParams& p [[buffer(0)]]) {
        constexpr sampler s(filter::linear, address::clamp_to_edge);
        return tex.sample(s, p.origin + in.uv * p.size);
    }

    struct PolarParams {
        float2 centerPx;
        float  radiusPx;
        float  _pad;
    };

    // dst.x = angle bin (0..2pi), dst.y = radius bin (0..radiusPx).
    // Unrolling the dish this way is what makes the angular FFT cheap later:
    // rotational symmetry becomes periodicity along x.
    kernel void polarTransform(texture2d<float, access::sample> src [[texture(0)]],
                               texture2d<float, access::write>  dst [[texture(1)]],
                               constant PolarParams& p [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
        uint W = dst.get_width();
        uint H = dst.get_height();
        if (gid.x >= W || gid.y >= H) return;

        float theta = (float(gid.x) + 0.5) / float(W) * 2.0 * M_PI_F;
        float rNorm = (float(gid.y) + 0.5) / float(H);

        float2 pix = p.centerPx + float2(cos(theta), sin(theta)) * (rNorm * p.radiusPx);
        float2 uv  = pix / float2(src.get_width(), src.get_height());

        constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
        float4 c = src.sample(s, uv);
        float lum = dot(c.rgb, float3(0.299, 0.587, 0.114));
        dst.write(float4(lum, 0, 0, 1), gid);
    }
    """
}
