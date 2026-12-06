struct Frame
{
    viewProjection: mat4x4f,
    lightDirection: vec4f,
}

@group(0) @binding(0) var<uniform> frame: Frame;

struct VSOut
{
    @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) uv0: vec2f,
    @location(2) uv1: vec2f,
    @location(3) color: vec4f,
}

@vertex
fn vs(v: GltfVertex) -> VSOut
{
    let pose = gltfPose(v);    // node transform, skin, morph targets
    return VSOut(frame.viewProjection * vec4f(pose.world, 1.0), pose.normal, v.uv0, v.uv1, v.color);
}

@fragment
fn fs(i: VSOut, @builtin(front_facing) front: bool) -> @location(0) vec4f
{
    // Sample every texture before any discard (textureSample needs uniform control flow).
    let base = material.baseColor * i.color *
               textureSample(baseMap, baseSampler, gltfUV(GLTF_BASE, i.uv0, i.uv1));
    let aoTexel = textureSample(aoMap, aoSampler, gltfUV(GLTF_OCCLUSION, i.uv0, i.uv1)).r;
    let glow = material.emissive.rgb *
               textureSample(emissiveMap, emissiveSampler, gltfUV(GLTF_EMISSIVE, i.uv0, i.uv1)).rgb;

    // Alpha mask (flags.x == 1) below the cutoff (flags.y).
    if (material.flags.x == 1.0 && base.a < material.flags.y)
    {
        discard;
    }

    let n = normalize(select(-i.normal, i.normal, front));
    let ao = mix(1.0, aoTexel, material.factors.w);
    let diffuse = max(dot(n, normalize(frame.lightDirection.xyz)), 0.0);
    let linear = base.rgb * (0.15 * ao + 0.85 * diffuse) + glow;

    // The canvas is bgra8unorm (not sRGB): encode to sRGB here.
    let srgb = pow(clamp(linear, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
    return vec4f(srgb, 1.0);
}
