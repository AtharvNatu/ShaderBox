struct UniformData
{
    viewProjection: mat4x4f,
    lightDirection: vec4f
}

struct VertexData
{
    @builtin(position) clip: vec4f,
    @location(1) color: vec4f,
    @location(2) normal: vec3f,
    @location(3) texcoord0: vec2f,
    @location(4) texcoord1: vec2f
}

@group(0) @binding(0) var<uniform> uniformData: UniformData;

@vertex
fn vertexShader(vertex: GltfVertex) -> VertexData
{
    // Code
    let pose = gltfPose(vertex);

    return VertexData(
        uniformData.viewProjection * vec4f(pose.world, 1.0),
        vertex.color,
        pose.normal,
        vertex.texcoord0,
        vertex.texcoord1
    );
}

@fragment
fn fragmentShader(input: VertexData, @builtin(front_facing) front: bool) -> @location(0) vec4f
{
    // Code

    //* Sample every texture before discarding
    let baseTexture = material.baseColor * 
                      input.color * 
                      textureSample(baseMap, baseSampler, gltfTexcoord(GLTF_BASE, input.texcoord0, input.texcoord1));
                      
    let ambientOcclusionTexture = textureSample(
                                    ambientOcclusionMap, 
                                    ambientOcclusionSampler, 
                                    gltfTexcoord(GLTF_OCCLUSION, input.texcoord0, input.texcoord1)).r;

    let glow = material.emissive.rgb * textureSample(emissiveMap, emissiveSampler, gltfTexcoord(GLTF_EMISSIVE, input.texcoord0, input.texcoord1)).rgb;

    //* Alpha mask below the cut-off (flags.y)
    if (material.flags.x == 1.0 && baseTexture.a < material.flags.y)
    {
        discard;
    }

    let normalizedNormals = normalize(select(-input.normal, input.normal, front));
    let ambientOcclusion = mix(1.0, ambientOcclusionTexture, material.factors.w);
    let diffuse = max(dot(normalizedNormals, normalize(uniformData.lightDirection.xyz)), 0.0);
    let linear = baseTexture.rgb * (0.15 * ambientOcclusion + 0.85 * diffuse) + glow;

    //* sRGB Encoding
    let srgb = pow(clamp(linear, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));

    return vec4f(srgb, 1.0);
}
