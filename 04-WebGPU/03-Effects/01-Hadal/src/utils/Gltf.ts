import { Primitive, WebIO } from "@gltf-transform/core";
import { Accessor, Document, Material, Mesh, Node, Texture, TextureInfo } from "@gltf-transform/core";
import { KHRMaterialsEmissiveStrength, KHRMeshQuantization, KHRTextureTransform, Transform, type EmissiveStrength } from "@gltf-transform/extensions";
import { mat4 } from 'gl-matrix';

//* Global Constants
const NO_SKIN = 0xffffffff;
const MIN_STORAGE = 256;

// POSITION (3)     + 
// NORMAL (3)       +
// TEXCOORD_0 (2)   +
// TEXCOORD_1 (2)   +
// COLOR_0 (4)      +
// JOINT_0 (4)      +
// WEIGHTS_0 (4)    = 22
const GLTF_VERTEX_SIZE = 22;
const VERTEX_OFFSET = 
{
    position: 0,
    normal:3,
    texcoord0: 6,
    texcoord1: 8,
    color: 10,
    joints: 14,
    weights: 18
} as const;

// Morph-Target Vertex: Position Delta (4) + Normal Delta (4)
const MORPH_SIZE = 8;

// Material Uniform: 4 * 16 * Factor + 2 * Affine UV rows for each texture = 56
const MATERIAL_UBO_SIZE = 56;

const TEXTURE_SLOTS = 
[
    "baseColor",
    "metalRough",
    "normal",
    "occlusion",
    "emissive"
] as const;

const ALPHA_MODE = 
{
    OPAQUE: 0,
    MASK: 1,
    BLEND: 2
} as const;

const layoutCache = new WeakMap<GPUDevice, GltfLayouts>();

//* Type Definitions
type TextureSlot = (typeof TEXTURE_SLOTS)[number];
type GltfInterpolation = "STEP" | "LINEAR" | "CUBICSPLINE";
type GltfTargetPath = "translation" | "rotation" | "scale" | "weights";

const SAMPLED_SLOTS: ReadonlySet<TextureSlot> = new Set<TextureSlot>(["baseColor", "occlusion", "emissive"]);

//* Interface Declarations
interface GltfSamplerInfo
{
    wrapS: number;
    wrapT: number;
    minFilter: number | null;
    magFilter: number | null;
}

interface GltfTextureRef
{
    image: number;
    sampler: GltfSamplerInfo;
}

interface GltfMaterial
{
    name: string;
    uniformData: Float32Array<ArrayBuffer>;
    maps: Record<TextureSlot, GltfTextureRef | null>;
    alphaMode: number;
}

interface GltfImage
{
    data: Uint8Array<ArrayBuffer>;
    mimeType: string;
}

interface GltfPrimitive
{
    vertices: Float32Array<ArrayBuffer>;
    indices: Uint32Array<ArrayBuffer>;
    material: number;
    skinned: boolean;
    targets: number;
    morph: Float32Array<ArrayBuffer> | null;
    min: [number, number, number];
    max: [number, number, number];
}

interface GltfMesh
{
    name: string;
    primitives: GltfPrimitive[];
    weights: number[];
}

interface GltfNode
{
    name: string;
    translation: [number, number, number];
    rotation: [number, number, number, number];
    scale: [number, number, number];
    parent: number;
    children: number[];
    mesh: number;
    skin: number;
    weights: number[];
}

interface GltfSkin
{
    name: string;
    joints: number[];
    inverseBind: Float32Array<ArrayBuffer>;
}

interface GltfSampler
{
    input: Float32Array<ArrayBuffer>;
    output: Float32Array<ArrayBuffer>;
    interpolation: GltfInterpolation;
    stride: number;
}

interface GltfChannel
{
    node: number;
    path: GltfTargetPath;
    sampler: GltfSampler;
}

interface GltfAnimation
{
    name: string;
    channels: GltfChannel[];
    duration: number;
}

interface GltfAsset
{
    nodes: GltfNode[];
    roots: number[];
    order: number[];
    meshes: GltfMesh[];
    materials: GltfMaterial[];
    images: GltfImage[];
    skins: GltfSkin[];
    animations: GltfAnimation[];
}

interface GltfDraw
{
    index: number;
    node: number;
    primitive: GltfPrimitive;
    material: number;
    firstIndex: number;
    indexCount: number;
    baseVertex: number;
    blend: boolean;
}

interface GltfPlayOptions
{
    loop?: boolean;
    speed?: number;
    startTime?: number;
}

interface GltfAnimationInfo
{
    name: string;
    duration: number;
}

interface GltfLayouts 
{
    material: GPUBindGroupLayout;
    model: GPUBindGroupLayout;
}

interface GltfShaderGroups 
{
    material: number;
    model: number;
}

//* Class Definitions
class Indexer<T>
{
    readonly items: T[] = [];
    private readonly map = new Map<T, number>();

    constructor(items: T[] = [])
    {
        // Code
        items.forEach((item) => this.add(item));
    }

    add(item: T): number
    {
        // Code
        let index = this.map.get(item);
        if (index === undefined)
        {
            index = this.items.length;
            this.items.push(item);
            this.map.set(item, index);
        }
        return index;
    }

    get(item: T | null): number 
    {
        // Code
        if (!item)
            return -1;
        return this.map.get(item) ?? -1;
    }
}

class MaterialTable
{
    public readonly list: GltfMaterial[] = [];
    private readonly map = new Map<Material | null, number>();

    constructor(private readonly images: Indexer<Texture>) {}

    index(material: Material | null): number
    {
        // Code
        let index = this.map.get(material);
        if (index === undefined)
        {
            index = this.list.length;
            this.list.push(this.decode(material));
            this.map.set(material, index);
        }
        return index;
    }

    private decode(material: Material | null): GltfMaterial
    {
        // Code
        const maps: Record<TextureSlot, GltfTextureRef | null> = 
        {
            baseColor: this.ref(material?.getBaseColorTexture() ?? null, material?.getBaseColorTextureInfo() ?? null),
            metalRough: this.ref(material?.getMetallicRoughnessTexture() ?? null, material?.getMetallicRoughnessTextureInfo() ?? null),
            normal: this.ref(material?.getNormalTexture() ?? null, material?.getNormalTextureInfo() ?? null),
            occlusion: this.ref(material?.getOcclusionTexture() ?? null, material?.getOcclusionTextureInfo() ?? null),
            emissive: this.ref(material?.getEmissiveTexture() ?? null, material?.getEmissiveTextureInfo() ?? null)
        };

        const info: Record<TextureSlot, TextureInfo | null> = 
        {
            baseColor: material?.getBaseColorTextureInfo() ?? null,
            metalRough: material?.getMetallicRoughnessTextureInfo() ?? null,
            normal: material?.getNormalTextureInfo() ?? null,
            occlusion: material?.getOcclusionTextureInfo() ?? null,
            emissive: material?.getEmissiveTextureInfo() ?? null
        };

        const emissive = material?.getEmissiveFactor() ?? [0, 0, 0];
        const strength = material?.getExtension<EmissiveStrength>("KHR_materials_emissive_strength")?.getEmissiveStrength() ?? 1;
        const mode = material?.getAlphaMode() ?? "OPAQUE";
        const alphaMode = ALPHA_MODE[mode];

        const uniformData = new Float32Array(MATERIAL_UBO_SIZE);

        uniformData.set(material?.getBaseColorFactor() ?? [1, 1, 1, 1], 0);
        uniformData.set(emissive.map((e) => e * strength), 4);
        uniformData.set(
            [
                material?.getMetallicFactor() ?? 1,
                material?.getRoughnessFactor() ?? 1,
                maps.normal ? (material?.getNormalScale() ?? 1) : 0,
                maps.occlusion ? (material?.getOcclusionStrength() ?? 1) : 0
            ], 8);
        uniformData.set([alphaMode, material?.getAlphaCutoff() ?? 0.5, material?.getDoubleSided() ? 1 : 0, 0], 12);

        TEXTURE_SLOTS.forEach((slot, index) => 
        {
            uniformData.set(this.uvTransform(info[slot]), 16 + index * 8);
        })

        return {
            name: material?.getName() ?? "default",
            uniformData,
            maps,
            alphaMode
        };
    }

    private uvTransform(info: TextureInfo | null): number[]
    {
        // Code
        const transform = info?.getExtension<Transform>('KHR_texture_transform') ?? null;

        const set = transform?.getTexCoord() ?? info?.getTexCoord() ?? 0;
        if (set > 1)
            throw new Error(`glTF TEXCOORD_${set} Is Not Supported !!!`);

        if (!transform)
            return [1, 0, 0, set, 0, 1, 0, 0];

        const [ox, oy] = transform.getOffset();
        const [sx, sy] = transform.getScale();
        const c = Math.cos(transform.getRotation());
        const s = Math.sin(transform.getRotation());

        return [
            c * sx,
            -s * sy,
            ox,
            set,
            s * sx,
            c * sy,
            oy,
            0
        ];
    }

    private ref(texture: Texture | null, info: TextureInfo | null): GltfTextureRef | null
    {
        // Code
        if (!texture || !info)
            return null;

        return {
            image: this.images.add(texture),
            sampler:
            {
                wrapS: info.getWrapS(),
                wrapT: info.getWrapT(),
                minFilter: info.getMinFilter() ?? null,
                magFilter: info.getMagFilter() ?? null,
            }
        }
    }
}

// Local Transforms and Morph Weights Of Every Node
class Pose
{
    readonly translation: Float32Array<ArrayBuffer>;
    readonly rotation: Float32Array<ArrayBuffer>;
    readonly scale: Float32Array<ArrayBuffer>;
    readonly weights: Float32Array<ArrayBuffer>[];
    public gltfAnimator: GltfAnimator;

    constructor(private readonly asset: GltfAsset)
    {
        // Code
        const size = asset.nodes.length;

        this.translation = new Float32Array(size * 3);
        this.rotation = new Float32Array(size * 4);
        this.scale = new Float32Array(size * 3);
        this.weights = asset.nodes.map((node) => new Float32Array(node.weights.length));

        this.reset();

        this.gltfAnimator = new GltfAnimator();
    }

    reset()
    {
        // Code
        this.asset.nodes.forEach((node, i) => 
        {
            this.translation.set(node.translation, i * 3);
            this.rotation.set(node.rotation, i * 4);
            this.scale.set(node.scale, i * 3);
            this.weights[i].set(node.weights);
        });
    }

    apply(animation: GltfAnimation, time: number)
    {
        for (const channel of animation.channels)
        {
            const i = channel.node;
            switch(channel.path)
            {
                case 'translation':
                    this.gltfAnimator.sample(channel.sampler, time, this.translation, i * 3, false);
                break;

                case 'rotation':
                    this.gltfAnimator.sample(channel.sampler, time, this.rotation, i * 4, true);
                break;

                case 'scale':
                    this.gltfAnimator.sample(channel.sampler, time, this.scale, i * 3, false);
                break;    

                case 'weights':
                {
                    const out = this.weights[i];
                    if (out.length != 0)
                        this.gltfAnimator.sample(channel.sampler, time, out, 0, false, out.length);
                    break;
                }
                    
            }
        }
    }

    world(out: Float32Array): Float32Array
    {
        // Code
        const local = mat4.create();
        for (const i of this.asset.order)
        {
            const r = this.rotation.subarray(i * 4, i * 4 + 4);
            mat4.fromRotationTranslationScale(local, r, this.translation.subarray(i * 3, i * 3 + 3), this.scale.subarray(i * 3, i * 3 + 3));
            const target = out.subarray(i * 16, i * 16 + 16);
            const parent = this.asset.nodes[i].parent;
            if (parent >= 0)
                mat4.multiply(target, out.subarray(parent * 16, parent * 16 + 16), local);
            else
                target.set(local);
        }

        return out;
    }
}

class MipGenerator
{
    private readonly pipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
    private readonly sampler: GPUSampler;
    private readonly module: GPUShaderModule;

    private MIP_SHADER = 
    `
        @group(0) @binding(0) var source: texture_2d<f32>;
        @group(0) @binding(1) var linearSampler: sampler;

        struct Varyings
        {
            @builtin(position) uPosition: vec4f,
            @location(0) texcoord: vec2f
        }

        @vertex
        fn vs(@builtin(vertex_index) i: u32) -> Varyings
        {
            let p = array<vec2f, 3>(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
            return Varyings(vec4f(p[i], 0, 1), vec2f(p[i].x * 0.5 + 0.5, 0.5 - p[i].y * 0.5));
        }

        @fragment
        fn fs(v: Varyings) -> @location(0) vec4f
        {
            return textureSampleLevel(source, linearSampler, v.texcoord, 0);
        }
    `;

    constructor(private readonly device: GPUDevice)
    {
        // Code
        this.module = device.createShaderModule({
            label: "glTF Mip Generator",
            code: this.MIP_SHADER
        });

        this.sampler = device.createSampler({
            minFilter: "linear",
            magFilter: "linear"
        });
    }

    private pipeline(format: GPUTextureFormat): GPURenderPipeline
    {
        // Code
        let pipeline = this.pipelines.get(format);
        if (!pipeline)
        {
            pipeline = this.device.createRenderPipeline({
                label: `glTF Mip Generator ${format}`,
                layout: "auto",
                vertex: 
                { 
                    module: this.module, 
                    entryPoint: "vs" 
                },
                fragment: 
                { 
                    module: this.module, 
                    entryPoint: "fs", 
                    targets: [{ format }] 
                },
                primitive: { topology: "triangle-list" }
            });

            this.pipelines.set(format, pipeline);
        }

        return pipeline;
    }

    generate(texture: GPUTexture, format: GPUTextureFormat)
    {
        // Code
        const pipeline = this.pipeline(format);
        const encoder = this.device.createCommandEncoder({ label: "glTF Mip Chain" });
        const view = (mip: number) => texture.createView({
            format,
            baseMipLevel: mip,
            mipLevelCount: 1
        });

        for (let i = 1; i < texture.mipLevelCount; i++)
        {
            const pass = encoder.beginRenderPass({
                colorAttachments: 
                [
                    {
                        view: view(i),
                        loadOp: "clear",
                        storeOp: "store"
                    }
                ]
            });

            const bindGroup = this.device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries:
                [
                    { binding: 0, resource: view(i - 1) },
                    { binding: 1, resource: this.sampler }
                ]
            });

            pass.setPipeline(pipeline);
            pass.setBindGroup(0, bindGroup);
            pass.draw(3);
            pass.end();
        }

        this.device.queue.submit([encoder.finish()]);
    }
}

class TextureCache
{
    private readonly textures = new Map<string, Promise<GPUTexture>>();
    private readonly samplers = new Map<string, GPUSampler>();
    private readonly mips: MipGenerator;
    private readonly owned: GPUTexture[] = [];
    readonly white: GPUTexture;

    constructor(private readonly device: GPUDevice, private readonly images: GltfImage[])
    {
        // Code
        this.mips = new MipGenerator(device);
        this.white = this.createTexture("glTF White", 1, 1);
        device.queue.writeTexture(
            { texture: this.white },
            new Uint8Array([255, 255, 255, 255]),
            {},
            [1, 1]
        );
    }

    // Image as a tetxure view
    async view(image: number | null, srgb: boolean): Promise<GPUTextureView>
    {
        // Code
        let texture: GPUTexture;

        if (image === null)
            texture = this.white;
        else
            texture = await this.texture(image, srgb);

        return texture.createView({ format: srgb? "rgba8unorm-srgb" : "rgba8unorm" });
    }

    private texture(image: number, srgb: boolean): Promise<GPUTexture>
    {
        // Code
        const key = `${image}:${srgb}`;
        let texture = this.textures.get(key);
        if (!texture)
        {
            texture = this.upload(this.images[image], srgb);
            this.textures.set(key, texture);
        }
        return texture;
    }

    private async upload(image: GltfImage, srgb: boolean): Promise<GPUTexture>
    {
        // Code
        const blob = new Blob([image.data], { type: image.mimeType });
        const bitmap = await createImageBitmap(
            blob,
            {
                colorSpaceConversion: "none",
                premultiplyAlpha: "none"
            }
        );

        try
        {
            const mipCount = Math.floor(Math.log2(Math.max(bitmap.width, bitmap.height))) + 1;
            const texture = this.createTexture("glTF Image", bitmap.width, bitmap.height, mipCount);
            this.device.queue.copyExternalImageToTexture(
                { source: bitmap }, 
                { texture },
                [ bitmap.width, bitmap.height]
            );

            this.mips.generate(texture, srgb ? "rgba8unorm-srgb" : "rgba8unorm");
            return texture;
        }
        finally
        {
            bitmap.close();
        }
    }

    private createTexture(label: string, width: number, height: number, mipLevelCount = 1)
    {
        // Code
        const descriptor: GPUTextureDescriptor = 
        {
            label,
            size: [width, height],
            mipLevelCount,
            format: "rgba8unorm",
            viewFormats: ["rgba8unorm-srgb"],
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT
        };

        const texture = this.device.createTexture(descriptor);
        
        this.owned.push(texture);

        return texture;
    }

    sampler(info: GltfSamplerInfo | null): GPUSampler
    {
        // Code
        let lodMaxClamp: number | undefined;
        let maxAnisotropy = 1;

        const wrap = (mode?: number): GPUAddressMode =>
        {
            if (mode === 33071)
                return "clamp-to-edge";
            else if (mode === 33648)
                return  "mirror-repeat";

            return "repeat";
        };

        const min = info?.minFilter ?? 9987;
        const mag = info?.magFilter ?? 9729;
        
        let trilinear = false;
        if (mag === 9729 && min === 9987)
            trilinear = true;
        if (trilinear)
            maxAnisotropy = 8;

        let magFilter: GPUFilterMode = "linear";
        if (mag === 9728)
            magFilter = "nearest";

        let minFilter: GPUFilterMode = "linear";
        if ([9728, 9984, 9986].includes(min))
            minFilter = "nearest";

        if (min === 9728 || min === 9729)
            lodMaxClamp = 0;

        let mipmapFilter: GPUFilterMode = "nearest";
        if ([9986, 9987].includes(min))
            mipmapFilter = "linear";

        let samplerDescriptor: GPUSamplerDescriptor = 
        {
            addressModeU: wrap(info?.wrapS),
            addressModeV: wrap(info?.wrapT),
            magFilter,
            minFilter,
            mipmapFilter,
            lodMaxClamp,
            maxAnisotropy
        };

        const key = JSON.stringify(samplerDescriptor);
        let sampler = this.samplers.get(key);
        if (!sampler)
        {
            sampler = this.device.createSampler(samplerDescriptor);
            this.samplers.set(key, sampler);
        }

        return sampler;
    }

    destroy()
    {
        // Code
        this.owned.forEach((texture) => texture.destroy());
    }

}

class GltfTransformWrapper
{
    // Code
    private gltfIO(): WebIO
    {
        // Code
        return new WebIO().registerExtensions([KHRTextureTransform, KHRMaterialsEmissiveStrength, KHRMeshQuantization]);
    }

    //* Read a .gltf (along with external buffers and images) or a .glb from a URL
    public async readGltfAsset(url: string | URL): Promise<GltfAsset>
    {
        // Code
        return this.decodeGltf(await this.gltfIO().read(String(url)));
    }

    //* Decode a .glb in memory
    public async decodeGlb(buffer: ArrayBuffer | Uint8Array): Promise<GltfAsset>
    {
        // Code
        return this.decodeGltf(await this.gltfIO().readBinary(new Uint8Array(buffer)));
    }

    private decodeGltf(document: Document): GltfAsset
    {
        // Code
        const root = document.getRoot();
        
        const scene = root.getDefaultScene() ?? root.listScenes()[0];
        if (!scene)
            throw new Error("glTF Has No Scene To Render !!!");

        const nodeIndex = new Indexer<Node>(root.listNodes());
        const meshIndex = new Indexer<Mesh>(root.listMeshes());
        const skinIndex = new Indexer(root.listSkins());
        const images = new Indexer<Texture>();
        const materials = new MaterialTable(images);

        //! Nodes
        const nodes: GltfNode[] = nodeIndex.items.map((node) => 
        {
            const mesh = node.getMesh();
            const nodeWeights = node.getWeights();
            const weights = nodeWeights.length ? nodeWeights : (mesh?.getWeights() ?? []);

            return {
                name: node.getName(),
                translation: [...node.getTranslation()],
                rotation: [...node.getRotation()],
                scale: [...node.getScale()],
                parent: nodeIndex.get(node.getParentNode()),
                children: node.listChildren().map((child) => nodeIndex.get(child)),
                mesh: meshIndex.get(mesh),
                skin: skinIndex.get(node.getSkin()),
                weights: [...weights]
            };
        });

        //* Depth-First Pre-Order Traversal
        const order: number[] = [];
        const visit = (index: number) =>
        {
            order.push(index);
            for (const child of nodes[index].children)
                visit(child); 
        };

        for (let i = 0; i < nodes.length; i++)
            if (nodes[i].parent < 0)
                visit(i);

        //! Meshes
        const meshes: GltfMesh[] = meshIndex.items.map((mesh) => 
        ({   
            name: mesh.getName(),
            weights: [...mesh.getWeights()],
            primitives: mesh.listPrimitives().filter((primitive) => this.isSurface(primitive)).map((primtive) => this.decodePrimitive(primtive, materials))
        }));

        for (const node of nodes)
        {
            if (node.mesh < 0)
                continue;

            const targets = Math.max(0, ...meshes[node.mesh].primitives.map((p) => p.targets));
            node.weights = Array.from({ length: targets }, (_, i) => node.weights[i] ?? 0);
        }

        //! Skins
        const skins: GltfSkin[] = skinIndex.items.map((skin) => 
        {
            const joints = skin.listJoints().map((joint) => nodeIndex.get(joint));
            const matrices = skin.getInverseBindMatrices();
            const inverseBind = new Float32Array(joints.length * 16);
            for (let j = 0; j < joints.length; j++)
            {
                if (matrices)
                    inverseBind.set(matrices.getElement(j, new Array<number>(16)), j * 16);
                else
                    inverseBind.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], j * 16);
            }

            return {
                name: skin.getName(),
                joints,
                inverseBind
            }
        });

        //! Animations
        const animations: GltfAnimation[] = root.listAnimations().map((animation, index) => 
        {
            const samplers = new Map<object, GltfSampler>();
            const channels: GltfChannel[] = [];
            for (const channel of animation.listChannels())
            {
                const target = channel.getTargetNode();
                const source = channel.getSampler();
                const path = channel.getTargetPath() as GltfTargetPath | null;
                if (!target || !source || !path)
                    continue;

                let sampler = samplers.get(source);
                if (!sampler)
                {
                    const input = source.getInput();
                    const output = source.getOutput();
                    if (!input || !output)
                        throw new Error("glTF Animation Sampler Is Missing Data !!!");

                    const interpolation = (source.getInterpolation() ?? "LINEAR") as GltfInterpolation;
                    const keys = input.getCount();
                    const values = this.floats(output);
                    const perKey = interpolation === "CUBICSPLINE" ? 3 : 1;

                    sampler = 
                    {   
                        input: this.floats(input),
                        output: values,
                        interpolation,
                        stride: values.length / (keys * perKey)
                    };

                    if (!Number.isInteger(sampler.stride) || keys === 0)
                        throw new Error("glTF Animation Sampler Output Does Not Match Its Input !!!");

                    samplers.set(source, sampler);
                }

                channels.push(
                {
                    node: nodeIndex.get(target),
                    path,
                    sampler
                });
            }

            const duration = Math.max(0, ...channels.map((c) => c.sampler.input.at(-1) ?? 0));

            return {
                name: animation.getName() || `Animation ${index}`,
                channels,
                duration
            }
        });

        const roots = scene.listChildren().map((node) => nodeIndex.get(node));
        const drawn = roots.some(function hasMesh(index: number): boolean
        {
            const { mesh, children } = nodes[index];
            return (mesh >= 0 && meshes[mesh].primitives.length > 0) || children.some(hasMesh);
        });
        if (!drawn)
            throw new Error("glTF Scene Contains No Triangle Surfaces !!!");

        const imageData = images.items.map((texture) => {
            const data = texture.getImage();
            if (!data)
                throw new Error(`glTF Texture : ${texture.getName()} Has No Image Data !!!`);
            return {
                data: Uint8Array.from(data),
                mimeType: texture.getMimeType()
            }
        });

        return {
            nodes,
            roots,
            order,
            meshes,
            materials: materials.list,
            images: imageData,
            skins,
            animations
        };
    }

    private floats(accessor: Accessor): Float32Array<ArrayBuffer>
    {
        // Code
        const array = accessor.getArray();
        if (!array)
            throw new Error("glTF Accessor Has No Data !!!");

        if (array instanceof Float32Array && !accessor.getNormalized())
            return Float32Array.from(array);

        const size = accessor.getElementSize();
        const out = new Float32Array(accessor.getCount() * size);
        const element = new Array<number>(size);
        for (let i = 0; i < accessor.getCount(); i++)
            out.set(accessor.getElement(i, element), i * size);

        return out;
    }

    private decodePrimitive(primitive: Primitive, materials: MaterialTable): GltfPrimitive
    {
        // Code
        const position = primitive.getAttribute('POSITION');
        if (!position || position.getType() !== 'VEC3')
            throw new Error("glTF Primitive Does Not Have VEC3 POSITION !!!")

        const color = primitive.getAttribute('COLOR_0');
        const normal = primitive.getAttribute('NORMAL');
        const texcoord0 = primitive.getAttribute('TEXCOORD_0');
        const texcoord1 = primitive.getAttribute('TEXCOORD_1');
        const skinned = Boolean(primitive.getAttribute('JOINTS_0'));

        const count = position.getCount();
        const triangles = this.makeTriangles(primitive, count);

        //* Without NORMALS, glTF needs flat shading
        const flat = !normal;
        const source = flat ? triangles : null;
        const vertexCount = flat ? triangles.length : count;
        const indices = flat ? Uint32Array.from(triangles, (_, i) => i) : triangles;
        const vertices = new Float32Array(vertexCount * GLTF_VERTEX_SIZE);
        const p = [0, 0, 0];
        const c = [1, 1, 1, 1];
        const n = [0, 0, 0];
        const t = [0, 0];
        const joints = [0, 0, 0, 0];
        const weights = [0, 0, 0, 0];
        const min: [number, number, number] = [Infinity, Infinity, Infinity];
        const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];

        for (let v = 0; v < vertexCount; v++)
        {
            const input = source ? source[v] : v;
            const offset = v * GLTF_VERTEX_SIZE;
            position.getElement(input, p);
            vertices.set(p, offset + VERTEX_OFFSET.position);

            for (let k = 0; k < 3; k++)
            {
                min[k] = Math.min(min[k], p[k]);
                max[k] = Math.max(max[k], p[k]);
            }

            if (color)
                color.getElement(input, c);
            vertices.set(color ? c : [1, 1, 1, 1], offset + VERTEX_OFFSET.color);

            if (normal)
                vertices.set(normal.getElement(input, n), offset + VERTEX_OFFSET.normal);

            if (texcoord0)
                vertices.set(texcoord0.getElement(input, t), offset + VERTEX_OFFSET.texcoord0);
            if (texcoord1)
                vertices.set(texcoord1.getElement(input, t), offset + VERTEX_OFFSET.texcoord1);

            if (skinned)
            {
                this.vertexSkin(primitive, input, joints, weights);
                vertices.set(joints, offset + VERTEX_OFFSET.joints);
                vertices.set(weights, offset + VERTEX_OFFSET.weights);
            }
        }

        if (flat)
            this.faceNormals(vertices, vertexCount);
        else
            this.normalizeNormals(vertices, vertexCount);

        const targets = primitive.listTargets();
        let morph: Float32Array<ArrayBuffer> | null = null;
        if (targets.length > 0)
        {
            morph = new Float32Array(targets.length * vertexCount * MORPH_SIZE);
            targets.forEach((target, targetIndex) => 
            {
                const dp = target.getAttribute('POSITION');
                const dn = target.getAttribute('NORMAL');

                for (let v = 0; v < vertexCount; v++)
                {
                    const input = source ? source[v] : v;
                    const offset = (targetIndex * vertexCount + v) * MORPH_SIZE;

                    if (dp)
                        morph!.set(dp.getElement(input, p), offset);

                    if (dn)
                        morph!.set(dn.getElement(input, n), offset + 4);
                }
            });
        }

        if (!vertices.every(Number.isFinite) || (morph && !morph.every(Number.isFinite)))
            throw new Error("glTF Contains Non-Finite Vertex Data !!!");

        return {
            vertices,
            indices,
            material: materials.index(primitive.getMaterial()),
            skinned,
            targets: targets.length,
            morph,
            min,
            max
        };
    }

    private isSurface(primitive: Primitive): boolean
    {
        // Code
        const mode = primitive.getMode();
        return (
            mode === Primitive.Mode.TRIANGLES || 
            mode === Primitive.Mode.TRIANGLE_STRIP || 
            mode === Primitive.Mode.TRIANGLE_FAN
        );
    }

    private makeTriangles(primitive: Primitive, count: number): Uint32Array<ArrayBuffer>
    {
        // Code
        const accessor = primitive.getIndices();

        const source = accessor ? Uint32Array.from(accessor.getArray()!) : Uint32Array.from({length: count}, (_, i) => i);
        if (source.some((i) => !Number.isInteger(i) || i < 0 || i >= count))
            throw new Error("glTF Index Exceeds The POSITION Accessor !!!");

        switch(primitive.getMode())
        {
            case Primitive.Mode.TRIANGLES:
                if (source.length % 3 !== 0)
                    throw new Error("Invalid glTF Triangle Index Count !!!");
                return source;
            
            case Primitive.Mode.TRIANGLE_STRIP:
            {
                const triangles = new Uint32Array(Math.max(0, source.length - 2) * 3);
                for (let i = 2; i < source.length; i++)
                {
                    const odd = i % 2;
                    triangles.set([source[i - (odd ? 1 : 2)], source[i - (odd ? 2 : 1)], source[i]], (i - 2) * 3);
                }
                return triangles;
            }

            default: 
            {
                const triangles = new Uint32Array(Math.max(0, source.length - 2) * 3);
                for (let i = 2; i < source.length; i++)
                    triangles.set([source[0], source[i - 1], source[i]], (i - 2) * 3);
                return triangles;
            }
        }
    }

    private vertexSkin(primitive: Primitive, index: number, joints: number[], weights: number[]) 
    {
        // Code
        const pairs: [number, number][] = [];

        for (let set = 0; ; set++)
        {
            const joints = primitive.getAttribute(`JOINTS_${set}`);
            const weights = primitive.getAttribute(`WEIGHTS_${set}`);
            if (!joints && !weights)
                break;
            else if (!joints || !weights)
                throw new Error("glTF Skin Is Missing A Joint Or Weight Accessor !!!");

            const ids = joints.getElement(index, [0, 0, 0, 0]);
            const values = weights.getElement(index, [0, 0, 0, 0]);

            for (let influence = 0; influence < 4; influence++)
            {
                if (values[influence] > 0)
                    pairs.push([ids[influence], values[influence]]);
            }
        }

        pairs.sort((a, b) => b[1] - a[1]);

        const kept = pairs.slice(0, 4);
        const total = kept.reduce((sum, [, w]) => sum + w, 0);

        for (let k = 0; k < 4; k++)
        {
            joints[k] = kept[k]?.[0] ?? 0;
            weights[k] = kept[k] && total > 0 ? kept[k][1] / total : 0;
        }
    }

    private normalizeNormals(vertices: Float32Array, count: number)
    {
        // Code
        for (let i = 0; i < count; i++)
        {
            const offset = i * GLTF_VERTEX_SIZE + VERTEX_OFFSET.normal;
            const length = Math.hypot(vertices[offset], vertices[offset + 1], vertices[offset + 2]);
            if (length > 0)
            {
                for (let j = 0; j < 3; j++)
                    vertices[offset + j] /= length;
            }
            else
                vertices.set([0, 1, 0], offset);
        }
    }

    private faceNormals(vertices: Float32Array, count: number)
    {
        // Code
        const at = (v: number, k: number) => vertices[v * GLTF_VERTEX_SIZE + k];
        for (let v = 0; v < count; v += 3)
        {
            const e1 = [0, 1, 2].map((k) => at(v + 1, k) - at(v, k));
            const e2 = [0, 1, 2].map((k) => at(v + 2, k) - at(v, k));

            const cross = 
            [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];

            const length = Math.hypot(...cross);
            const face = length > 0 ? cross.map((x) => x / length) : [0, 1, 0];
            for (let k = 0; k < 3; k++)
                vertices.set(face, (v + k) * GLTF_VERTEX_SIZE + VERTEX_OFFSET.normal);
        }
    }
}

class GltfAnimator
{
    // Code
    public sample(
        sampler: GltfSampler,
        time: number,
        out: Float32Array,
        offset:number,
        quaternion: boolean,
        count = sampler.stride
    )
    {
        // Code
        const { input, output, interpolation, stride } = sampler;
        const n = Math.min(count, stride);
        const cubic = interpolation === 'CUBICSPLINE';

        const value = (k: number) => (cubic ? (3 * k + 1) * stride : k * stride);
        
        const last = input.length - 1;
        if (last === 0 || time <= input[0] || time >= input[last])
        {
            const k = (last === 0 || time <= input[0]) ? 0 : last;

            for (let i = 0; i < n; i++)
                out[offset + i] = output[value(k) + i];

            if (quaternion)
                this.normalizeQuat(out, offset);

            return;
        }

        const k = this.findKey(input, time);

        const t0 = input[k];
        const t1 = input[k + 1];
        const dt = t1 - t0;
        const t = dt > 0 ? (time - t0) / dt : 0;

        if (interpolation === 'STEP')
        {
            for (let i = 0; i < n; i++)
                out[offset + i] = output[value(k) + i];
            return;
        }
        
        if (cubic)
        {
            const t2 = t * t;
            const t3 = t2 * t;

            const h00 = 2 * t3 - 3 * t2 + 1;
            const h10 = (t3 - 2 * t2 + t) * dt;
            const h01 = -2 * t3 + 3 * t2;
            const h11 = (t3 - t2) * dt;

            const v0 = value(k);
            const b0 = v0 + stride;
            const v1 = value(k + 1);
            const a1 = v1 - stride;

            for (let i = 0; i < n; i++)
                out[offset + i] = h00 * output[v0 + i] + h10 * output[b0 + i] + h01 * output[v1 + i] + h11 * output[a1 + i];

            if (quaternion)
                this.normalizeQuat(out, offset);

            return;
        }

        if (quaternion)
        {
            this.slerp(out, offset, output, value(k), value(k + 1), t);
            return;
        }
        
        for (let i = 0; i < n; i++)
            out[offset + i] = output[value(k) + i] * (1 - t) + output[value(k + 1) + i] * t;
    }

    public findKey(input: Float32Array, time: number): number
    {
        // Code
        let low = 0;
        let high = input.length - 1;

        while (low < high)
        {
            const mid = (low + high + 1) >> 1;
            if (input[mid] <= time)
                low = mid;
            else
                high = mid - 1;
        }

        return low;
    }

    public normalizeQuat(q: Float32Array, o: number)
    {
        // Code
        const length = Math.hypot(q[o], q[o + 1], q[o + 2], q[o + 3]);
        if (length > 0)
        {
            for (let i = 0; i < 4; i++)
                q[o + i] /= length;
        }
        else
            q.set([0, 0, 0, 1], o);
    }

    public slerp(out: Float32Array, o: number, src: Float32Array, a: number, b: number, t: number)
    {
        // Code
        let cos = src[a] * src[b] + src[a + 1] * src[b + 1] + src[a + 2] * src[b + 2] + src[a + 3] * src[b + 3];
        const sign = cos < 0 ? -1 : 1;
        cos *= sign;
        
        let wa: number, wb: number;
        if (cos > 0.9995)
        {
            wa = 1 - t;
            wb = t;
        }
        else
        {
            const angle = Math.acos(cos);
            const sin = Math.sin(angle);
            
            wa = Math.sin((1 - t) * angle) / sin;
            wb = Math.sin(t * angle) / sin;
        }

        for (let i = 0; i < 4; i++)
            out[o + i] = wa * src[a + i] + wb * sign * src[b + i];

        this.normalizeQuat(out, o);
    }

    public jointMatrices(
        asset: GltfAsset,
        skin: number,
        world: Float32Array,
        out: Float32Array,
        offset = 0
    )
    {
        // Code
        const { joints, inverseBind } = asset.skins[skin];
        joints.forEach((node, i) => {
            mat4.multiply(
                out.subarray(offset + i * 16, offset + i * 16 + 16),
                world.subarray(node * 16, node * 16 + 16),
                inverseBind.subarray(i * 16, i * 16 + 16)
            );
        });
    }
}

//* Exports
export class GltfModel
{
    readonly draws: GltfDraw[] = [];
    readonly opaque: GltfDraw[];
    readonly transparent: GltfDraw[];
    readonly triangles: number;
    readonly vertexBuffer: GPUBuffer;
    readonly indexBuffer: GPUBuffer;
    readonly bindGroup: GPUBindGroup;
    materialGroups: GPUBindGroup[] = [];

    //* Animation Playback Related
    speed = 1;
    loop = true;

    private readonly pose: Pose;
    private readonly world: Float32Array;
    private readonly nodeData: Float32Array<ArrayBuffer>;
    private readonly jointData: Float32Array<ArrayBuffer>;
    private readonly weightData: Float32Array<ArrayBuffer>;
    private readonly skinOffsets: number[] = [];
    private readonly weightOffsets: number[] = [];
    private readonly buffers: GPUBuffer[] = [];
    private readonly nodeBuffer: GPUBuffer;
    private readonly jointBuffer: GPUBuffer;
    private readonly weightBuffer: GPUBuffer;
    private readonly drawRecordsBuffer: GPUBuffer;
    private readonly morphTargetsBuffer: GPUBuffer;
    private readonly jointScratch: Float32Array;
    private textures?: TextureCache;

    //* Animation Playback Related
    private activeAnimationIndex = -1;
    private bPlaying = false;
    private animationTime = 0;
    private bMoving = false;
    private poseVersion = 0;

    private constructor(private readonly device: GPUDevice, readonly asset: GltfAsset, readonly label: string)
    {
        // Code
        let vertexCount = 0, indexCount = 0, morphCount = 0;

        this.pose = new Pose(asset);
        this.world = new Float32Array(asset.nodes.length * 16);

        //* Geometry
        const ranges = new Map<GltfPrimitive, { firstIndex: number, baseVertex: number }>();
        const morphOffsets = new Map<GltfPrimitive, number>();
        
        for (const mesh of asset.meshes)
        {
            for (const primitive of mesh.primitives)
            {
                ranges.set(primitive, { firstIndex: indexCount, baseVertex: vertexCount });
                vertexCount += primitive.vertices.length / GLTF_VERTEX_SIZE;
                indexCount += primitive.indices.length;
                if (primitive.morph)
                {
                    morphOffsets.set(primitive, morphCount / 4);
                    morphCount += primitive.morph.length;
                }
            }
        }

        const vertices = new Float32Array(vertexCount * GLTF_VERTEX_SIZE);
        const indices = new Uint32Array(indexCount);
        const morph = new Float32Array(Math.max(morphCount, 4));

        for (const [primitive, range] of ranges)
        {
            vertices.set(primitive.vertices, range.baseVertex * GLTF_VERTEX_SIZE);
            indices.set(primitive.indices, range.firstIndex);
            if (primitive.morph)
                morph.set(primitive.morph, morphOffsets.get(primitive)! * 4);
        }

        let joints = 0;
        for (const skin of asset.skins)
        {
            this.skinOffsets.push(joints);
            joints += skin.joints.length;
        }

        let weights = 0;
        for (const node of asset.nodes)
        {
            this.weightOffsets.push(weights);
            weights += node.weights.length * 2;
        }

        //* Draw records for scene nodes following the traversal order
        const records: number[] = [];
        const visit = (n: number) => 
        {
            const node = asset.nodes[n];
            if (node.mesh >= 0)
            {
                for (const primitive of asset.meshes[node.mesh].primitives)
                {
                    const range = ranges.get(primitive)!;
                    const draw: GltfDraw = 
                    {
                        index: this.draws.length,
                        node: n,
                        primitive,
                        material: primitive.material,
                        firstIndex: range.firstIndex,
                        indexCount: primitive.indices.length,
                        baseVertex: range.baseVertex,
                        blend: asset.materials[primitive.material].alphaMode === ALPHA_MODE.BLEND
                    };

                    this.draws.push(draw);

                    records.push(
                        n,
                        node.skin >= 0 && primitive.skinned ? this.skinOffsets[node.skin] : NO_SKIN,
                        morphOffsets.get(primitive) ?? 0,
                        Math.min(primitive.targets, node.weights.length),
                        this.weightOffsets[n],
                        range.baseVertex,
                        primitive.vertices.length / GLTF_VERTEX_SIZE,
                        0
                    );
                }
            }

            node.children.forEach(visit);
        };

        asset.roots.forEach(visit);

        this.opaque = this.draws.filter((d) => !d.blend);
        this.transparent = this.draws.filter((d) => d.blend);
        this.triangles = this.draws.reduce((sum, d) => sum + d.indexCount / 3, 0);

        this.nodeData = new Float32Array(asset.nodes.length * 32);
        this.jointData = new Float32Array(Math.max(joints, 1) * 32);
        this.weightData = new Float32Array(Math.max(weights, 1));
        this.jointScratch = new Float32Array(Math.max(1, ...asset.skins.map((skin) => skin.joints.length)) * 16);

        this.vertexBuffer = this.buffer("vertices", vertices, GPUBufferUsage.VERTEX);
        this.indexBuffer = this.buffer("indices", indices, GPUBufferUsage.INDEX);
        this.nodeBuffer = this.buffer("nodes", this.nodeData, GPUBufferUsage.STORAGE);
        this.jointBuffer = this.buffer("joints", this.jointData, GPUBufferUsage.STORAGE);
        this.weightBuffer = this.buffer("weights", this.weightData, GPUBufferUsage.STORAGE);
        this.drawRecordsBuffer = this.buffer("draws", new Uint32Array(records), GPUBufferUsage.STORAGE);
        this.morphTargetsBuffer = this.buffer("morph targets", morph, GPUBufferUsage.STORAGE);

        this.bindGroup = device.createBindGroup(
        {
            label: `${label} Model`,
            layout: Gltf.GetBindGroupLayouts(device).model,
            entries: 
            [
                this.drawRecordsBuffer,
                this.nodeBuffer,
                this.jointBuffer,
                this.morphTargetsBuffer,
                this.weightBuffer
            ].map((buffer, binding) => ({ binding, resource: { buffer }}))
        });

        this.evaluate();
        this.cut();
    }

    static async create(device: GPUDevice, asset: GltfAsset, label: string)
    {
        // Code
        const model = new GltfModel(device, asset, label);
        await model.createMaterials();
        return model;
    }

    private buffer(name: string, data: ArrayBufferView<ArrayBuffer>, usage: number): GPUBuffer
    {
        // Code
        const buffer = this.device.createBuffer(
        {
            label: `${this.label} ${name}`,
            size: Math.max(MIN_STORAGE, Math.ceil(data.byteLength / 4) * 4),
            usage: usage | GPUBufferUsage.COPY_DST
        });

        this.device.queue.writeBuffer(buffer, 0, data);
        this.buffers.push(buffer);
        return buffer;
    }

    private async createMaterials()
    {
        // Code
        const textures = new TextureCache(this.device, this.asset.images);
        this.textures = textures;

        const layout = Gltf.GetBindGroupLayouts(this.device).material;
        this.materialGroups = await Promise.all(
            this.asset.materials.map(async (material) => 
            {
                const uniform = this.buffer(`${material.name} Material`, material.uniformData, GPUBufferUsage.UNIFORM);
                const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: uniform }}];

                for (const [slot, key] of TEXTURE_SLOTS.entries())
                {
                    // const ref = material.maps[key];
                    const ref = SAMPLED_SLOTS.has(key) ? material.maps[key] : null;
                    const srgb = key === "baseColor" || key === "emissive";
                    entries.push(
                        {
                            binding: slot * 2 + 1,
                            resource: await textures.view(ref?.image ?? null, srgb)
                        },
                        {
                            binding: slot * 2 + 2,
                            resource: textures.sampler(ref?.sampler ?? null)
                        },
                    );
                }

                return this.device.createBindGroup({ label: material.name, layout, entries });
            })
        );
    }

    //* Drawing Related
    nodeMatrix(node: number): Float32Array
    {
        // Code
        return this.world.subarray(node * 16, node * 16 + 16);
    }

    drawCenter(draw: GltfDraw): [number, number, number]
    {
        // Code
        const { min, max } = draw.primitive;
        const c = [0, 1, 2].map((k) => (min[k] + max[k]) / 2);
        const m = this.nodeMatrix(draw.node);
        return [0, 1, 2].map((k) => m[k] * c[0] + m[4 + k] * c[1] + m[8 + k] * c[2] + m[12 + k]) as [number, number, number];
    }

    draw(pass: GPURenderPassEncoder, draws: readonly GltfDraw[] = this.opaque, groups: GltfShaderGroups = { material: 2, model: 3 })
    {
        // Code
        pass.setVertexBuffer(0, this.vertexBuffer);
        pass.setIndexBuffer(this.indexBuffer, "uint32");
        pass.setBindGroup(groups.model, this.bindGroup);

        let currentMaterial = -1;
        for (const draw of draws)
        {
            if (draw.material !== currentMaterial)
            {
                pass.setBindGroup(groups.material, this.materialGroups[draw.material]);
                currentMaterial = draw.material;
            }

            this.drawOne(pass, draw);
        }
    }

    drawOne(pass: GPURenderPassEncoder, draw: GltfDraw)
    {
        // Code
        pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.baseVertex, draw.index);
    }

    //* Animation Playback
    get animations(): GltfAnimationInfo[] { return this.asset.animations.map(({ name, duration }) => ({ name, duration })); }
    get animation(): number { return this.activeAnimationIndex; }
    get isPlaying(): boolean { return this.bPlaying; }
    get currentTime(): number { return this.animationTime; }
    get version(): number { return this.poseVersion; }
    get animating(): boolean { return this.bMoving || this.bPlaying; }

    play(animation: string | number = 0, options: GltfPlayOptions = {})
    {
        // Code
        let index;
        if (typeof animation === "number")
            index = animation;
        else
            index = this.asset.animations.findIndex((a) => a.name === animation);

        if (!this.asset.animations[index])
            throw new RangeError(`${this.label} Has No Animation ${String(animation)} !!!`);

        this.activeAnimationIndex = index;
        this.bPlaying = true;
        this.loop = options.loop ?? this.loop;
        this.speed = options.speed ?? this.speed;
        this.seek(options.startTime ?? 0);
    }

    pause() 
    { 
        // Code
        this.bPlaying = false; 
    }

    resume() 
    { 
        // Code
        if (this.activeAnimationIndex >= 0) 
            this.bPlaying = true; 
    }

    stop()
    {
        // Code
        this.bPlaying = false;
        this.activeAnimationIndex = -1;
        this.animationTime = 0;
        this.evaluate();
        this.cut();
    }

    seek(time: number)
    {
        // Code
        this.animationTime = this.wrap(time);
        this.evaluate();
        this.cut();
    }

    update(dt: number): boolean
    {
        // Code
        if (!this.bPlaying && !this.bMoving)
            return false;

        this.shiftHistory();

        if (this.bPlaying)
        {
            const animation = this.asset.animations[this.activeAnimationIndex];
            const end = this.animationTime + dt * this.speed;
            if (!this.loop && (end >= animation.duration || end <= 0))
                this.bPlaying = false;
            this.animationTime = this.wrap(end);
            this.evaluate();
            this.bMoving = true;
        }
        else
            this.bMoving = false;

        this.upload();
        return true;
    }

    private wrap(time: number): number 
    {
        // Code
        const duration = this.asset.animations[this.activeAnimationIndex]?.duration ?? 0;
        if (duration <= 0)
            return 0;
        if (this.loop)
            return ((time % duration) + duration) % duration;
        return Math.min(Math.max(time, 0), duration);
    }

    private evaluate()
    {
        // Code
        this.pose.reset();
        if (this.activeAnimationIndex >= 0)
            this.pose.apply(this.asset.animations[this.activeAnimationIndex], this.animationTime);

        this.pose.world(this.world);
        for(let i = 0; i < this.asset.nodes.length; i++)
            this.nodeData.set(this.world.subarray(i * 16, i * 16 + 16), i * 32);

        const matrices = this.jointScratch;
        this.asset.skins.forEach((skin, s) => 
        {
            this.pose.gltfAnimator.jointMatrices(this.asset, s, this.world, matrices);
            for (let i = 0; i < skin.joints.length; i++)
                this.jointData.set(matrices.subarray(i * 16, i * 16 + 16), (this.skinOffsets[s] + i) * 32);
        });

        this.asset.nodes.forEach((node, n) => 
        {
            if (node.weights.length)
                this.weightData.set(this.pose.weights[n], this.weightOffsets[n]);
        });
    }

    private shiftHistory()
    {
        // Code
        for (let i = 0; i < this.nodeData.length; i += 32)
            this.nodeData.copyWithin(i + 16, i, i + 16);
        for (let i = 0; i < this.jointData.length; i += 32)
            this.jointData.copyWithin(i + 16, i, i + 16);

        this.asset.nodes.forEach((node, n) => 
        {
            const offset = this.weightOffsets[n];
            const count = node.weights.length;
            this.weightData.copyWithin(offset + count, offset, offset + count);
        });
    }

    private cut()
    {
        // Code
        this.shiftHistory();
        this.bMoving = false;
        this.upload();
    }

    private upload()
    {
        // Code
        this.device.queue.writeBuffer(this.nodeBuffer, 0, this.nodeData);
        this.device.queue.writeBuffer(this.jointBuffer, 0, this.jointData);
        this.device.queue.writeBuffer(this.weightBuffer, 0, this.weightData);
        this.poseVersion++;
    }

    destroy()
    {
        // Code
        this.buffers.forEach((buffer) => buffer.destroy());
        this.textures?.destroy();
    }

}

export class Gltf
{
    public static VertexLayout: GPUVertexBufferLayout = 
    {
        arrayStride: GLTF_VERTEX_SIZE * 4,
        attributes: 
        [
            { shaderLocation: 0, offset: VERTEX_OFFSET.position * 4, format: 'float32x3' },
            { shaderLocation: 1, offset: VERTEX_OFFSET.color * 4, format: 'float32x4' },
            { shaderLocation: 2, offset: VERTEX_OFFSET.normal * 4, format: 'float32x3' },
            { shaderLocation: 3, offset: VERTEX_OFFSET.texcoord0 * 4, format: 'float32x2' },
            { shaderLocation: 4, offset: VERTEX_OFFSET.texcoord1 * 4, format: 'float32x2' },
            { shaderLocation: 5, offset: VERTEX_OFFSET.joints * 4, format: 'float32x4' },
            { shaderLocation: 6, offset: VERTEX_OFFSET.weights * 4, format: 'float32x4' }
        ]
    };

    // Code
    static async Load(device: GPUDevice, url: string | URL): Promise<GltfModel>
    {
        // Code
        let asset: GltfAsset;
        let gltfWrapper = new GltfTransformWrapper();

        try
        {
            asset = await gltfWrapper.readGltfAsset(url);
        }
        catch(cause)
        {
            throw new Error(`Error Occurred While Loading glTF ${String(url)}: ${String(cause)}`, { cause });
        }

        return GltfModel.create(device, asset, String(url).split('/').at(-1) ?? "glTF");
    }

    static ShaderLibrary({ material, model }: GltfShaderGroups): string
    {
        // Code
        const GLTF_SHADER = 
        `
            const GLTF_NO_SKIN: u32 = 0xffffffffu;
            const GLTF_BASE = 0u;
            const GLTF_METAL_ROUGH = 1u;
            const GLTF_NORMAL = 2u;
            const GLTF_OCCLUSION = 3u;
            const GLTF_EMISSIVE = 4u;

            // Matches Gltf.VertexLayout
            struct GltfVertex
            {
                @location(0) position: vec3f,
                @location(1) color: vec4f,
                @location(2) normal: vec3f,
                @location(3) texcoord0: vec2f,
                @location(4) texcoord1: vec2f,
                @location(5) joints: vec4f,
                @location(6) weights: vec4f,
                @builtin(vertex_index) vertexIndex: u32,
                @builtin(instance_index) drawIndex: u32
            }

            struct GltfDraw
            {
                node: u32,
                joints: u32,                    // 1st Joint matrix of the skin / GLTF_NO_SKIN
                morph: u32,                     // 1st Morph vec4
                targets: u32,
                weights: u32,
                firstVertex: u32,
                vertexCount: u32,
                padding: u32
            }

            struct GltfMatrices
            {
                current: mat4x4f,
                previous: mat4x4f
            }

            struct GltfMaterial
            {
                baseColor: vec4f,
                emissive: vec4f,                // RGB scaled using KHR_materials_emissive_strength
                factors: vec4f,                 // Metallic, Roughness, Normal Scale, Occlusion Strength
                flags: vec4f,                   // Alpha Mode (0: Opaque, 1: Mask, 2: Blend), Alpha Cut-Off, Double-Sided
                texcoord: array<vec4f, 10>      // Per-Texture Slot
            }

            struct GltfPose
            {
                world: vec3f,
                normal: vec3f,                  // World Space
                previous: vec3f,                // World Position in previous frame's pose
                handedness: f32                 // +1 / -1 when the transform mirros geometry
            }

            @group(${model}) @binding(0) var<storage, read> gltfDraws: array<GltfDraw>;
            @group(${model}) @binding(1) var<storage, read> gltfNodes: array<GltfMatrices>;
            @group(${model}) @binding(2) var<storage, read> gltfJoints: array<GltfMatrices>;
            @group(${model}) @binding(3) var<storage, read> gltfMorph: array<vec4f>;
            @group(${model}) @binding(4) var<storage, read> gltfWeights: array<f32>;

            @group(${material}) @binding(0) var<uniform> material: GltfMaterial;

            @group(${material}) @binding(1) var baseMap: texture_2d<f32>;
            @group(${material}) @binding(2) var baseSampler: sampler;

            @group(${material}) @binding(3) var metalMap: texture_2d<f32>;
            @group(${material}) @binding(4) var metalSampler: sampler;

            @group(${material}) @binding(5) var normalMap: texture_2d<f32>;
            @group(${material}) @binding(6) var normalSampler: sampler;

            @group(${material}) @binding(7) var ambientOcclusionMap: texture_2d<f32>;
            @group(${material}) @binding(8) var ambientOcclusionSampler: sampler;

            @group(${material}) @binding(9) var emissiveMap: texture_2d<f32>;
            @group(${material}) @binding(10) var emissiveSampler: sampler;

            // Get the texture coordinate of a material slot after KHR_texture_transform
            fn gltfTexcoord(slot: u32, texcoord0: vec2f, texcoord1: vec2f) -> vec2f
            {
                // Code
                let r0 = material.texcoord[slot * 2u];
                let r1 = material.texcoord[slot * 2u + 1u];
                let texVec3 = vec3f(select(texcoord0, texcoord1, r0.w > 0.5), 1.0);

                return vec2f(dot(r0.xyz, texVec3), dot(r1.xyz, texVec3));
            }

            fn gltfPose(vertex: GltfVertex) -> GltfPose
            {
                // Code
                var position = vertex.position;
                var normal = vertex.normal;
                var previous = vertex.position;
                var currentMatrix: mat4x4f;
                var previousMatrix: mat4x4f;

                let currentDraw = gltfDraws[vertex.drawIndex];
                if (currentDraw.targets > 0u)
                {
                    let local = vertex.vertexIndex - currentDraw.firstVertex;
                    for (var i = 0u; i < currentDraw.targets; i++)
                    {
                        let w = gltfWeights[currentDraw.weights + i];
                        let wp = gltfWeights[currentDraw.weights + currentDraw.targets + i];
                        let base = currentDraw.morph + (i * currentDraw.vertexCount + local) * 2u;
                        let dp = gltfMorph[base].xyz;

                        position += w * dp;
                        previous += wp * dp;
                        normal += w * gltfMorph[base + 1u].xyz;
                    }
                }

                if (currentDraw.joints == GLTF_NO_SKIN)
                {
                    currentMatrix = gltfNodes[currentDraw.node].current;
                    previousMatrix = gltfNodes[currentDraw.node].previous;
                }
                else
                {
                    for (var i = 0u; i < 4u; i++)
                    {
                        let weight = vertex.weights[i];
                        if (weight > 0.0)
                        {
                            let joint = gltfJoints[currentDraw.joints + u32(vertex.joints[i])];
                            currentMatrix += joint.current * weight;
                            previousMatrix += joint.previous * weight;
                        }
                    }
                }

                // Co-factor Matrix
                let a = currentMatrix[0].xyz;
                let b = currentMatrix[1].xyz;
                let c = currentMatrix[2].xyz;
                let coFactor = mat3x3f(cross(b, c), cross(c, a), cross(a, b));
                let handedness = select(1.0, -1.0, dot(a, coFactor[0]) < 0.0);

                return GltfPose(
                    (currentMatrix * vec4(position, 1.0)).xyz,      // World
                    coFactor * normal * handedness,                 // Normal
                    (previousMatrix * vec4f(previous, 1.0)).xyz,    // Previous
                    handedness                                      // Handedness
                );
            }
        `;

        return GLTF_SHADER;
    }

    static GetBindGroupLayouts(device: GPUDevice): GltfLayouts
    {
        // Code
        let layouts = layoutCache.get(device);
        if (!layouts)
        {
            const material: GPUBindGroupLayoutEntry[] = 
            [
                {
                    binding: 0,
                    visibility: GPUShaderStage.FRAGMENT,
                    buffer: 
                    {
                        type: 'uniform'
                    }
                },
            ];

            TEXTURE_SLOTS.forEach((_, slot) => 
            {
                material.push(
                    {
                        binding: slot * 2 + 1,
                        visibility: GPUShaderStage.FRAGMENT,
                        texture: {}
                    },
                    {
                        binding: slot * 2 + 2,
                        visibility: GPUShaderStage.FRAGMENT,
                        sampler: {}
                    },
                );
            });

            layouts = 
            {
                material: device.createBindGroupLayout({ label: "glTF material", entries: material }),
                model: device.createBindGroupLayout({
                    label: "glTF model",
                    entries: [0, 1, 2, 3, 4].map((binding) => ({
                        binding,
                        visibility: GPUShaderStage.VERTEX,
                        buffer: { type: 'read-only-storage' as const }
                    }))
                })
            };

            layoutCache.set(device, layouts);
        }

        return layouts;
    }
}


