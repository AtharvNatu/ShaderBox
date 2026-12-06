import { mat4 } from "gl-matrix";
import { Shaders } from "./utils/ShaderImporter.js"
import { Assets } from "./utils/AssetLoader.js"
import { Overlay } from "./utils/Overlay.js"
import { loadGltf, gltfLayouts, gltfShaderLibrary, gltfVertexLayout, type GltfModel } from "./utils/Gltf.js";
import { degreeToRadians, Camera } from "./utils/Camera.js";

//* Global Variables
let canvas: HTMLCanvasElement;
var bFullscreen = false;
var canvas_original_width: number;
var canvas_original_height: number;

//! WebGPU Related
var clearColor: { r: number; g: number; b: number; a: number; };
let device: GPUDevice;
let context: GPUCanvasContext | null = null;
let queue: GPUQueue;
let canvasFormat: GPUTextureFormat;
let animationFrameId: number | null = null;

let render_pipeline: GPURenderPipeline;
let depthTexture: GPUTexture;

let buffer_ubo: GPUBuffer;
let bindGroup_ubo: GPUBindGroup;

const viewMatrix =  mat4.create();
const projectionMatrix =  mat4.create();
const viewProjectionMatrix = mat4.create();

// viewProjection (16) + light direction(4)
const uniformData = new Float32Array(20);
let lastTime = 0;

//! Camera
let camera: Camera;

//! Overlay Related
let overlay: Overlay;

//! glTF Related
let seabedModel: GltfModel;
let stationModel: GltfModel;
let submersibleModel: GltfModel;
let glTFModels: GltfModel[] = [];

async function main(): Promise<void>
{
    // Code

    // Get Canvas
    const canvasElement = document.getElementById("ADN") as HTMLCanvasElement;
    if (!(canvasElement instanceof HTMLCanvasElement))
        throw Error("Failed To Obtain Canvas !!!");

    canvas = canvasElement;

    // Backup Canvas Dimensions
    canvas_original_width = canvas.width;
    canvas_original_height = canvas.height;

    //! Camera
    camera = new Camera();

    // Register Event Listeners
    window.addEventListener("keydown", keyDown, false);
    window.addEventListener("keyup", keyUp, false);
    window.addEventListener("blur", clearKeys, false);
    window.addEventListener("resize", resize, false);

    canvas.addEventListener("pointerdown", pointerDown, false);
    canvas.addEventListener("pointermove", pointerMove, false);
    canvas.addEventListener("pointerup", pointerUp, false);
    canvas.addEventListener("pointercancel", pointerUp, false);
    canvas.addEventListener("wheel", wheel, { passive: false });
    canvas.addEventListener("contextmenu", preventContextMenu, false);

    //* Best practices for WebGPU during full screen mode
    document.addEventListener("fullscreenchange", onFullScreenChange);

    //! Initialize WebGPU

    //* Step - 1 : Get GPU Interface
    const gpu = navigator.gpu;
    if (gpu == null)
    {
        console.log("WebGPU Is Not Supported By This Browser !!!");
        throw Error("WebGPU Is Not Supported By This Browser !!!");
    }
    else
        console.log("WebGPU Supported");

    //* Step - 2 : Get GPUAdapter Object From GPU Interface
    const adapter = await gpu.requestAdapter();
    if (adapter == null)
    {
        console.log("Failed to get GPUAdapter object !!!");
        throw Error("Failed to get GPUAdapter object !!!");
    }
    else
        console.log("GPUAdapter Instance Successfully Acquired");

    const adapterInfo = adapter.info;
    console.log("WebGPU Device Information");
    console.log("---------------------------------------");
    console.log(`Vendor : ${adapterInfo.vendor}`);
    console.log(`Architecture : ${adapterInfo.architecture}`);
    console.log(`Description : ${adapterInfo.description}`);
    console.log("---------------------------------------");

    //* Step - 3 : Get GPU Device Object From Adapter
    device = await adapter.requestDevice();
    if (device == null)
    {
        console.log("Failed To Get GPU Device From Adapter !!!");
        throw Error("Failed To Get GPU Device From Adapter !!!");
    }
    else
        console.log("GPU Device Successfully Initialized");
        
    //* Step - 4 : Listener To Handle Lost Devices
    device.addEventListener("uncapturederror", onUncapturedError);
    device.lost.then(onDeviceLost);

    // Initialize
    await initialize();

    //! ImGui overlay
    overlay = new Overlay(canvas, device, adapterInfo, Assets.fontURL, 20.0);
    await overlay.init();
    overlay.showPerformanceStats();
    registerOverlayControls();

    // Warmup Resize
    resize();

    // Display
    display();

}

function onUncapturedError(event: GPUUncapturedErrorEvent)
{
    // Code
    console.error("WebGPU Uncaptured Error : ", event.error.message);
}

function onDeviceLost(info: GPUDeviceLostInfo)
{
    // Code
    console.warn("WebGPU Device Lost : ", info.reason, ", Message : ", info.message);

    if (animationFrameId != null)
    {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }

    overlay.destroy();
}

function toggleFullScreen()
{
    // Code
    var fullscreen_element = document.fullscreenElement;               
    
    if (fullscreen_element == null)
    {
        if (canvas.requestFullscreen)
            canvas.requestFullscreen();
    }
    else
    {
        if (document.exitFullscreen)
            document.exitFullscreen();
    }                    
}

function onFullScreenChange()
{
    // Code
    var fullscreen_element = document.fullscreenElement;                               
    if (fullscreen_element == null)
        bFullscreen = false;
    else
        bFullscreen = true;

    resize();
}

async function initialize()
{
    // Code

    //* Step - 5 : Get GPUQueue Object (Synchronous)
    queue = device.queue;
    console.log("GPUQueue Acquired Successfully");

    //* Step - 6 : Get WebGPU Context
    context = canvas.getContext("webgpu");
    if (context == null)
    {
        console.log("Failed To Get WebGPU Context From Canvas !!!");
        throw Error("Failed To Get WebGPU Context From Canvas !!!");
    }
    else
        console.log("WebGPU Context Successfully Initialized");

    //! Step - 7 : Force ImGui Pipeline canvas format
    canvasFormat = "bgra8unorm";

    //* Step - 8 : Configure Canvas Using The Format
    const canvasConfiguration: GPUCanvasConfiguration = 
    {
        device: device,
        format: canvasFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        alphaMode: "opaque"
    };

    context.configure(canvasConfiguration);

    //* Step - 9 : Define the clear color
    clearColor = 
    { 
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0
    };

    submersibleModel = await loadGltf(device, Assets.submersible);
    stationModel = await loadGltf(device, Assets.station);
    seabedModel = await loadGltf(device, Assets.seabed);
    
    glTFModels = [ submersibleModel, stationModel, seabedModel ];

    if (submersibleModel.animations.length > 0)
        submersibleModel.play(0, { loop: true });

    // Shader Module: glTF Library (material = group 1, model = group 2) + Model Shader
    const shaderModule = device.createShaderModule({
        label: "Model Shader",
        code: gltfShaderLibrary({ material: 1, model: 2}) + Shaders.gltfWGSL
    });

    const info = await shaderModule.getCompilationInfo();
    const shaderErrors = info.messages.filter((m) => m.type === "error");
    if (shaderErrors.length)
        throw Error("Model Shader : " + shaderErrors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));

    // UBO
    buffer_ubo = createUniformBuffer(uniformData.byteLength);
    if (buffer_ubo == null)
        throw Error("Failed To Create Uniform Buffer !!!");
    else
        console.log("Uniform Buffer Successfully Created");

    const bindGroupLayout_ubo = createBindGroupLayout(0, GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, "uniform");
    if (bindGroupLayout_ubo == null)
        throw Error("Failed To Create Bind Group Layout For Uniform Buffer !!!");
    else
        console.log("Bind Group Layout For Uniform Buffer Successfully Created");

    bindGroup_ubo = createBindGroup(buffer_ubo, 0, uniformData.byteLength, 0, bindGroupLayout_ubo);
    if (bindGroup_ubo == null)
        throw Error("Failed To Create Bind Group For Uniform Buffer !!!");
    else
        console.log("Bind Group For Uniform Buffer Successfully Created");
    //* ---------------------------------------------------------------------------------------------------------------------------------

    //* Step - 2: Pipeline Layout for glTF

    const layouts = gltfLayouts(device);

    //* Step - 2A: Pipeline Layout Descriptor
    const pipelineLayoutDescriptor_graphics = 
    {
        label: "Model Pipeline Layout",
        bindGroupLayouts:
        [
            bindGroupLayout_ubo,
            layouts.material,
            layouts.model
        ]
    };

    //* Step - 2B: Pipeline Layout
    const pipelineLayout_graphics = device.createPipelineLayout(pipelineLayoutDescriptor_graphics);
    if (pipelineLayout_graphics == null)
    {
        console.log("Failed To Create Pipeline Layout For glTF !!!");
        throw Error("Failed To Create Pipeline Layout For glTF !!!");
    }
    else
        console.log("Pipeline Layout For glTF Successfully Created");

    //! Render Pipeline

    //* Step - 1 : Pipeline Descriptor / PSO

    //* Vertex Shader State
    const vertexShaderState: GPUVertexState = 
    {
        module: shaderModule,
        entryPoint: "vs",
        buffers: 
        [
            gltfVertexLayout
        ]
    };

    //* Fragment Shader State
    const colorTargetState: GPUColorTargetState = 
    {
        format: canvasFormat
    };

    const fragmentShaderState: GPUFragmentState = 
    {
        module: shaderModule,
        entryPoint: "fs",
        targets:
        [
            colorTargetState
        ]
    };

    //* Primitive State
    const primitiveState: GPUPrimitiveState = 
    {
        frontFace: "ccw",    // Counter-Clockwise
        cullMode: "none",    // No Culling
        topology: "triangle-list"
    };

    //* Depth-Stencil State
    const depthStencilState: GPUDepthStencilState = 
    {
        depthWriteEnabled: true,
        depthCompare: "less",
        format: "depth24plus-stencil8"
    };

    //* Step - 1E: PSO
    const pipelineDescriptor: GPURenderPipelineDescriptor = 
    {
        layout: pipelineLayout_graphics,
        vertex: vertexShaderState,
        fragment: fragmentShaderState,
        primitive: primitiveState,
        depthStencil: depthStencilState
    };

    render_pipeline = device.createRenderPipeline(pipelineDescriptor);
    if (render_pipeline == null)
    {
        console.log("Failed To Create Render Pipeline !!!");
        throw Error("Failed To Create Render Pipeline !!!");
    }
    else
        console.log("Render Pipeline Successfully Created");
}

function createUniformBuffer(_uniformBufferSize: number)
{
    // Code
    const bufferDescriptor = 
    {
        size: _uniformBufferSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    };

    return device.createBuffer(bufferDescriptor);
}

function createBindGroupLayout(_bindingIndex: number, _shaderStageVisibility: number, _bufferType: GPUBufferBindingType)
{
    // Code

    //* Step - 1A: Bind Group Layout Entry
    const bindGroupLayoutEntry: GPUBindGroupLayoutEntry = 
    {
        binding: _bindingIndex,
        visibility: _shaderStageVisibility,
        buffer:  
        {
            type: _bufferType
        }
    };

    //* Step - 1B: Bind Group Layout Descriptor
    const bindGroupLayoutDescriptor: GPUBindGroupLayoutDescriptor = 
    {
        entries: 
        [
            bindGroupLayoutEntry
        ]
    };

    //* Step - 1C: Bind Group Layout
    return device.createBindGroupLayout(bindGroupLayoutDescriptor);
}

function createBindGroup(_buffer: GPUBuffer, _offset: number, _size: number, _binding: number, _bindGroupLayout: GPUBindGroupLayout)
{
    // Code

    //* Step - 1A: Buffer Binding Property
    const bufferBinding = 
    {
        buffer: _buffer,
        offset: _offset,
        size: _size
    };

    //* Step - 1B: Buffer Binding Entry
    const bindGroupEntry = 
    {
        binding: _binding,
        resource: bufferBinding
    };

    //* Step - 1C: Buffer Binding Descriptor
    const bindGroupDescriptor = 
    {
        layout: _bindGroupLayout,
        entries:
        [
            bindGroupEntry
        ]
    };

    //* Step - 1D: Bind Group
    return device.createBindGroup(bindGroupDescriptor);
}

function resize()
{
    // Code
    overlay.resetPerformanceStats();

    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;

    //* Depth Texture
    if (device != null)
    {
        if (depthTexture != null)
            depthTexture.destroy();

        // Depth Texture Descriptor
        const depthTextureDescriptor: GPUTextureDescriptor = 
        {
            size: [canvas.width, canvas.height, 1],
            dimension: "2d",
            format: "depth24plus-stencil8",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
        };

        // Create Depth Texture
        depthTexture = device.createTexture(depthTextureDescriptor);
        if (depthTexture == null)
        {
            console.log("Failed To Create Depth Texture !!!");
            throw Error("Failed To Create Depth Texture !!!");
        }
    }

    if (projectionMatrix != null)
        mat4.perspectiveZO(projectionMatrix, degreeToRadians(45.0), canvas.width / canvas.height, 0.1, 100.0);
}

function display()
{
    // Code
    if (device == null || context == null)
        return;

    let now = performance.now();
    const dt = lastTime ? Math.min((now - lastTime) / 1000.0, 0.1) : 0.0;
    lastTime = now;
    update(dt);

    overlay.updatePerformanceStats();

    //* Step - 10 : Get Command Encoder Of The Device (Created per frame due to async nature)
    const commandEncoder = device.createCommandEncoder();
    if (commandEncoder == null)
    {
        console.log("Failed To Get Command Encoder From Device !!!");
        throw Error("Failed To Get Command Encoder From Device !!!");
    }

    const swapchainTextureView = context.getCurrentTexture().createView();

    //* Step - 11 : Create Renderpass Color Attachment
    const renderPassColorAttachment: GPURenderPassColorAttachment = 
    {
        view: swapchainTextureView,
        clearValue: clearColor,
        loadOp: "clear",
        storeOp: "store"
    };

    //* Create Renderpass Depth Attachment
    const renderPassDepthAttachment: GPURenderPassDepthStencilAttachment = 
    {
        view: depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
        stencilClearValue: 0,
        stencilLoadOp: "clear",
        stencilStoreOp: "store"
    };

    //* Step - 12 : Create Renderpass Descriptor (GPURenderPassDescriptor)
    const renderPassDescriptor: GPURenderPassDescriptor = 
    {
        colorAttachments: [renderPassColorAttachment],
        depthStencilAttachment:  renderPassDepthAttachment
    };

    //* Step - 13 : Begin The Render Pass
    const renderPassEncoder = commandEncoder.beginRenderPass(renderPassDescriptor);
    {
        renderPassEncoder.setPipeline(render_pipeline);
        renderPassEncoder.setViewport(0, 0, canvas.width, canvas.height, 0.0, 1.0);
        renderPassEncoder.setScissorRect(0, 0, canvas.width, canvas.height);
        renderPassEncoder.setBindGroup(0, bindGroup_ubo);

        //* Model Drawing
        for (const model of glTFModels)
            model.draw(renderPassEncoder, model.draws, { material: 1, model: 2 });
    }
    renderPassEncoder.end();

    //! Overlay Pass
    overlay.newFrame();

    const overlayRenderPassColorAttachment: GPURenderPassColorAttachment = 
    {
        view: swapchainTextureView,
        loadOp: "load",
        storeOp: "store"
    };

    const overlayRenderPassDescriptor: GPURenderPassDescriptor = 
    {
        colorAttachments: [overlayRenderPassColorAttachment]
    };

    const overlayPassEncoder = commandEncoder.beginRenderPass(overlayRenderPassDescriptor);
    {
        overlay.render(overlayPassEncoder);
    }
    overlayPassEncoder.end();

    //* Step - 14 : Finish The Command Encoder And Submit To Queue
    queue.submit([commandEncoder.finish()]);

    //! Animation Loop
    animationFrameId = requestAnimationFrame(display);
}

function update(dt: number)
{
    // Code
    for (const model of glTFModels)
        model.update(dt); 

    camera.update(dt, viewMatrix);

    mat4.multiply(viewProjectionMatrix, projectionMatrix, viewMatrix);

    uniformData.set(viewProjectionMatrix, 0);
    uniformData.set([0.4, 0.8, 0.45, 0.0], 16);   // light direction
    queue.writeBuffer(buffer_ubo, 0, uniformData);
}


function uninitialize()
{
    // Code
    if (animationFrameId != null)
    {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }

    //* Unregister handlers
    window.removeEventListener("keydown", keyDown, false);
    window.removeEventListener("keyup", keyUp, false);
    window.removeEventListener("blur", clearKeys, false);
    window.removeEventListener("resize", resize, false);
    canvas.removeEventListener("pointerdown", pointerDown, false);
    canvas.removeEventListener("pointermove", pointerMove, false);
    canvas.removeEventListener("pointerup", pointerUp, false);
    canvas.removeEventListener("pointercancel", pointerUp, false);
    canvas.removeEventListener("wheel", wheel);
    canvas.removeEventListener("contextmenu", preventContextMenu, false);
    document.removeEventListener("fullscreenchange", onFullScreenChange);

    if (depthTexture)
        depthTexture.destroy();

    //* Unconfigure/Destroy Context
    if (context != null)
    {
        context.unconfigure();
        context = null;
    }

    //* Step - 15 : Destroy The Device
    if (device != null)
    {
        overlay.destroy();
        for (const model of glTFModels)
            model.destroy();
        device.destroy();
    }
}

function registerOverlayControls()
{
    // Code
    overlay.addText("Camera", "Drag: Look | WASD: Move | Space/C: Up/Down");
    overlay.addText("Camera", "Shift: Fast | Wheel: Speed | R: Reset");
    overlay.addDynamicText("Camera", "Speed", () => camera.speed.toFixed(2));
    overlay.addDynamicText("Camera", "Position", () =>
    `${camera.position[0].toFixed(2)}, ${camera.position[1].toFixed(2)}, ${camera.position[2].toFixed(2)}`);
}

function keyDown(event: KeyboardEvent)
{
    // Code
    if (overlay.wantCaptureKeyboard())
        return;

    camera.addKeys(event.code);

    // Stop Space from scrolling the page
    if (event.code === "Space")
        event.preventDefault();

    switch(event.key)
    {
        case 'f':
        case 'F':
            toggleFullScreen();
        break;

        case 'r':
        case 'R':
            camera.reset();
        break;

        case 'q':
        case 'Q':
            uninitialize();
            window.close(); // Not Applicable For All Browsers
        break;
            
    }
}

function keyUp(event: KeyboardEvent)
{
    // Code
    camera.removeKeys(event.code);
}

function clearKeys()
{
    // Code
    camera.clearKeys();
}

function pointerDown(event: PointerEvent)
{
    // Code
    if (overlay.wantCaptureMouse())
        return;

    if (event.button !== 0 && event.button !== 2)
        return;

    camera.enableMouseLook();
    canvas.setPointerCapture(event.pointerId);
}

function pointerMove(event: PointerEvent)
{
    // Code
    if (!camera.isMouseLookEnabled())
        return;

    camera.yaw += event.movementX * camera.MOUSE_SENSITIVITY;
    camera.pitch -= event.movementY * camera.MOUSE_SENSITIVITY;
    camera.pitch = Math.max(-camera.MAX_PITCH, Math.min(camera.MAX_PITCH, camera.pitch));
}

function pointerUp(event: PointerEvent)
{
    // Code
    camera.disableMouseLook();
    if (canvas.hasPointerCapture(event.pointerId))
        canvas.releasePointerCapture(event.pointerId);
}

function wheel(event: WheelEvent)
{
    // Code
    if (overlay.wantCaptureMouse())
        return;

    event.preventDefault();
    camera.speed *= Math.pow(1.15, -Math.sign(event.deltaY));
    camera.speed = Math.max(0.1, Math.min(100.0, camera.speed));
}

function preventContextMenu(event: MouseEvent)
{
    // Code
    event.preventDefault();
}

main().catch(console.error);

