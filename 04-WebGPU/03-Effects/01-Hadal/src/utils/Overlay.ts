import { ImGui, ImGuiImplWeb, ImGuiImplWGPU, ImVec2, ImGuiCond, ImGuiTreeNodeFlags, ImGuiCol } from "@mori2003/jsimgui";

export class Overlay
{
    public readonly canvas: HTMLCanvasElement;
    public readonly device: GPUDevice;
    public readonly adapterInfo: GPUAdapterInfo;
    public readonly fontPath: string;
    public readonly fontSize: number;

    private bInitialized = false;
    private bShowPerformanceStats = false;
    private gpuDescription = "";

    private categories = new Map<string, Array<() => void>>();

    private HISTORY_SIZE = 120;
    private SMOOTHING_TIME_CONSTANT = 0.5;
    private HISTORY_SAMPLE_INTERVAL = 1.0 / 60.0;

    private stats = 
    {
        lastTime: 0.0,
        frameTime: 0.0,
        smoothedFrameTime: 0.0,
        currentFPS: 0.0,
        avgFPS: 0.0,
        minFPS: Number.MAX_VALUE,
        maxFPS: 0.0,
        frameCount: 0,
        accumulatedTime: 0.0,
        history: new Array(this.HISTORY_SIZE).fill(0.0),
        historyOffset: 0,
        historySampleAccumulator: 0.0 
    };

    constructor(
        _canvas: HTMLCanvasElement,
        _device: GPUDevice,
        _adapterInfo: GPUAdapterInfo,
        _fontPath: string,
        _fontSize: number
    )
    {
        this.canvas = _canvas;
        this.device = _device;
        this.adapterInfo = _adapterInfo;
        this.fontPath = _fontPath;
        this.fontSize = _fontSize;
    }

    private addItem(_categoryName: string, _drawFunc: () => void)
    {
        // Code
        if (!this.categories.has(_categoryName))
            this.categories.set(_categoryName, []);

        this.categories.get(_categoryName)!.push(_drawFunc);
    }

    public async init()
    {
        await ImGuiImplWeb.Init({ 
            canvas: this.canvas, 
            device: this.device, 
            backend: "webgpu"
        });
        ImGui.StyleColorsDark();

        if (this.fontPath)
        {
            const response = await fetch(this.fontPath)
            if (response.ok)
            {
                ImGuiImplWeb.LoadFont("Overlay.ttf", new Uint8Array(await response.arrayBuffer()));
                ImGui.GetIO().FontDefault = ImGui.GetIO().Fonts.AddFontFromFileTTF("Overlay.ttf", this.fontSize);
            }
            else
                console.log(`Overlay : Failed To Load Font ${this.fontPath} ... Fallback To Default Font !!!`);
        }

        this.gpuDescription = this.adapterInfo?.description || `${this.adapterInfo?.vendor} ${this.adapterInfo?.architecture}`.trim() || "Unknown";

        window.addEventListener("focus", this.resetPerformanceStats);
        document.addEventListener("visibilitychange", this.resetPerformanceStats);

        this.bInitialized = true;
    }

    public drawPerformanceStats()
    {
        // Code
        ImGui.Text(`GPU : ${this.gpuDescription}`);
        ImGui.Text(`Resolution : ${this.canvas?.width} x ${this.canvas?.height}`);
        ImGui.Separator();
        ImGui.Text(`FPS : ${this.stats.currentFPS.toFixed(1)}`);
        ImGui.Text(`Frame Time : ${this.stats.smoothedFrameTime.toFixed(3)} ms`);
        ImGui.Text(`Min / Max / Avg FPS : ${this.stats.frameCount > 0 ? this.stats.minFPS.toFixed(1) : "0.0"} / ${this.stats.maxFPS.toFixed(1)} / ${this.stats.avgFPS.toFixed(1)}`);
        this.drawHistory(300.0, 80.0);
    }

    public wantCaptureKeyboard()
    {
        return this.bInitialized && ImGui.GetIO().WantCaptureKeyboard;
    }

    public wantCaptureMouse()
    {
        return this.bInitialized && ImGui.GetIO().WantCaptureMouse;
    }

    //! Performance Stats
    public showPerformanceStats()
    {
        this.bShowPerformanceStats = true;
    }

    public updatePerformanceStats()
    {
        // Code
        const now = performance.now();
        if (this.stats.lastTime == 0.0)
        {
            this.stats.lastTime = now;
            return;
        }

        const deltaTime = (now - this.stats.lastTime) / 1000.0;
        this.stats.lastTime = now;
        if (deltaTime <= 0.0)
            return;

        this.stats.frameTime = deltaTime * 1000.0;

        const alpha = 1.0 - Math.exp(-deltaTime / this.SMOOTHING_TIME_CONSTANT);
        if (this.stats.smoothedFrameTime == 0.0)
            this.stats.smoothedFrameTime = this.stats.frameTime;
        else
            this.stats.smoothedFrameTime += alpha * (this.stats.frameTime - this.stats.smoothedFrameTime);

        this.stats.currentFPS = 1000.0 / this.stats.smoothedFrameTime;

        this.stats.frameCount++;

        this.stats.accumulatedTime += deltaTime;
        this.stats.avgFPS = this.stats.frameCount / this.stats.accumulatedTime;
        this.stats.minFPS = Math.min(this.stats.minFPS, this.stats.currentFPS);
        this.stats.maxFPS = Math.max(this.stats.maxFPS, this.stats.currentFPS);

        this.stats.historySampleAccumulator += deltaTime;
        if (this.stats.historySampleAccumulator >= this.HISTORY_SAMPLE_INTERVAL)
        {
            this.stats.history[this.stats.historyOffset] = this.stats.currentFPS;
            this.stats.historyOffset = (this.stats.historyOffset + 1) % this.HISTORY_SIZE;
            this.stats.historySampleAccumulator %= this.HISTORY_SAMPLE_INTERVAL;
        }
    }

    public resetPerformanceStats = (): void =>
    {
        // Code
        this.stats.lastTime = 0.0;
        this.stats.frameTime = 0.0;
        this.stats.smoothedFrameTime = 0.0;
        this.stats.currentFPS = 0.0;
        this.stats.avgFPS = 0.0;
        this.stats.minFPS = Number.MAX_VALUE;
        this.stats.maxFPS = 0.0;
        this.stats.frameCount = 0;
        this.stats.accumulatedTime = 0.0;
        this.stats.history.fill(0.0);
        this.stats.historyOffset = 0;
        this.stats.historySampleAccumulator = 0.0;
    }

    private drawHistory(width: number, height: number)
    {
        // Code
        const history = this.stats.history;
        const scaleMax = Math.max(this.stats.maxFPS * 1.2, 60.0);

        const origin = ImGui.GetCursorScreenPos();
        const x0 = origin.x;
        const y0 = origin.y;
        const drawList = ImGui.GetWindowDrawList();

        // Background
        drawList.AddRectFilled(new ImVec2(x0, y0), new ImVec2(x0 + width, y0 + height), ImGui.GetColorU32(ImGuiCol.FrameBg));

        const point = (i: number) =>
        {
            const fps = history[(this.stats.historyOffset + i) % this.HISTORY_SIZE];
            return new ImVec2(
                x0 + (i / (this.HISTORY_SIZE - 1)) * width,
                y0 + height * (1.0 - Math.min(fps / scaleMax, 1.0))
            );
        };

        const lineColor = ImGui.GetColorU32(ImGuiCol.PlotLines);
        let previous = point(0);
        for (let i = 1; i < this.HISTORY_SIZE; i++)
        {
            const current = point(i);
            drawList.AddLine(previous, current, lineColor, 1.0);
            previous = current;
        }

        ImGui.Dummy(new ImVec2(width, height));
    }

    //! Widgets
    public addText(_categoryName: string, _text: string)
    {
        // Code
        this.addItem(_categoryName, () => ImGui.Text(_text));
    }

    public addDynamicText(_categoryName: string, _label: string, _valueFunc: () => string)
    {
        // Code
        this.addItem(_categoryName, () => ImGui.Text(`${_label} : ${_valueFunc()}`));
    }

    public addRadioButton(_categoryName: string, _label: string, _isActiveFunc: () => boolean, _callback: () => void, _sameLine = false)
    {
        // Code
        this.addItem(_categoryName, () => 
        {
            if (_sameLine)
                ImGui.SameLine();
            if (ImGui.RadioButton(_label, _isActiveFunc()))
                _callback();
        });
    }

    public addColorEdit3(_categoryName: string, _label: string, _colorArray: Float32Array, _callback?: () => void)
    {
        // Code
        this.addItem(_categoryName, () =>
        {
            const rgb: [number, number, number] = [_colorArray[0], _colorArray[1], _colorArray[2]];
            if (ImGui.ColorEdit3(_label, rgb))
            {
                _colorArray[0] = rgb[0];
                _colorArray[1] = rgb[1];
                _colorArray[2] = rgb[2];
                if (_callback)
                    _callback();
            }
        });
    }

    public addSpacing(_categoryName: string)
    {
        // Code
        this.addItem(_categoryName, () => ImGui.Separator());
    }

    public newFrame()
    {
        // Code
        if (!this.bInitialized)
            return;

        ImGuiImplWeb.BeginRender();

        ImGui.SetNextWindowPos(new ImVec2(10.0, 10.0), ImGuiCond.FirstUseEver);
        ImGui.Begin("VkSemaphore: Abyss");
        {
            if (this.bShowPerformanceStats && ImGui.CollapsingHeader("Performance", ImGuiTreeNodeFlags.DefaultOpen))
                this.drawPerformanceStats();

            for (const [categoryName, items] of this.categories)
            {
                if (!ImGui.CollapsingHeader(categoryName, ImGuiTreeNodeFlags.DefaultOpen))
                    continue;

                for (const drawFunc of items)
                    drawFunc();
            }
        }   
        ImGui.End();     
    }

    public render(passEncoder: GPURenderPassEncoder)
    {
        // Code
        if (!this.bInitialized)
            return;

        ImGuiImplWeb.EndRender(passEncoder);
    }

    public destroy()
    {
        // Code
        if (!this.bInitialized)
            return;

        window.removeEventListener("focus", this.resetPerformanceStats);
        document.removeEventListener("visibilitychange", this.resetPerformanceStats);

        ImGuiImplWGPU.Shutdown();
        ImGui.DestroyContext();
        this.categories.clear();
        this.bInitialized = false;
    }

}

