import { mat4, vec3 } from "gl-matrix";

export function degreeToRadians(degrees: number)
{
    return (degrees * (Math.PI / 180.0));
}

export class Camera
{
    private CAMERA_START_EYE;
    private CAMERA_START_TARGET;
    public MOUSE_SENSITIVITY;
    public MAX_PITCH;

    private position;
    private yaw;
    private pitch;
    private speed;

    private pressedKeys;
    private bMouseLook;

    constructor()
    {
        this.CAMERA_START_EYE = vec3.fromValues(0.4, 1.7, 7.2);
        this.CAMERA_START_TARGET = vec3.fromValues(-4.0, -0.25, 0.8);
        this.MOUSE_SENSITIVITY = 0.0025;
        this.MAX_PITCH = degreeToRadians(89.0);

        this.position = vec3.create();
        this.yaw = 0.0;
        this.pitch = 0.0;
        this.speed = 20.0;

        this.pressedKeys = new Set<string>();
        this.bMouseLook = false;
    }

    public reset()
    {
        // Code
        vec3.copy(this.position, this.CAMERA_START_EYE);

        const forward = vec3.sub(vec3.create(), this.CAMERA_START_TARGET, this.CAMERA_START_EYE);
        vec3.normalize(forward, forward);

        this.pitch = Math.asin(forward[1]);
        this.yaw = Math.atan2(forward[0], -forward[2]);
    }

    public update(dt: number, viewMatrix: mat4)
    {
        // Code
        const forward = vec3.fromValues(
            Math.sin(this.yaw) * Math.cos(this.pitch),
            Math.sin(this.pitch),
            -Math.cos(this.yaw) * Math.cos(this.pitch)
        );

        const right = vec3.fromValues(Math.cos(this.yaw), 0.0, Math.sin(this.yaw));
        const up = vec3.fromValues(0.0, 1.0, 0.0);

        const move = vec3.create();
        if (this.pressedKeys.has("KeyW")) vec3.add(move, move, forward);
        if (this.pressedKeys.has("KeyS")) vec3.sub(move, move, forward);
        if (this.pressedKeys.has("KeyD") || this.pressedKeys.has("ArrowRight")) vec3.add(move, move, right);
        if (this.pressedKeys.has("KeyA") || this.pressedKeys.has("ArrowLeft")) vec3.sub(move, move, right);
        if (this.pressedKeys.has("ArrowUp")) vec3.add(move, move, up);
        if (this.pressedKeys.has("ArrowDown")) vec3.sub(move, move, up);

        if (vec3.length(move) > 0.0)
        {
            vec3.normalize(move, move);
            const boost = (this.pressedKeys.has("ShiftLeft") || this.pressedKeys.has("ShiftRight")) ? 4.0 : 1.0;
            vec3.scaleAndAdd(this.position, this.position, move, this.speed * boost * dt);
        }

        const target = vec3.add(vec3.create(), this.position, forward);
        mat4.lookAt(viewMatrix, this.position, target, up);
    }

    public look(dx: number, dy: number)
    {
        // Code
        this.yaw += dx * this.MOUSE_SENSITIVITY;
        this.pitch -= dy * this.MOUSE_SENSITIVITY;
        this.pitch = Math.max(-this.MAX_PITCH, Math.min(this.MAX_PITCH, this.pitch));
    }

    public changeSpeed(dt: number)
    {
        // Code
        this.speed *= Math.pow(1.15, -Math.sign(dt));
        this.speed = Math.max(0.1, Math.min(100.0, this.speed));
    }

    public getPosition()
    {
        // Code
        return this.position;
    }

    public getSpeed()
    {
        // Code
        return this.speed;
    }

    public addKeys(eventCode: KeyboardEvent["code"])
    {
        // Code
        this.pressedKeys.add(eventCode);
    }

    public removeKeys(eventCode: KeyboardEvent["code"])
    {
        // Code
        this.pressedKeys.delete(eventCode);
    }

    public clearKeys()
    {
        // Code
        this.pressedKeys.clear();
        this.disableMouseLook();
    }

    public enableMouseLook()
    {
        // Code
        this.bMouseLook = true;
    }

    public disableMouseLook()
    {
        // Code
        this.bMouseLook = false;
    }

    public isMouseLookEnabled()
    {
        // Code
        return this.bMouseLook;
    }
};

