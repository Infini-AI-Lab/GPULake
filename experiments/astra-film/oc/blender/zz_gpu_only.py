"""Film harness rule: Blender never computes on CPUs (they are shared with the whole cluster).
Bundled startup module: without an NVIDIA GPU Blender exits at once; with one, Cycles always renders on the GPU
(CUDA; OPTIX only where asked and the board has RT cores: on an H200 it is far slower), whatever the .blend or a script sets."""
import glob, os, re, sys
import bpy
from bpy.app.handlers import persistent

MSG = ("blender: not allowed here. Blender runs only on a GPU, never on CPUs (shared by the whole cluster): run it in a "
       "gpulake GPU job (gpurun), where Cycles renders on CUDA/OPTIX and EEVEE on the GPU.")


def _cuda_cache():
    """Blender ships no CUDA kernel for some GPUs (H200, sm_90): the driver then compiles one from PTX on the CPU for
    minutes. Keep that compiled kernel in a shared cache so it is built once, not in every job."""
    for d in ("/cuda-cache", "/work/.cuda-cache"):
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                os.environ.setdefault("CUDA_CACHE_PATH", d)
                os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))
                return
        except OSError:
            pass


def _gpu_present():
    return bool(glob.glob("/dev/nvidia[0-9]*"))


NO_RT = re.compile(r"\b(A100|A800|H100|H200|H800|GH200|B200|B100)\b")   # datacenter boards without ray-tracing cores


def _force_gpu(*_):
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except Exception:
        return
    asked = prefs.compute_device_type                # what the job chose (--cycles-device), or NONE/CPU
    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()
    cuda = [d for d in prefs.devices if d.type == "CUDA"]
    if not cuda:
        sys.stderr.write("blender: no CUDA device found; refusing to render on the CPU\n")
        os._exit(3)
    kind = "CUDA"
    if asked == "OPTIX" and not any(NO_RT.search(d.name) for d in cuda):
        kind = "OPTIX"                                # RTX/L40: OptiX is faster; on H200 it crawls (no RT cores)
    prefs.compute_device_type = kind
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == kind
    for sc in bpy.data.scenes:
        try:
            sc.cycles.device = "GPU"
        except Exception:
            pass


@persistent
def _on_load(*_):
    _force_gpu()


@persistent
def _on_render(scene, *_):
    _force_gpu()
    if getattr(scene.render, "engine", "") == "CYCLES" and scene.cycles.device != "GPU":
        sys.stderr.write("blender: Cycles must render on the GPU\n")
        os._exit(3)


def register():
    if not _gpu_present():
        sys.stderr.write(MSG + "\n")
        sys.stderr.flush()
        os._exit(3)
    _cuda_cache()
    bpy.app.handlers.load_post.append(_on_load)
    bpy.app.handlers.render_init.append(_on_render)
    bpy.app.handlers.render_pre.append(_on_render)
    bpy.app.timers.register(lambda: (_force_gpu(), None)[1], first_interval=0.0)


def unregister():
    pass
