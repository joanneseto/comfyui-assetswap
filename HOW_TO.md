# How to set up and run AssetSwap

This guide goes from an empty ComfyUI to your first AssetSwap image. It takes about 20 minutes, most of it downloading models.

**You need:** [ComfyUI](https://www.comfy.org/download) 0.49 or newer, an NVIDIA GPU with 8 GB VRAM or more, and about 15 GB of free disk space.

---

## 1. Load the workflow

Drag [`example_workflows/AssetSwap.json`](example_workflows/AssetSwap.json) onto the ComfyUI canvas.

You can also drag in [`downloads/AssetSwap_drag_into_ComfyUI.png`](downloads/AssetSwap_drag_into_ComfyUI.png): the whole workflow is stored inside the image.

Red nodes or a "missing" message are normal at this point. The next two steps fix them.

## 2. Install the custom node packs

1. Open **Manager → Install Missing Custom Nodes**.
2. Install everything it lists. These four packs should appear:
   - ComfyUI-Impact-Pack
   - ComfyUI-Impact-Subpack
   - comfyui-inpaint-nodes
   - comfyui_controlnet_aux
3. Restart ComfyUI.

Without the Manager, run `git clone` with each link below into `ComfyUI/custom_nodes/`:

| Pack | Link |
|---|---|
| ComfyUI-Impact-Pack | https://github.com/ltdrdata/ComfyUI-Impact-Pack |
| ComfyUI-Impact-Subpack | https://github.com/ltdrdata/ComfyUI-Impact-Subpack |
| comfyui-inpaint-nodes | https://github.com/Acly/comfyui-inpaint-nodes |
| comfyui_controlnet_aux | https://github.com/Fannovel16/comfyui_controlnet_aux |

## 3. Download the models

Put each file in the folder shown, inside `ComfyUI/models/`. **Rename the ControlNet files exactly as shown**, so the workflow finds them without reselecting.

| Save as | Folder | Download |
|---|---|---|
| `JuggernautXL_Ragnarok_ByRunDiffusion.safetensors` | `checkpoints/` | [Juggernaut XL on Civitai](https://civitai.com/models/133005/juggernaut-xl) (any SDXL checkpoint works) |
| `sam3.1_multiplex_fp16.safetensors` | `checkpoints/` | [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) |
| `xinsir-openpose-sdxl-1.0.safetensors` | `controlnet/` | [xinsir openpose](https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0): `diffusion_pytorch_model.safetensors` |
| `xinsir-depth-sdxl-1.0.safetensors` | `controlnet/` | [xinsir depth](https://huggingface.co/xinsir/controlnet-depth-sdxl-1.0): `diffusion_pytorch_model.safetensors` |
| `xinsir-canny-sdxl-1.0-v2.safetensors` | `controlnet/` | [xinsir canny](https://huggingface.co/xinsir/controlnet-canny-sdxl-1.0): `diffusion_pytorch_model_V2.safetensors` |
| `big-lama.pt` | `inpaint/` | [big-lama.pt](https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt) |
| `face_yolov8m.pt` | `ultralytics/bbox/` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) |

The pose and depth detectors (DWPose, Depth Anything V2) download by themselves on the first run.

After downloading, press **R** in ComfyUI to refresh the model lists.

## 4. Add the example images

Copy both files from [`examples/`](examples/) into `ComfyUI/input/`:

- `assetswap_pose_reference.png`: the pose to copy.
- `assetswap_example_product.png`: the product to insert (PNG with transparency, 1024 × 1024, already placed in the frame).

## 5. Run it

Press **Run**. The first run takes a few minutes because models load and detectors download. After that it takes about 1–2 minutes on an 8 GB GPU.

The result appears in **FINAL**. Every pass is saved to `ComfyUI/output/pose_product_comp/`, and the breakdown sheet shows them all side by side.

---

## Use your own product

1. **Render or cut out your product** as a PNG with transparency, 1024 × 1024, placed where it should sit in the picture (for example in the hand). If you render it in 3D, light it roughly like the scene.
2. Load it in **INSERT IMAGE**.
3. In **Step 1**, describe the person holding a **stand-in of about the same size and shape** as your product ("a small rounded black case", "a slim bottle"…). The hand is then already posed right for the swap.
4. In **Step 3**, set the words:
   - **in-front word:** what stays on top of your product, usually `hand`;
   - **object word:** what the stand-in is called, for example `case`.
5. Run.

## Use your own pose or character

- **Pose:** load any photo in **POSE REFERENCE**. Only the pose is used, not the person.
- **Character:** select the LoRA node (it's off by default), press **Ctrl+B** to turn it on, pick your character LoRA, and put its trigger word at the start of the Step 1 and Step 2 prompts.

## Fixing results

| Problem | What to change |
|---|---|
| Hand looks wrong | **Step 7:** change the hand seed, or lower *hand redraw* (0.4 = closer to the original). Only this step re-runs. |
| Face is off | **Step 2:** change the seed or lower *face redraw*. |
| Bits of the old object are left at the edge | **Step 4:** raise *erase grow*. |
| Fingers get cut off in front of the product | **Step 3:** lower *hand detect threshold* (finds more of the hand). |
| Product looks pasted on | **Step 6:** raise *blend strength* (0.25 subtle, 0.5 strong) or *blend softness*. |
| Blend bleeds onto the product | **Step 6:** raise *product protect*. |
| Pose isn't followed | **Step 1:** raise *pose strength*, or *pose stops at* (closer to 1). |
| Out of memory | Close other GPU apps, or start ComfyUI with `--lowvram`. |
