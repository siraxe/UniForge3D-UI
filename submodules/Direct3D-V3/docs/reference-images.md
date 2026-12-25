# Choosing a reference image for Direct3D-V3

Give VecShape the original RGB image to generate the coarse mesh. For Direct3D-V3, use an image editor to turn that same image into a **surface normal map** or a **white clay render**. Keep the viewpoint, framing, pose, and silhouette aligned with the original so the image matches the coarse mesh. Preserve small ridges, grooves, and folds where you want them to appear in the generated geometry.

![Three inputs for the same knight above their generated meshes. The normal-map inputs produce sharper relief on the shield and armor than the original RGB image.](../assets/inputs_compare.png)

The top row shows the original RGB image and two edited normal maps. The bottom row shows the mesh Direct3D-V3 generated from each input. Look at the engraving around the shield and the trim along the hem of the cape. **GPT-Image-2.5** produces the clearest raised details in this example. **Qwen-Image-2.1-Turbo** comes next, recovering much of the ornament, while the original RGB input produces smoother surfaces in those areas.

The CLI uses Qwen-Image-2.1-Turbo with the [normal-map prompt](../assets/prompt_normal.txt) by default. For a white clay render, use the [clay-render prompt](../assets/prompt.txt) with your image editor. If you already have a prepared reference and an aligned coarse mesh, pass them to `infer.py` with `--image` and `--coarse-mesh`.
