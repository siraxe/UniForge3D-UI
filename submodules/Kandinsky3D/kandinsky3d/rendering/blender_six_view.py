"""Render the six fixed geometry-conditioning views required by the texture DiT."""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector


def add_aov(name, output_socket, materials):
    layer = bpy.context.scene.view_layers["ViewLayer"]
    bpy.ops.scene.view_layer_add_aov()
    aov = layer.aovs[-1]
    aov.name = name
    for material in materials:
        nodes = material.node_tree.nodes
        output = nodes.new("ShaderNodeOutputAOV")
        output.name = name
        material.node_tree.links.new(output_socket(material), output.inputs["Color"])


def camera_matrix(camera):
    location, rotation = camera.matrix_world.decompose()[0:2]
    r_world_to_camera = rotation.to_matrix().transposed()
    translation = (r_world_to_camera @ location) * -1
    return np.asarray([list(r_world_to_camera[row]) + [translation[row]] for row in range(3)], np.float32)


def load_exr_pixels(path):
    image = bpy.data.images.load(path, check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    pixels = np.empty((height, width, 4), dtype=np.float32)
    image.pixels.foreach_get(pixels.reshape(-1))
    bpy.data.images.remove(image)
    return np.flipud(pixels)


def main(mesh_path, output_dir, resolution):
    os.makedirs(output_dir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Merge coincident GLB vertices so UV seams do not create duplicate
    # geometry vertices with different face-normal AOV samples.
    bpy.ops.import_scene.gltf(filepath=mesh_path, merge_vertices=True)
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not objects:
        raise RuntimeError("Input GLB did not contain a mesh")
    if len(objects) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.join()
        objects = [bpy.context.view_layer.objects.active]

    # Parent scene roots to one empty before scaling to apply a single stable
    # transform to the imported geometry.
    scene = bpy.context.scene
    camera_data = bpy.data.cameras.new("KandinskyTextureCamera")
    camera = bpy.data.objects.new("KandinskyTextureCamera", camera_data)
    scene.collection.objects.link(camera)
    root_objects = [obj for obj in scene.objects if obj.parent is None]
    if len(root_objects) > 1:
        parent = bpy.data.objects.new("ParentEmpty", None)
        scene.collection.objects.link(parent)
        for obj in root_objects:
            obj.parent = parent
        root_objects = [parent]

    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    lower = Vector(tuple(min(c[i] for c in corners) for i in range(3)))
    upper = Vector(tuple(max(c[i] for c in corners) for i in range(3)))
    longest = max(upper[i] - lower[i] for i in range(3))
    if longest <= 1e-12:
        raise RuntimeError("Input mesh has zero spatial extent")
    scale = 1.0 / float(longest)
    for obj in root_objects:
        obj.scale = obj.scale * scale
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    center_after_scale = Vector(tuple(
        (min(c[i] for c in corners) + max(c[i] for c in corners)) * 0.5
        for i in range(3)
    ))
    for obj in root_objects:
        obj.matrix_world.translation += -center_after_scale
    if camera.parent is not None:
        camera.parent = None
    bpy.context.view_layer.update()
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.0
    camera.data.sensor_width = 32
    camera.data.lens = 35

    for obj in objects:
        obj.data.materials.clear()
        material = bpy.data.materials.new("KandinskyTextureConditioning")
        material.use_nodes = True
        obj.data.materials.append(material)
        geometry = material.node_tree.nodes.new("ShaderNodeNewGeometry")
        face_map = material.node_tree.nodes.new("ShaderNodeMapRange")
        face_map.data_type = "FLOAT_VECTOR"
        face_map.clamp = True
        for i in range(3):
            face_map.inputs["From Min"].default_value[i] = -1
            face_map.inputs["From Max"].default_value[i] = 1
            face_map.inputs["To Min"].default_value[i] = 0
            face_map.inputs["To Max"].default_value[i] = 1
        material.node_tree.links.new(geometry.outputs["True Normal"], face_map.inputs["Vector"])
        add_aov("face_normal_aov", lambda _mat, node=face_map: node.outputs["Vector"], [material])
        cosine = material.node_tree.nodes.new("ShaderNodeVectorMath")
        cosine.operation = "DOT_PRODUCT"
        cosine_map = material.node_tree.nodes.new("ShaderNodeMapRange")
        cosine_map.inputs["From Min"].default_value = -1
        cosine_map.inputs["From Max"].default_value = 1
        cosine_map.inputs["To Min"].default_value = 0
        cosine_map.inputs["To Max"].default_value = 1
        normal = material.node_tree.nodes.new("ShaderNodeNewGeometry")
        direction = material.node_tree.nodes.new("ShaderNodeVectorMath")
        direction.operation = "SUBTRACT"
        material.node_tree.links.new(normal.outputs["Normal"], cosine.inputs[0])
        material.node_tree.links.new(direction.outputs["Vector"], cosine.inputs[1])
        material.node_tree.links.new(normal.outputs["Position"], direction.inputs[1])
        direction.inputs[0].default_value = (1.5, 0, 0)
        material.node_tree.links.new(cosine.outputs["Value"], cosine_map.inputs["Value"])
        add_aov("cosine_similarity_aov", lambda _mat, node=cosine_map: node.outputs["Result"], [material])
        obj["kandinsky3d_cosine_node"] = direction.name

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_persistent_data = True
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transparent_max_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.0
    scene.cycles.use_denoising = False
    scene.cycles.denoising_use_gpu = False
    scene.cycles.device = "GPU"
    bpy.context.preferences.addons["cycles"].preferences.get_devices()
    bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"
    scene.render.resolution_x = int(resolution)
    scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    # Use an opaque black world so background pixels have a stable value.
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.view_settings.view_transform = "Raw"
    scene.view_layers["ViewLayer"].use_pass_z = True
    scene.view_layers["ViewLayer"].use_pass_position = True

    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    render_layers = tree.nodes.new("CompositorNodeRLayers")
    outputs = {}
    for pass_name, socket_name in (("position", "Position"), ("depth", "Depth"),
                                   ("normal", "face_normal_aov"),
                                   ("cosine", "cosine_similarity_aov")):
        node = tree.nodes.new("CompositorNodeOutputFile")
        node.base_path = output_dir
        node.label = pass_name
        node.file_slots[0].path = f"view_{pass_name}_"
        node.format.file_format = "OPEN_EXR"
        node.format.color_mode = "RGBA"
        # Half-float position and normal passes match the conditioning precision
        # expected by the texture model.
        node.format.color_depth = "16"
        node.format.color_management = "OVERRIDE"
        node.format.view_settings.view_transform = "Raw"
        tree.links.new(render_layers.outputs[socket_name], node.inputs[0])
        outputs[pass_name] = node

    elevations = (0.0, 0.0, 0.0, 0.0, math.pi / 2, 3 * math.pi / 2)
    azimuths = (0.0, math.pi / 2, math.pi, 3 * math.pi / 2, 0.0, 0.0)
    for index, (elevation, azimuth) in enumerate(zip(elevations, azimuths)):
        position = (1.5 * math.cos(azimuth) * math.cos(elevation),
                    1.5 * math.sin(azimuth) * math.cos(elevation),
                    1.5 * math.sin(elevation))
        camera.location = Vector(position)
        camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
        for obj in objects:
            direction = obj.data.materials[0].node_tree.nodes.get(obj.get("kandinsky3d_cosine_node"))
            direction.inputs[0].default_value = position
        bpy.context.view_layer.update()
        for pass_name, node in outputs.items():
            node.file_slots[0].path = f"view_{index:03d}_{pass_name}_"
        scene.render.filepath = os.path.join(output_dir, f"view_{index:03d}.png")
        bpy.ops.render.render(write_still=True)
        matrix = camera_matrix(camera)
        np.save(os.path.join(output_dir, f"view_{index:03d}_world_to_camera.npy"), matrix)
        passes = {}
        for pass_name in outputs:
            matches = [os.path.join(output_dir, name) for name in os.listdir(output_dir)
                       if name.startswith(f"view_{index:03d}_{pass_name}_") and name.endswith(".exr")]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one {pass_name} EXR for view {index}, got {matches}")
            passes[pass_name] = load_exr_pixels(matches[0])
        np.savez(os.path.join(output_dir, f"view_{index:03d}.npz"),
                 position=passes["position"][..., :3], depth=passes["depth"][..., 0],
                 normal=passes["normal"][..., :3], cosine=passes["cosine"][..., 0],
                 world_to_camera=matrix)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    if len(argv) != 3:
        raise SystemExit("usage: blender_six_view.py -- MESH.glb OUTPUT_DIR RESOLUTION")
    main(argv[0], argv[1], int(argv[2]))
