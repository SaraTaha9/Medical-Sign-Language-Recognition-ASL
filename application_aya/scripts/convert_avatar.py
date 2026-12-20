"""Convertit un avatar Microsoft Rocketbox (FBX, licence MIT) en GLB pour le navigateur.

Usage (Blender en mode console) :
  blender -b --python scripts/convert_avatar.py -- <avatar.fbx> <dossier_textures> <sortie.glb> [rapport.json]

- recherche les textures manquantes dans le dossier fourni ;
- garde le squelette, le skinning et les blendshapes faciales ;
- relie les textures par nom de fichier et les réduit à 1024 px (PNG : garde la transparence) ;
- écrit un rapport (os, blendshapes, matériaux) pour le moteur de reciblage.
"""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
import os
fbx, tex_dir, out_glb = (os.path.abspath(a) for a in argv[:3])
report_path = argv[3] if len(argv) > 3 else None

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx, use_anim=False, ignore_leaf_bones=False, automatic_bone_orientation=False)
import os
# Les chemins de textures du FBX pointent vers le disque de l'auteur : on relie par nom de fichier.
for img in bpy.data.images:
    cand = os.path.join(tex_dir, os.path.basename(img.filepath.replace("\\", "/")))
    if os.path.isfile(cand):
        img.filepath = cand
        img.reload()
# Cartes spéculaires inutiles pour le rendu web (alourdissent le fichier)
for mat in bpy.data.materials:
    if mat.use_nodes:
        for n in list(mat.node_tree.nodes):
            if n.type == "TEX_IMAGE" and n.image and "specular" in n.image.filepath.lower():
                mat.node_tree.nodes.remove(n)

# Images : réduction à 1024 px (2048 px en TGA = ~12 Mo chacune)
for img in bpy.data.images:
    if img.size[0] > 1024:
        img.scale(1024, 1024)

# Matériaux : la carte d'opacité (cils, cheveux) doit rester transparente
for mat in bpy.data.materials:
    if hasattr(mat, "surface_render_method"):
        uses_alpha = any(l.to_socket.name == "Alpha" for l in mat.node_tree.links) if mat.use_nodes else False
        if uses_alpha:
            mat.surface_render_method = "BLENDED" if "opacity" in mat.name.lower() else "DITHERED"

rep = {"armatures": [], "meshes": [], "materials": [m.name for m in bpy.data.materials],
       "images": [i.name for i in bpy.data.images]}
for ob in bpy.data.objects:
    if ob.type == "ARMATURE":
        rep["armatures"].append({"name": ob.name, "bones": [b.name for b in ob.data.bones]})
    elif ob.type == "MESH":
        keys = [k.name for k in ob.data.shape_keys.key_blocks] if ob.data.shape_keys else []
        rep["meshes"].append({"name": ob.name, "verts": len(ob.data.vertices), "shape_keys": keys,
                              "materials": [s.material.name for s in ob.material_slots if s.material]})

bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", export_image_format="AUTO", export_animations=False, export_morph=True,
                          export_skins=True, export_apply=False, export_yup=True)
if report_path:
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
print("OK ->", out_glb)
