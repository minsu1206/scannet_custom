'''
Precompute per-scene object visibility JSON caches (same format as semantics_2d / anno.get_visiblity_from_cache).

This script contains only the pipeline needed to build visibility caches: mesh rasterization
(nvdiffrast batch) plus get_visiblity_from_cache. Run from the scannetpp repo root with the same
Hydra config pattern as semantics_2d (e.g. copy semantic/configs/semantics_2d.yaml.template to
semantic/configs/semantics_2d.yaml and set visiblity_cache_dir, data_root, scene_list_file, etc.).
'''
from codetiming import Timer
from pathlib import Path

import cv2
import hydra
import numpy as np
import open3d as o3d
from omegaconf import DictConfig
from tqdm import tqdm

from common.file_io import load_json, read_txt_list
from common.scene_release import ScannetppScene_Release
from common.utils.anno import get_visiblity_from_cache, load_anno_wrapper
from common.utils.colmap import camera_to_intrinsic, get_camera_images_poses
from common.utils.dslr import compute_undistort_intrinsic
from common.utils.rasterize import rasterize_mesh_nvdiffrast_large_batch


@hydra.main(version_base=None, config_path="../configs", config_name="compute_visibility")
def main(cfg: DictConfig) -> None:
    print("Config:", cfg)

    if cfg.visiblity_cache_dir is None:
        raise ValueError("visiblity_cache_dir must be set in the config")

    scene_list = read_txt_list(cfg.scene_list_file)
    print("Scenes in list:", len(scene_list))

    if cfg.get("filter_scenes"):
        scene_list = [s for s in scene_list if s in cfg.filter_scenes]
        print("Filtered scenes:", len(scene_list))
    if cfg.get("exclude_scenes"):
        scene_list = [s for s in scene_list if s not in cfg.exclude_scenes]
        print("After excluding scenes:", len(scene_list))

    rasterize_lib = cfg.get("rasterize_lib", "nvdiffrast")
    if rasterize_lib != "nvdiffrast":
        raise NotImplementedError(
            f"compute_visibility only supports rasterize_lib=nvdiffrast (got {rasterize_lib})"
        )

    filter_objkeys = None
    # if cfg.filter_objkeys_list_file:
    #     filter_objkeys = load_json(cfg.filter_objkeys_list_file)
    #     filter_objkeys = [tuple(key) for key in filter_objkeys]

    for scene_id in tqdm(scene_list, desc="scene"):
        print(f"Computing visibility for scene: {scene_id}")
        scene = ScannetppScene_Release(scene_id, data_root=cfg.data_root)
        anno = load_anno_wrapper(scene)

        if cfg.get("filter_obj_ids") and cfg.get("filter_objs_global"):
            anno["objects"] = {
                obj_id: anno["objects"][obj_id] for obj_id in cfg.filter_obj_ids
            }
            valid_vtx_mask = np.isin(anno["vertex_obj_ids"], cfg.filter_obj_ids)
            anno["vertex_obj_ids"][~valid_vtx_mask] = -1

        if cfg.get("use_assoc_objids"):
            assoc_root = Path(cfg.assoc_objids_root)
            assoc_path = assoc_root / f"{scene_id}.npy"
            vtx_obj_ids = np.load(assoc_path).astype(np.int32)
            print(f"Replaced GT vertex obj IDs with associated IDs for {scene_id}")
        else:
            vtx_obj_ids = anno["vertex_obj_ids"]

        # anno used by get_visiblity_from_cache must match vertex_obj_ids used in visibility
        anno = {**anno, "vertex_obj_ids": vtx_obj_ids}

        mesh = o3d.io.read_triangle_mesh(str(scene.scan_mesh_path))

        if cfg.get("filter_images"):
            print(">>>>> Filtering images, subsample_factor is ignored")
            subsample_factor = 1
        else:
            subsample_factor = cfg.subsample_factor

        colmap_camera, image_list, poses, distort_params_orig = get_camera_images_poses(
            scene, subsample_factor, cfg.image_type
        )

        if cfg.get("filter_images"):
            keep_img_ndx = [
                i for i, img_name in enumerate(image_list) if img_name in cfg.filter_images
            ]
            image_list = [image_list[i] for i in keep_img_ndx]
            poses = [poses[i] for i in keep_img_ndx]
            print(f">>>>> Filtered images and poses: {image_list}")

        print("Num images:", len(image_list))

        if cfg.image_type == "dslr":
            distort_params = distort_params_orig[:4]
        intrinsic = camera_to_intrinsic(colmap_camera)
        img_height, img_width = colmap_camera.height, colmap_camera.width

        undistort_map1, undistort_map2 = None, None
        if cfg.image_type == "dslr" and cfg.undistort_dslr:
            undistort_intrinsic = compute_undistort_intrinsic(
                intrinsic, img_height, img_width, distort_params
            )
            undistort_map1, undistort_map2 = cv2.fisheye.initUndistortRectifyMap(
                intrinsic,
                distort_params,
                np.eye(3),
                undistort_intrinsic,
                (img_width, img_height),
                cv2.CV_32FC1,
            )
            img_height_undistort = int(undistort_intrinsic[1, 2] * 2)
            img_width_undistort = int(undistort_intrinsic[0, 2] * 2)
        elif cfg.image_type == "iphone":
            undistort_intrinsic = intrinsic
            img_height_undistort, img_width_undistort = img_height, img_width
        else:
            raise NotImplementedError(f"Unsupported image_type: {cfg.image_type}")

        if cfg.get("limit_images"):
            print(f"Limiting to {cfg.limit_images} images")
            image_list = image_list[: cfg.limit_images]
            poses = [poses[i] for i in range(cfg.limit_images)]

        raster_cache = None
        with Timer(name="Rasterizing", text="{name} done in {seconds:.4f}s"):
            print(f"Rasterizing {len(image_list)} images for visibility...")
            if cfg.image_type == "iphone" or (
                cfg.undistort_dslr and cfg.image_type == "dslr"
            ):
                raster_cache = rasterize_mesh_nvdiffrast_large_batch(
                    mesh,
                    img_height_undistort,
                    img_width_undistort,
                    poses,
                    undistort_intrinsic,
                )
            else:
                raise NotImplementedError(
                    "Visibility batch rasterization requires iphone, or dslr with undistort_dslr=True"
                )

        get_visiblity_from_cache(
            scene,
            cfg.visiblity_cache_dir,
            cfg.image_type,
            colmap_camera,
            image_list,
            mesh,
            cfg.crop_undistorted_dslr_factor,
            anno=anno,
            filter_obj_ids=cfg.filter_obj_ids,
            filter_objkeys=filter_objkeys,
            raster_cache=raster_cache,
            n_proc=cfg.get("n_proc", 8),
        )
        print(f"Done visibility for {scene_id}")


if __name__ == "__main__":
    with Timer(name="compute_visibility.main", text="{name} done in {seconds:.4f}s"):
        main()
