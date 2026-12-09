"""Official CAD-free Point2Pose in an isolated CUDA process; no door truth inputs."""

import ctypes
import json
import os
import resource
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from alexdoor_xas.perception.ipc import pack_array, receive, send, unpack_array


@contextmanager
def native_logs():
    """GTSAM writes through C stdout; keep it out of the framed IPC stream."""
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        with redirect_stdout(sys.stderr):
            yield
    finally:
        ctypes.CDLL(None).fflush(None)
        os.dup2(saved, 1)
        os.close(saved)


def configure_query_chunk(config, controls, *, diagnostic_only):
    """Retain the selected all-query control without the retired model variants."""
    if not controls:
        return
    if not diagnostic_only and controls != {"query_chunk_size": 0}:
        raise ValueError("performance_comparison_requires_diagnostic_mode")
    if set(controls) != {"query_chunk_size"}:
        raise ValueError("unknown_or_retired_performance_control")
    chunk = controls["query_chunk_size"]
    if type(chunk) is not int or chunk < 0:
        raise ValueError("invalid_query_chunk_size")
    config.tracker.params.query_chunk_size = chunk


def configure_reference_renewal(config, batches):
    """Renew below one native batch and bound the number of active references per object."""
    from alexdoor_xas.perception.point2pose.renewal import ACTIVE_REFERENCE_BUDGET

    if batches is None:
        return ACTIVE_REFERENCE_BUDGET
    if type(batches) is not int or batches < 1:
        raise ValueError("renewal_reference_batches must be a positive integer")
    points = config.sampler.params.num_points
    config.criterion.params.min_num_pts = points
    return points * batches


class OfficialPipeline:
    def __init__(self, root, request):
        if request.get("refit_seed_rollback") or request.get("selected_registration_only"):
            raise ValueError("retired_point2pose_variant")
        if not request.get("external_masks", True):
            raise ValueError("separate_sam2_frontend_retired")
        import numpy as np
        import torch
        from omegaconf import OmegaConf

        from alexdoor_xas.perception.point2pose.compat import install_lifting
        from alexdoor_xas.perception.point2pose.patches import patch_tracking
        from alexdoor_xas.perception.point2pose.scale import panel_sdf_builder

        if not torch.cuda.is_available():
            raise RuntimeError("Point2Pose requires CUDA; no CPU fallback")
        native_fixes = patch_tracking(root)
        torch.set_num_threads(4)
        config = OmegaConf.load(root / "upstream/configs/ycbinisaac/eccv_final.yaml")
        params = config.pipeline.params
        near, far = request["depth_interval_m"]
        self.crop_cache = install_lifting((near, far))
        # Preserve CUDA math formerly enabled by the SAM2 import.
        self.cuda_math = torch.autocast("cuda", dtype=torch.bfloat16)
        self.cuda_math.__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        from point2pose.pipeline.modular_pipeline import ModularPipeline

        if any(name == "sam2" or name.startswith("sam2.") for name in sys.modules):
            raise RuntimeError("unexpected_legacy_sam2_import")
        params.update(
            min_depth=near,
            max_depth=far,
            use_segmenter=False,
            estimate_init_pose=False,
            use_key_frame_graph=request.get("use_key_frame_graph", True),
            save_pose=False,
            save_meta_data=False,
            debug_dir=request["log_dir"],
            max_num_obj=request["num_objects"],
        )
        config.register.params.update(select_3d_dist_min_depth=near, select_3d_dist_max_depth=far)
        config.tracker.params.checkpoint_path = str(
            root / "checkpoints/causal_bootstapir_checkpoint.pt"
        )
        configure_query_chunk(
            config,
            request.get("performance_controls"),
            diagnostic_only=request.get("diagnostic_only", False),
        )
        budget = configure_reference_renewal(config, request.get("renewal_reference_batches"))
        config.visualization.params.save_images = False
        config.sampler.params.debug_dir = request["log_dir"]
        self.pipeline = ModularPipeline(config)
        from alexdoor_xas.perception.point2pose.sampling import install_initial_corner_fallback

        install_initial_corner_fallback(
            self.pipeline.kf_manager.sampler,
            depth_interval_m=(near, far),
            min_inliers=self.pipeline.frontend.register._min_inliers,
        )
        if request.get("recover_prior_supported_registration", False):
            from alexdoor_xas.perception.point2pose.registration import (
                install_prior_supported_recovery,
            )

            frontend = self.pipeline.frontend
            install_prior_supported_recovery(
                frontend.register, jump_guard=frontend._apply_pose_jump_guard
            )
        builder = panel_sdf_builder(type(self.pipeline.sdf_builder), request["depth_error_m"])
        self.pipeline.sdf_builder = builder(config.reconstructor.params)
        self.reference_depth_edge_filter = bool(request.get("reference_depth_edge_filter", False))
        if self.reference_depth_edge_filter:
            from alexdoor_xas.perception.point2pose.sampling import (
                install_reference_depth_edge_filter,
            )

            install_reference_depth_edge_filter(
                self.pipeline.kf_manager.sampler, lambda: self.initialized
            )
        from alexdoor_xas.perception.point2pose.renewal import BoundedRenewal

        self.renewal = BoundedRenewal(
            self.pipeline,
            budget=budget,
            allow_partial_batch=request.get("allow_partial_reference_batch", False),
        )
        self.config = OmegaConf.to_container(config, resolve=True)
        self.torch, self.np = torch, np
        self.trace = None
        if request.get("registration_diagnostics", False):
            from alexdoor_xas.perception.point2pose.trace import RegistrationTrace

            self.trace = RegistrationTrace(
                self.pipeline, Path(request["log_dir"]) / "registration.jsonl"
            )
        self.last_frontend = None
        native_step = self.pipeline.frontend.step

        def capture(*args):
            self.last_frontend = native_step(*args)
            if self.trace is not None:
                self.trace.frontend(self.last_frontend, self.pipeline.objects)
            return self.last_frontend

        self.pipeline.frontend.step = capture
        self.initialized = False
        self.diagnostic_only = bool(request.get("diagnostic_only", False))
        self.initialization_checks = []
        self.models = (
            self.pipeline.frontend.tracker._model,
            self.pipeline.kf_manager.sampler.super_point_extractor,
        )
        self.index = 0
        self.log_dir = Path(request["log_dir"])
        self.depth_error_m = request["depth_error_m"]
        self.runtime = dict(
            device="cuda:0",
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            numpy=np.__version__,
            python=sys.version.split()[0],
            sources=json.loads((root / "sources.json").read_text()),
            native_fixes=native_fixes,
            active_reference_budget=self.renewal.budget,
            recover_prior_supported_registration=request.get(
                "recover_prior_supported_registration", False
            ),
            allow_partial_reference_batch=request.get("allow_partial_reference_batch", False),
            refit_seed_rollback=False,
            config=self.config,
            training_started=False,
            qualified=False,
            diagnostic_only=self.diagnostic_only,
            registration_diagnostics=self.trace is not None,
            selected_registration_only=False,
            performance_controls=request.get("performance_controls"),
            external_masks=True,
            legacy_sam2_imported=False,
            **({"reference_depth_edge_filter": True} if self.reference_depth_edge_filter else {}),
            cuda_math=dict(
                bfloat16_autocast=torch.is_autocast_enabled("cuda"),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32,
            ),
        )

    def infer(self, request):
        from point2pose.data_types.frame import Frame

        np, torch = self.np, self.torch
        sensor = {key: unpack_array(value) for key, value in request["sensor"].items()}
        started = time.perf_counter()
        if any(next(model.parameters()).device.type != "cuda" for model in self.models):
            raise RuntimeError("CUDA required for every Point2Pose model")
        self.crop_cache.clear()
        torch.cuda.reset_peak_memory_stats()
        depth = sensor["depth_m"].squeeze(-1).astype(np.float32)
        depth[~sensor["valid_depth"].squeeze(-1).astype(bool)] = 0
        masks = request.get("masks")
        if masks is not None:
            if request["mask_frame"] != int(sensor["frame"]) or request["mask_time_s"] != float(
                sensor["time_s"]
            ):
                raise ValueError("unsynchronized_point2pose_initialization")
            masks = np.stack([unpack_array(mask) for mask in masks]).astype(bool)
            if masks.shape != (
                self.pipeline.num_obj,
                *sensor["rgb"].shape[:2],
            ):
                raise ValueError("external_mask_identity_or_shape_changed")
        else:
            raise ValueError("missing_automatic_candidate_masks")
        frame = Frame(
            id=self.index,
            rgb=sensor["rgb"],
            depth=depth,
            intrinsics=sensor["intrinsics"],
            depth_factor=1.0,
            timestamp=float(sensor["time_s"]),
            mask=torch.as_tensor(masks[:, None], device="cuda"),
        )
        if self.trace is not None:
            self.trace.begin(sensor["frame"], sensor["time_s"], self.index, self.pipeline.objects)
        if not self.initialized:
            from alexdoor_xas.perception.point2pose.seed import (
                candidate_references,
                initialization_checks,
            )

            prompts = [
                candidate_references(
                    mask,
                    sensor["depth_m"],
                    sensor["valid_depth"],
                    sensor["intrinsics"],
                    self.depth_error_m,
                )
                for mask in masks
            ]
            if self.trace is not None:
                np.save(self.log_dir / "initial-source-masks.npy", masks)
            self.pipeline.initialize_first_frame(frame)
            regenerated = frame.mask.detach().float().cpu().numpy()[:, 0] > 0
            np.save(
                self.log_dir / "external-initial.npy",
                regenerated,
            )
            self.initialization_checks = initialization_checks(
                masks, regenerated, prompts, diagnostic_only=self.diagnostic_only
            )
            self.initialized = True
        else:
            self.pipeline.step(frame)
        self.renewal.after_frame(frame, self.last_frontend)
        self.index += 1
        torch.cuda.synchronize()
        objects = []
        for obj in self.pipeline.objects:
            indices = getattr(obj, "curr_frame_indices", None)
            source, current = np.empty((0, 3)), np.empty((0, 3))
            measured = np.empty(0, bool)
            if indices is not None and len(indices):
                rows = obj.track_idx_2_obj_idx[indices]
                valid = rows >= 0
                source = obj.key_points[rows[valid]]
                current = obj.curr_frame_points_3d[valid]
                tracks = self.last_frontend.tracks[indices[valid]]
                uv = np.rint(tracks).astype(int)
                h, w = depth.shape
                measured = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
                inside = np.flatnonzero(measured)
                measured[inside] &= sensor["valid_depth"][uv[inside, 1], uv[inside, 0], 0]
            volume = obj.sdf_volume
            objects.append(
                dict(
                    object_id=obj.id,
                    camera_from_map=pack_array(obj.pose),
                    lost=bool(obj.lost),
                    registration_evaluated=True,
                    source_points=pack_array(source),
                    current_points=pack_array(current),
                    measured_correspondences=pack_array(measured),
                    inliers=pack_array(
                        np.asarray(
                            getattr(obj, "inliers", None)
                            if getattr(obj, "inliers", None) is not None
                            else []
                        )
                    ),
                    residuals=pack_array(
                        np.asarray(
                            getattr(obj, "residuals", None)
                            if getattr(obj, "residuals", None) is not None
                            else []
                        )
                    ),
                    key_points=pack_array(obj.key_points),
                    tsdf_gpu=bool(volume is not None and volume.gpu_mode),
                    tsdf_voxels=0 if volume is None else int(np.prod(volume._vol_dim)),
                    tsdf_bounds=None if volume is None else pack_array(volume._vol_bnds),
                )
            )
        export_started = time.perf_counter()
        if self.trace is not None:
            self.trace.finish(
                self.pipeline.objects,
                masks=frame.mask.detach().float().cpu().numpy()[:, 0] > 0,
                track_table=self.pipeline.track_table,
                renewal=self.renewal,
            )
        self.renewal.events.clear()
        export_s = time.perf_counter() - export_started if self.trace is not None else 0.0
        return dict(
            objects=objects,
            initialization_checks=self.initialization_checks,
            masks=pack_array(frame.mask.detach().float().cpu().numpy()[:, 0] > 0),
            capture_s=float(sensor["time_s"]),
            frame=int(sensor["frame"]),
            latency_s=time.perf_counter() - started,
            diagnostic_export_s=export_s,
            diagnostic_total_s=export_s + (self.trace.overhead_s if self.trace else 0.0),
            torch_allocated_bytes=torch.cuda.memory_allocated(),
            torch_peak_bytes=torch.cuda.max_memory_allocated(),
            cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            gpu_free_bytes=torch.cuda.mem_get_info()[0],
            tsdf_rebuilds=self.pipeline.sdf_builder.rebuilds,
            registration_schedule=None,
            candidate_history={
                str(obj.id): dict(
                    active_references=len(self.pipeline.track_table.obj2track_map[obj.id]),
                    historical_points=len(obj.key_points),
                    keyframes=len(obj.keyframes),
                )
                for obj in self.pipeline.objects
            },
            tracker_crop_box=getattr(self.pipeline.frontend.tracker, "last_crop_box", None),
        )


def main():
    root = Path(sys.argv[1]).resolve()
    for name in ("upstream", "tapnet"):
        sys.path.insert(0, str(root / name))
    os.environ["TORCH_HOME"] = str(root / "torch")
    request = receive(sys.stdin.buffer)
    try:
        with native_logs():
            pipeline = OfficialPipeline(root, request)
        send(sys.stdout.buffer, dict(ready=pipeline.runtime))
        while (request := receive(sys.stdin.buffer)) is not None:
            try:
                with native_logs():
                    if request.get("profile"):
                        import cProfile

                        profiler = cProfile.Profile()
                        result = profiler.runcall(pipeline.infer, request)
                        profiler.dump_stats(
                            str(pipeline.log_dir / f"profile-{pipeline.index}.pstats")
                        )
                    else:
                        result = pipeline.infer(request)
                send(sys.stdout.buffer, result)
            except Exception as error:
                send(sys.stdout.buffer, dict(error=f"{type(error).__name__}: {error}"))
    except Exception as error:
        send(sys.stdout.buffer, dict(error=f"{type(error).__name__}: {error}"))
        raise
    finally:
        if "pipeline" in locals():
            pipeline.cuda_math.__exit__(None, None, None)


if __name__ == "__main__":
    main()
