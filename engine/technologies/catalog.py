"""Authoritative catalog of the 50 Open-Source Technologies for Reality Engine evaluation.

Defines the metadata, subsystem classification, open-source licenses, binary/module discovery
targets, hardware-suitability profiles, and evaluation metrics for each of the 50 technologies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from perception import model_registry


class TechnologySubsystem(str, Enum):
    """Seven specialist subsystems for spatial intelligence."""

    VISUAL_PERCEPTION = "visual_perception"
    GEOMETRIC_ESTIMATION = "geometric_estimation"
    RECONSTRUCTION_MAPPING = "reconstruction_mapping"
    POINTCLOUD_3D_PERCEPTION = "pointcloud_3d_perception"
    GEOMETRY_CAD_MESH = "geometry_cad_mesh"
    GEOSPATIAL_ENVIRONMENT = "geospatial_environment"
    INFERENCE_ACCELERATION = "inference_acceleration"


class HardwareTier(str, Enum):
    """Hardware profile suitability for evaluation environments."""

    CPU_ONLY = "cpu_only"
    LIGHT_GPU = "light_gpu_vram_lt_4gb"
    BALANCED_GPU = "balanced_gpu_4_to_6gb"  # Target for RTX 4050 6GB
    HEAVY_GPU = "heavy_gpu_vram_gt_8gb"


@dataclass(frozen=True)
class TechnologyDescriptor:
    """Immutable specification of one evaluated open-source technology."""

    id: str
    name: str
    subsystem: TechnologySubsystem
    license: str
    repo_url: str
    description: str
    reality_engine_role: str
    binary_names: Tuple[str, ...] = ()
    python_modules: Tuple[str, ...] = ()
    hardware_tier: HardwareTier = HardwareTier.BALANCED_GPU
    evaluation_priority: int = 3  # 1 = top tier, 2 = secondary, 3 = standard
    license_notes: Optional[str] = None
    target_metrics: Tuple[str, ...] = (
        "execution_time_ms",
        "memory_peak_mb",
        "accuracy_or_iou",
        "failure_rate",
    )

    @property
    def lifecycle(self) -> str:
        """The one lifecycle word, read from perception/model_registry.py."""
        return model_registry.lifecycle(self.id).state


#: Authoritative 50 Technologies Registry
ALL_50_TECHNOLOGIES: Tuple[TechnologyDescriptor, ...] = (
    # =========================================================================
    # Group 1: Advanced Image Perception and Recognition (12 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="yolox",
        name="YOLOX",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/Megvii-BaseDetection/YOLOX",
        description="Fast anchor-free object detection architecture.",
        reality_engine_role="Alternative fast detector for furniture, fixtures, and environmental bounding boxes.",
        python_modules=("yolox",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("mAP_50_95", "inference_latency_ms", "vram_mb"),
    ),
    TechnologyDescriptor(
        id="mmdetection",
        name="MMDetection",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/open-mmlab/mmdetection",
        description="OpenMMLab detection ecosystem with extensive model zoo.",
        reality_engine_role="General detector ecosystem for architectural component and asset recognition.",
        python_modules=("mmdet",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("box_mAP", "model_zoo_breadth", "vram_mb"),
    ),
    TechnologyDescriptor(
        id="detectron2",
        name="Detectron2",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/facebookresearch/detectron2",
        description="Meta Research platform for object detection and instance segmentation.",
        reality_engine_role="Instance segmentation, rotated 2D bounding boxes, and PointRend boundary refinement.",
        python_modules=("detectron2",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("mask_mAP", "boundary_precision", "inference_latency_ms"),
    ),
    TechnologyDescriptor(
        id="paddledetection",
        name="PaddleDetection",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/PaddlePaddle/PaddleDetection",
        description="End-to-end object detection and tracking development kit.",
        reality_engine_role="Multi-task object detection, structural keypoint recognition, and instance tracking.",
        python_modules=("paddledet",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=3,
        target_metrics=("detection_accuracy", "tracking_mot_a", "latency_ms"),
    ),
    TechnologyDescriptor(
        id="maskdino",
        name="MaskDINO",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/IDEA-Research/MaskDINO",
        description="Unified query-based object detection and panoptic/instance segmentation.",
        reality_engine_role="High-precision architectural entity masks distinguishing individual contiguous objects.",
        python_modules=("maskdino",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=1,
        target_metrics=("panoptic_pq", "mask_iou", "small_object_recall"),
    ),
    TechnologyDescriptor(
        id="oneformer",
        name="OneFormer",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/SHI-Labs/OneFormer",
        description="Universal image segmentation framework trained once for all segmentation tasks.",
        reality_engine_role="Unified semantic, instance, and panoptic segmentation across architectural scenes.",
        python_modules=("oneformer", "transformers"),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=1,
        target_metrics=("panoptic_quality", "semantic_mIoU", "vram_mb"),
    ),
    TechnologyDescriptor(
        id="mmsegmentation",
        name="MMSegmentation",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/open-mmlab/mmsegmentation",
        description="OpenMMLab semantic segmentation toolbox and benchmark.",
        reality_engine_role="Pixel-level classification of walls, floors, ceilings, openings, roads, and foliage.",
        python_modules=("mmseg",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("mean_iou", "boundary_f1", "inference_fps"),
    ),
    TechnologyDescriptor(
        id="paddleseg",
        name="PaddleSeg",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/PaddlePaddle/PaddleSeg",
        description="End-to-end high-efficiency image segmentation library.",
        reality_engine_role="Architectural region segmentation, interactive refinement, and image matting.",
        python_modules=("paddleseg",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("mIoU", "inference_latency_ms", "memory_mb"),
    ),
    TechnologyDescriptor(
        id="segmentation_models_pytorch",
        name="Segmentation Models PyTorch",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/qubvel/segmentation_models.pytorch",
        description="Python library with neural networks for image segmentation based on PyTorch.",
        reality_engine_role="Rapid benchmarking of U-Net, FPN, DeepLabV3+ for surface segmentation masks.",
        python_modules=("segmentation_models_pytorch",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("surface_iou", "throughput_fps", "parameter_count"),
    ),
    TechnologyDescriptor(
        id="xfeat",
        name="XFeat",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/verlab/accelerated_features",
        description="Accelerated local feature detector and descriptor for resource-constrained hardware.",
        reality_engine_role="Fast visual correspondence between wide-baseline and extreme viewpoint images.",
        python_modules=("modules.xfeat", "xfeat"),
        hardware_tier=HardwareTier.LIGHT_GPU,
        evaluation_priority=1,
        target_metrics=("repeatability_pct", "matching_precision", "speed_fps"),
    ),
    TechnologyDescriptor(
        id="dedode",
        name="DeDoDe",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/Parskatt/DeDoDe",
        description="Detect-Don't-Describe learned keypoint detector and descriptor framework.",
        reality_engine_role="Robust keypoint matching across difficult illumination and wide architectural angles.",
        python_modules=("dedode",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        license_notes="DINOv2 descriptor component is licensed under Apache-2.0.",
        target_metrics=("pose_estimation_auc", "inlier_ratio", "keypoint_repeatability"),
    ),
    TechnologyDescriptor(
        id="kornia",
        name="Kornia",
        subsystem=TechnologySubsystem.VISUAL_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/kornia/kornia",
        description="Differentiable computer vision library built on PyTorch.",
        reality_engine_role="Differentiable image filtering, geometric warping, camera intrinsics, and epipolar matching.",
        python_modules=("kornia",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=1,
        target_metrics=("differentiable_warp_error", "filtering_speed_ms"),
    ),

    # =========================================================================
    # Group 2: Camera Calibration, Geometric Optimization & Robust Registration (7 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="mrcal",
        name="mrcal",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="Apache-2.0",
        repo_url="https://github.com/dkogan/mrcal",
        description="Advanced camera calibration, lens distortion, and uncertainty estimation toolkit.",
        reality_engine_role="Calibrated lens models, fisheye/splined distortion, and projection covariance propagation.",
        binary_names=("mrcal-calibrate-cameras",),
        python_modules=("mrcal",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("reprojection_rmse_px", "uncertainty_bounds_mm"),
    ),
    TechnologyDescriptor(
        id="kalibr",
        name="Kalibr",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="BSD-3-Clause",
        repo_url="https://github.com/ethz-asl/kalibr",
        description="Visual-inertial camera-IMU calibration and rolling-shutter estimation.",
        reality_engine_role="Multi-camera extrinsics, camera-to-IMU spatial-temporal synchronization.",
        binary_names=("kalibr_calibrate_cameras", "kalibr_calibrate_imu_camera"),
        python_modules=("kalibr_common",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("time_offset_ms", "extrinsic_rotation_deg", "extrinsic_translation_mm"),
    ),
    TechnologyDescriptor(
        id="opengv",
        name="OpenGV",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="BSD-3-Clause",
        repo_url="https://github.com/laurentkneip/opengv",
        description="Geometric vision algorithms for calibrated cameras and multi-camera systems.",
        reality_engine_role="PnP, relative pose, non-central camera estimation, and absolute triangulation.",
        python_modules=("opengv",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("pose_rotation_rmse_deg", "translation_rmse_m", "solve_time_us"),
    ),
    TechnologyDescriptor(
        id="ceres_solver",
        name="Ceres Solver",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="BSD-3-Clause",
        repo_url="https://github.com/ceres-solver/ceres-solver",
        description="Nonlinear least-squares optimization library for bundle adjustment and SLAM.",
        reality_engine_role="Direct geometric factor optimization, bundle adjustment, and architectural constraint enforcement.",
        binary_names=("ceres_test",),
        python_modules=("ceres",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("residual_reduction_pct", "convergence_iterations", "solve_time_ms"),
    ),
    TechnologyDescriptor(
        id="gtsam",
        name="GTSAM",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="BSD-3-Clause",
        repo_url="https://github.com/borglab/gtsam",
        description="Georgia Tech Smoothing and Mapping library utilizing factor graphs.",
        reality_engine_role="Multi-sensor factor graph fusing camera poses, GNSS fixes, IMU preintegration, and room scale.",
        python_modules=("gtsam",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("trajectory_ate_rmse_m", "factor_graph_solve_time_ms"),
    ),
    TechnologyDescriptor(
        id="sophus",
        name="Sophus",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="MIT",
        repo_url="https://github.com/strasdat/Sophus",
        description="C++ / Python implementation of Lie groups (SO2, SO3, SE2, SE3, Sim3).",
        reality_engine_role="Exact Lie-algebra tangent space representation for 3D rotations, rigid poses, and Sim(3) scale.",
        python_modules=("sophus",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("manifold_step_precision", "interpolation_smoothness"),
    ),
    TechnologyDescriptor(
        id="teaser_plus_plus",
        name="TEASER++",
        subsystem=TechnologySubsystem.GEOMETRIC_ESTIMATION,
        license="MIT",
        repo_url="https://github.com/MIT-SPARK/TEASER-plusplus",
        description="Fast and certifiable 3D point cloud registration with extreme outlier rates (99%+).",
        reality_engine_role="Guaranteed robust registration of room fragments, multi-session scans, and noisy correspondences.",
        python_modules=("teaserpp_python", "teaser"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("registration_rotation_err_deg", "translation_err_m", "max_outlier_tolerance_pct"),
    ),

    # =========================================================================
    # Group 3: Alternative Reconstruction, Mapping & Localization Systems (8 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="alicevision",
        name="AliceVision",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="MPL-2.0",
        repo_url="https://github.com/alicevision/AliceVision",
        description="Photogrammetric computer vision framework behind Meshroom.",
        reality_engine_role="Independent SfM and dense depth pipeline for verification and challenging multi-view reconstruction.",
        binary_names=("aliceVision_cameraInit", "meshroom_batch"),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("registered_cameras_pct", "dense_point_density_pts_m3", "pipeline_runtime_s"),
    ),
    TechnologyDescriptor(
        id="openmvg",
        name="OpenMVG",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="MPL-2.0",
        repo_url="https://github.com/openMVG/openMVG",
        description="Open Multiple View Geometry library for structure from motion.",
        reality_engine_role="Modular global and incremental structure-from-motion comparison benchmark.",
        binary_names=("openMVG_main_SfMInit_ImageListing", "openMVG_main_ComputeFeatures"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("reconstruction_completeness_pct", "reprojection_error_px"),
    ),
    TechnologyDescriptor(
        id="micmac",
        name="MicMac",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="CeCILL-B",
        repo_url="https://github.com/micmacIGN/micmac",
        description="Scientific photogrammetric suite developed by IGN France for rigorous spatial metrology.",
        reality_engine_role="Ground-truth photogrammetry baseline for metric accuracy and architectural dimensioning.",
        binary_names=("mm3d", "micmac"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        license_notes="CeCILL-B is compatible with BSD-style distribution.",
        target_metrics=("metric_scale_error_pct", "dense_surface_standard_deviation_mm"),
    ),
    TechnologyDescriptor(
        id="opendronemap",
        name="OpenDroneMap (ODM)",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="AGPL-3.0",
        repo_url="https://github.com/OpenDroneMap/ODM",
        description="Open-source drone photogrammetry and mapping engine.",
        reality_engine_role="Aerial survey ingestion, digital surface models (DSM), orthophoto maps, and outdoor site boundaries.",
        binary_names=("run", "odm"),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        license_notes="AGPL-3.0: evaluate via isolated CLI / microservice boundaries to satisfy copyleft.",
        target_metrics=("orthophoto_gsd_cm", "surface_model_elevation_rmse_m"),
    ),
    TechnologyDescriptor(
        id="rtabmap",
        name="RTAB-Map",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="BSD-3-Clause",
        repo_url="https://github.com/introlab/rtabmap",
        description="Real-Time Appearance-Based Mapping RGB-D Graph SLAM engine.",
        reality_engine_role="RGB-D stream mapping, real-time memory management, loop closure, and multi-session localization.",
        binary_names=("rtabmap", "rtabmap-console"),
        python_modules=("rtabmap",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        license_notes="Avoid non-commercial SURF/SIFT patented dependencies; evaluate with open ORB/FAST descriptors.",
        target_metrics=("loop_closure_f1", "drift_rate_pct", "memory_bounded_mb"),
    ),
    TechnologyDescriptor(
        id="kiss_icp",
        name="KISS-ICP",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="MIT",
        repo_url="https://github.com/PRBonn/kiss-icp",
        description="Accurate and robust LiDAR odometry and point cloud alignment.",
        reality_engine_role="Sequential LiDAR point cloud registration, phone LiDAR sweep alignment, and drift minimization.",
        binary_names=("kiss_icp_pipeline",),
        python_modules=("kiss_icp",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("relative_pose_error_ate_m", "processing_frequency_hz"),
    ),
    TechnologyDescriptor(
        id="cartographer",
        name="Google Cartographer",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="Apache-2.0",
        repo_url="https://github.com/cartographer-project/cartographer",
        description="Real-time simultaneous localization and mapping (SLAM) in 2D and 3D across multiple platforms.",
        reality_engine_role="Floor plan 2D submap generation and sensor-fused 3D trajectory tracking.",
        binary_names=("cartographer_node", "cartographer_offline_node"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("submap_alignment_error_m", "loop_closure_consistency"),
    ),
    TechnologyDescriptor(
        id="basalt",
        name="Basalt",
        subsystem=TechnologySubsystem.RECONSTRUCTION_MAPPING,
        license="BSD-3-Clause",
        repo_url="https://gitlab.com/VladyslavUsenko/basalt",
        description="Visual-inertial mapping and odometry with non-linear factor graph optimization.",
        reality_engine_role="Continuous visual-inertial camera tracking from video files with rolling shutter calibration.",
        binary_names=("basalt_vio", "basalt_mapper"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("trajectory_rmse_m", "tracking_loss_rate_pct"),
    ),

    # =========================================================================
    # Group 4: Advanced Point-Cloud and 3D Perception Technologies (8 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="pcl",
        name="Point Cloud Library (PCL)",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="BSD-3-Clause",
        repo_url="https://github.com/PointCloudLibrary/pcl",
        description="Comprehensive standalone open-source library for 2D/3D image and point cloud processing.",
        reality_engine_role="Statistical outlier removal, normal estimation, RANSAC multi-plane extraction, and FPFH matching.",
        binary_names=("pcl_viewer", "pcl_pcd_convert"),
        python_modules=("pcl", "pypcl"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("plane_segmentation_f1", "normal_estimation_error_deg", "filtering_speed_pts_sec"),
    ),
    TechnologyDescriptor(
        id="pointcept",
        name="Pointcept",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/Pointcept/Pointcept",
        description="Point cloud perception codebase for indoor and outdoor 3D scene understanding.",
        reality_engine_role="Point Transformer-based semantic segmentation of architectural spaces and fixtures.",
        python_modules=("pointcept",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=1,
        target_metrics=("3d_mIoU", "instance_ap50", "vram_mb"),
    ),
    TechnologyDescriptor(
        id="pointnext",
        name="PointNeXt",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/guochengqian/PointNeXt",
        description="Next-generation PointNet++ architecture with improved training strategies and performance.",
        reality_engine_role="Fast 3D point cloud classification and fine-grained part segmentation.",
        python_modules=("openpoints", "pointnext"),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("overall_accuracy_pct", "mean_class_acc", "latency_ms"),
    ),
    TechnologyDescriptor(
        id="minkowski_engine",
        name="MinkowskiEngine",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/NVIDIA/MinkowskiEngine",
        description="Auto-differentiation library for sparse 3D tensors and generalized convolutions.",
        reality_engine_role="Large-scale 3D sparse voxel perception for multi-room apartments and complete buildings.",
        python_modules=("MinkowskiEngine",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("voxel_segmentation_mIoU", "sparse_conv_throughput"),
    ),
    TechnologyDescriptor(
        id="torchsparse",
        name="TorchSparse",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/mit-han-lab/torchsparse",
        description="High-performance computing engine for point cloud and sparse convolutional networks.",
        reality_engine_role="Low-latency sparse 3D convolution inference suitable for 6GB VRAM bounds.",
        python_modules=("torchsparse",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("sparse_inference_latency_ms", "peak_memory_mb"),
    ),
    TechnologyDescriptor(
        id="spconv",
        name="spconv",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="Apache-2.0",
        repo_url="https://github.com/traveller59/spconv",
        description="Spatial sparse convolution library in CUDA with high computational throughput.",
        reality_engine_role="GPU-accelerated sparse 3D convolutions for architectural structural boundary recognition.",
        python_modules=("spconv",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=1,
        target_metrics=("kernel_execution_time_ms", "sparse_gemm_gflops"),
    ),
    TechnologyDescriptor(
        id="kpconv",
        name="KPConv",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="MIT",
        repo_url="https://github.com/HuguesTHOMAS/KPConv",
        description="Kernel Point Convolution for flexible and continuous 3D point cloud segmentation.",
        reality_engine_role="Continuous non-grid point cloud segmentation for irregular architectural surfaces.",
        python_modules=("kpconv",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("mean_iou_scannet", "boundary_adherence"),
    ),
    TechnologyDescriptor(
        id="pytorch3d",
        name="PyTorch3D",
        subsystem=TechnologySubsystem.POINTCLOUD_3D_PERCEPTION,
        license="BSD-3-Clause",
        repo_url="https://github.com/facebookresearch/pytorch3d",
        description="Modular, efficient, and differentiable 3D geometry library by Meta Research.",
        reality_engine_role="Differentiable mesh rendering, Chamfer distance evaluation, and iterative mesh deformation.",
        python_modules=("pytorch3d",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("chamfer_distance_mm", "differentiable_render_fps"),
    ),

    # =========================================================================
    # Group 5: Advanced Geometry, CAD and Mesh-Processing Technologies (8 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="libigl",
        name="libigl",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="MPL-2.0",
        repo_url="https://github.com/libigl/libigl",
        description="Simple C++ and Python geometry processing library for mesh analysis and parameterization.",
        reality_engine_role="Discrete differential geometry, geodesic distances, conformal surface parameterization, and harmonic coordinates.",
        python_modules=("igl",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("uv_distortion_metric", "geodesic_solve_time_ms"),
    ),
    TechnologyDescriptor(
        id="manifold",
        name="Manifold",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="Apache-2.0",
        repo_url="https://github.com/elalish/manifold",
        description="Guaranteed-manifold mesh Boolean operations and topologically reliable geometry construction.",
        reality_engine_role="Watertight CSG Boolean operations for wall openings (windows, doors, MEP penetration carving).",
        python_modules=("manifold3d",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("boolean_manifold_guarantee_pct", "self_intersection_count", "csg_time_ms"),
    ),
    TechnologyDescriptor(
        id="meshoptimizer",
        name="meshoptimizer",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="MIT",
        repo_url="https://github.com/zeux/meshoptimizer",
        description="Mesh optimization library that makes meshes smaller and faster to render.",
        reality_engine_role="Vertex cache optimization, overdraw reduction, LOD quadric decimation, and vertex quantization.",
        binary_names=("gltfpack",),
        python_modules=("meshoptimizer",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("triangle_reduction_ratio", "vertex_cache_miss_rate", "compression_ratio"),
    ),
    TechnologyDescriptor(
        id="openmesh",
        name="OpenMesh",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="BSD-3-Clause",
        repo_url="https://www.graphics.rwth-aachen.de/software/openmesh/",
        description="Generic and efficient half-edge data structure for representing and manipulating polygonal meshes.",
        reality_engine_role="Topological half-edge queries, non-manifold edge isolation, and local mesh neighborhood traversal.",
        python_modules=("openmesh",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("edge_traversal_speed_us", "topological_integrity"),
    ),
    TechnologyDescriptor(
        id="trimesh",
        name="Trimesh",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="MIT",
        repo_url="https://github.com/mikedh/trimesh",
        description="Pure Python library for loading, exploring, and manipulating triangular meshes.",
        reality_engine_role="Mesh repair, convex hull computation, Ray-mesh intersections, volume & mass properties.",
        python_modules=("trimesh",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("mesh_watertight_flag", "ray_intersection_throughput", "convex_hull_ms"),
    ),
    TechnologyDescriptor(
        id="vtk",
        name="VTK",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="BSD-3-Clause",
        repo_url="https://github.com/Kitware/VTK",
        description="Visualization Toolkit for 3D computer graphics, image processing, and scientific computation.",
        reality_engine_role="Advanced iso-surface contouring, Delaunay 3D triangulation, and volumetric cross-section clipping.",
        python_modules=("vtk",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("triangulation_consistency", "slice_generation_time_ms"),
    ),
    TechnologyDescriptor(
        id="openvdb",
        name="OpenVDB",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="Apache-2.0",
        repo_url="https://github.com/AcademySoftwareFoundation/openvdb",
        description="Hierarchical data structure and tools for manipulating sparse volumetric data discretized on 3D grids.",
        reality_engine_role="Infinite-domain sparse distance fields (SDF), Level-Set mesh extraction, and volumetric filtering.",
        binary_names=("vdb_print", "vdb_view"),
        python_modules=("pyopenvdb", "openvdb"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("sdf_voxel_lookup_ns", "level_set_accuracy_mm"),
    ),
    TechnologyDescriptor(
        id="opencascade",
        name="Open CASCADE Technology (OCCT)",
        subsystem=TechnologySubsystem.GEOMETRY_CAD_MESH,
        license="LGPL-2.1",
        repo_url="https://github.com/Open-Cascade-SAS/OCCT",
        description="Industrial 3D CAD modeling kernel providing boundary representation (B-Rep) solid geometry.",
        reality_engine_role="Converting raw polygonal walls into parametric CAD solid solids, STEP export, and true architectural BIM geometry.",
        python_modules=("OCC", "OCC.Core"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        license_notes="LGPL-2.1 with exception: permits dynamic linking without copyleft contamination.",
        target_metrics=("brep_solid_validity", "step_export_fidelity", "fillet_success_rate"),
    ),

    # =========================================================================
    # Group 6: Geospatial and Large-Scale Environment Processing (4 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="pdal",
        name="PDAL",
        subsystem=TechnologySubsystem.GEOSPATIAL_ENVIRONMENT,
        license="BSD-3-Clause",
        repo_url="https://github.com/PDAL/PDAL",
        description="Point Data Abstraction Library for translating, filtering, and processing point cloud data.",
        reality_engine_role="Streaming ingestion of multi-gigabyte LAS/LAZ point clouds, progressive ground classification, and cropping.",
        binary_names=("pdal",),
        python_modules=("pdal",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("chunk_streaming_pts_sec", "ground_classification_acc", "memory_rss_mb"),
    ),
    TechnologyDescriptor(
        id="entwine",
        name="Entwine",
        subsystem=TechnologySubsystem.GEOSPATIAL_ENVIRONMENT,
        license="LGPL-2.1",
        repo_url="https://github.com/connormanning/entwine",
        description="Large-scale point cloud organization library producing hierarchical octree indexed datasets.",
        reality_engine_role="Generating hierarchical multi-resolution octrees (EPT) for smooth spatial streaming of billion-point scans.",
        binary_names=("entwine",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("indexing_throughput_pts_sec", "tree_depth_levels", "tile_fetch_latency_ms"),
    ),
    TechnologyDescriptor(
        id="gdal",
        name="GDAL",
        subsystem=TechnologySubsystem.GEOSPATIAL_ENVIRONMENT,
        license="MIT",
        repo_url="https://github.com/OSGeo/gdal",
        description="Geospatial Data Abstraction Library for raster and vector geospatial formats.",
        reality_engine_role="GeoTIFF / DEM terrain raster ingestion, EPSG coordinate reprojection, and GIS vector layer integration.",
        binary_names=("gdalinfo", "gdal_translate", "gdalwarp"),
        python_modules=("osgeo.gdal", "osgeo.osr"),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=1,
        target_metrics=("reprojection_accuracy_mm", "raster_read_speed_mb_sec"),
    ),
    TechnologyDescriptor(
        id="whitebox_tools",
        name="WhiteboxTools",
        subsystem=TechnologySubsystem.GEOSPATIAL_ENVIRONMENT,
        license="MIT",
        repo_url="https://github.com/jblindsay/whitebox-tools",
        description="High-performance geospatial data analysis engine developed in Rust.",
        reality_engine_role="Terrain slope/aspect modeling, hydrological catchment analysis, and digital elevation model hydro-flattening.",
        binary_names=("whitebox_tools",),
        python_modules=("whitebox",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("dem_slope_accuracy_deg", "drainage_flow_consistency"),
    ),

    # =========================================================================
    # Group 7: Model Inference and Execution Acceleration (3 Technologies)
    # =========================================================================
    TechnologyDescriptor(
        id="onnx_runtime",
        name="ONNX Runtime",
        subsystem=TechnologySubsystem.INFERENCE_ACCELERATION,
        license="MIT",
        repo_url="https://github.com/microsoft/onnxruntime",
        description="Cross-platform high-performance scoring engine for Open Neural Network Exchange models.",
        reality_engine_role="Accelerated GPU/CPU execution of perception models (depth, detection, segmentation) within 6GB VRAM bounds.",
        python_modules=("onnxruntime",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=1,
        target_metrics=("inference_speedup_ratio", "peak_vram_reduction_mb", "fp16_numeric_drift"),
    ),
    TechnologyDescriptor(
        id="openvino",
        name="OpenVINO",
        subsystem=TechnologySubsystem.INFERENCE_ACCELERATION,
        license="Apache-2.0",
        repo_url="https://github.com/openvinotoolkit/openvino",
        description="Toolkit for optimizing and deploying deep learning models on Intel and heterogeneous hardware.",
        reality_engine_role="Ultra-low latency CPU inference fallback when GPU VRAM is constrained or occupied by 3D meshing.",
        python_modules=("openvino",),
        hardware_tier=HardwareTier.CPU_ONLY,
        evaluation_priority=2,
        target_metrics=("cpu_throughput_fps", "int8_quantization_loss_pct"),
    ),
    TechnologyDescriptor(
        id="apache_tvm",
        name="Apache TVM",
        subsystem=TechnologySubsystem.INFERENCE_ACCELERATION,
        license="Apache-2.0",
        repo_url="https://github.com/apache/tvm",
        description="End-to-end deep learning compiler framework for CPUs, GPUs, and specialized accelerators.",
        reality_engine_role="Ahead-of-time tensor compilation and kernel fusion for custom spatial neural network operators.",
        python_modules=("tvm",),
        hardware_tier=HardwareTier.BALANCED_GPU,
        evaluation_priority=2,
        target_metrics=("kernel_fusion_speedup", "operator_latency_us"),
    ),
)

#: Fast lookup map by ID
TECHNOLOGIES_BY_ID: Dict[str, TechnologyDescriptor] = {
    tech.id: tech for tech in ALL_50_TECHNOLOGIES
}


def get_technologies_by_subsystem(
    subsystem: TechnologySubsystem,
) -> List[TechnologyDescriptor]:
    """Retrieve all technologies belonging to a specific subsystem."""
    return [t for t in ALL_50_TECHNOLOGIES if t.subsystem == subsystem]


def get_top_priority_technologies() -> List[TechnologyDescriptor]:
    """Retrieve the top 15 priority technologies recommended for initial benchmarking."""
    return [t for t in ALL_50_TECHNOLOGIES if t.evaluation_priority == 1]
