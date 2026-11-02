import aimrt_py as aimrt
from janus import T
import yaml

from aimrt_modules.grasp_candidate_service import (
    GraspCandidateServiceImpl,
    GraspServiceError,
    ERR_INFERENCE_FAILED,
    ERR_NO_CANDIDATE,
    ERR_NO_TARGET,
)
from drivers.http_rpc import RpcClient
from drivers.orbbec import OrbbecCamera
from drivers.utils.snapshot import save_color_snapshot, snapshot_requested
from drivers.gnet import Gnet, Open3DGraspWindow
from drivers.yolo_seg import YOLOSeg

from dataclasses import dataclass
import queue
import threading
import time
import numpy as np
import cv2


JOB_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class FrameSnapshot:
    color: np.ndarray
    depth: np.ndarray
    stamp: float


@dataclass
class GraspJob:
    target_class: str
    target_color: str
    max_candidates: int
    detect_collision: bool
    build_o3d: bool
    max_grasp_width_m: float = DEFAULT_MAX_GRASP_WIDTH_M
    event: threading.Event | None = None
    result: list | None = None
    error: Exception | None = None


class VisionGraspModule(aimrt.ModuleBase):
    def __init__(self):
        super().__init__()
        # AimRT 对象
        self.core = aimrt.CoreRef()
        self.logger = aimrt.LoggerRef()
        self.ui_executor = aimrt.ExecutorRef()
        self.grasp_executor = aimrt.ExecutorRef()

        self.camera = None
        self.rpc = None
        self.yolo_seg = None
        self.gnet = None

        self.width = 848
        self.height = 530

        self.snapshot_events = []
        self.grasp_log = True
        self.target_class = "cuboid"
        self.target_color = "blue"
        self.gnet_checkpoint = ""
        self.yolo_model = ""
        self.target_margin_px = 12
        self.target_expand_ratio = 1.35
        self.roi_expand_ratio = 1.35
        self.roi_margin_px = 20

        self.grasp_service = None

        # UI 线程
        self._ui_frame = None
        # Open3D 可视化窗口
        self._ui_grasp_vis = None
        self._ui_stop = threading.Event()
        self._ui_exited = threading.Event()

        # worker 线程
        self._worker_display = None
        self.o3d_cloud = None
        self.grasp_cands = None
        self._worker_last_frame = None
        self._worker_job_queue = queue.Queue(maxsize=1)
        self._worker_stop = threading.Event()
        self._worker_exited = threading.Event()

    def Info(self) -> aimrt.ModuleInfo:
        info = aimrt.ModuleInfo()
        info.name = "VisionGraspModule"
        return info

    def Initialize(self, core: aimrt.CoreRef) -> bool:
        self.core = core
        self.logger = self.core.GetLogger()

        # yaml 初始化
        file_path = self.core.GetConfigurator().GetConfigFilePath()
        with open(file_path, "r") as f:
            config = yaml.safe_load(f)

        self.snapshot_events = list(config["snapshot_event"])
        self.grasp_log = bool(config["grasp_log"])
        self.gnet_checkpoint = str(config["graspnet"]["gnet_checkpoint"])
        self.target_margin_px = int(config["graspnet"]["target_margin_px"])
        self.target_expand_ratio = float(config["graspnet"]["target_expand_ratio"])
        self.roi_expand_ratio = float(config["graspnet"]["roi_expand_ratio"])
        self.roi_margin_px = int(config["graspnet"]["roi_margin_px"])
        self.yolo_model = str(config["yolo_model"])

        self.width = int(config["camera"]["width"])
        self.height = int(config["camera"]["height"])
        fps = int(config["camera"]["fps"])
        hand_eye_path = str(config["hand_eye_path"])
        # 初始化 Orbbec 相机
        self.camera = OrbbecCamera(self.width, self.height, fps, hand_eye_path=hand_eye_path)

        # 获取执行器
        self.ui_executor = self.core.GetExecutorManager().GetExecutor(config["ui_executor_name"])
        self.grasp_executor = self.core.GetExecutorManager().GetExecutor(config["grasp_executor_name"])

        # rpc 初始化
        self.rpc = RpcClient()

        # 注册 GraspCandidateService
        self.grasp_service = GraspCandidateServiceImpl(self.infer_grasp_candidates, self.logger)
        if not self.core.GetRpcHandle().RegisterService(self.grasp_service):
            aimrt.error(self.logger, "register GraspCandidateService failed")
            return False
        aimrt.info(self.logger, "GraspCandidateService registered.")
        return True

    def Start(self) -> bool:
        if not self.ui_executor or not self.grasp_executor:
            aimrt.error(self.logger, "get executor failed")
            self._ui_exited.set()
            self._worker_exited.set()
            return False

        try:
            self.camera.open()
            # 初始化 YOLO 模型
            self.yolo_seg = YOLOSeg(self.yolo_model)
            self.gnet = Gnet(self.gnet_checkpoint, self.camera.get_intrinsic())
            self.gnet.warmup()
        except Exception as e:
            aimrt.error(self.logger, f"VisionGraspModule init failed: {e}")
            self.camera.close()
            self._ui_exited.set()
            self._worker_exited.set()
            return False

        self.ui_executor.Execute(self.ui_loop)
        self.grasp_executor.Execute(self.worker_loop)

        aimrt.info(self.logger, f"YOLO loaded: {self.yolo_model}")
        aimrt.info(self.logger, f"GraspNet loaded: {self.gnet_checkpoint}")
        aimrt.info(self.logger, "VisionGraspModule started.")
        return True

    def Shutdown(self):
        try:
            self._ui_stop.set()
            self._worker_stop.set()
            self._worker_exited.wait()
            self._ui_exited.wait()
            aimrt.info(self.logger, "VisionGraspModule shutdown.")
        except Exception as e:
            aimrt.error(self.logger, f"VisionGraspModule shutdown failed: {e}")

    def ui_loop(self):
        try:
            try:
                self._ui_grasp_vis = Open3DGraspWindow(
                    "GraspNet Visualization", width=self.width, height=self.height
                )
            except Exception as e:
                aimrt.error(self.logger, f"Open3D window unavailable: {e}")
            cv2.namedWindow("YOLO-seg", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("YOLO-seg", self.width, self.height)

            error_count = 0
            while not self._ui_stop.is_set():
                # 相机帧获取
                color, depth = self.camera.get_frame()
                if color is None or depth is None:
                    error_count += 1
                    if error_count > 10:
                        aimrt.error(self.logger, "Failed to get frame from camera.")
                    cv2.waitKey(1)
                    continue
                else:
                    error_count = 0

                self._ui_frame = FrameSnapshot(color=color, depth=depth, stamp=time.monotonic())

                display = self._worker_display
                if display is not None:
                    cv2.imshow("YOLO-seg", display)

                # 处理 Enter Event
                if snapshot_requested():
                    self.handle_snapshot_events(display)
                cv2.waitKey(1)

                # 渲染open3d窗口
                if self._ui_grasp_vis is not None and self.grasp_cands is not None:
                    self._ui_grasp_vis.update(self.o3d_cloud, self.grasp_cands)
                    self.grasp_cands = None

                if self._ui_grasp_vis is not None and not self._ui_grasp_vis.poll():
                    self._ui_grasp_vis.close()
                    self._ui_grasp_vis = None
                    self.grasp_cands = None
        except Exception as e:
            self._worker_stop.set()
            aimrt.error(self.logger, f"VisionGraspModule ui loop error: {e}")
        finally:
            if self._ui_grasp_vis is not None:
                self._ui_grasp_vis.close()
                self._ui_grasp_vis = None
            cv2.destroyAllWindows()
            self.camera.close()
            self._ui_exited.set()
            aimrt.info(self.logger, "VisionGraspModule ui loop exited.")

    def handle_snapshot_events(self, display):
        for event in self.snapshot_events:
            if event == "screenshot":
                aimrt.info(self.logger, "screenshot requested")
                self.do_screenshot(display)
            elif event == "graspnet":
                aimrt.info(self.logger, "graspnet requested")
                self.do_grasp()
            else:
                aimrt.warn(self.logger, f"unknown snapshot_event: {event}")

    def do_screenshot(self, display):
        path = save_color_snapshot(display, prefix="display")
        if path:
            aimrt.info(self.logger, f"screenshot saved: {path}")
        else:
            aimrt.error(self.logger, "screenshot save failed")

    def do_grasp(self):
        self._submit_job(GraspJob(
            target_class=self.target_class,
            target_color=self.target_color,
            max_candidates=1,
            detect_collision=False,
            build_o3d=False,
        ))

    def worker_loop(self):
        try:
            aimrt.info(self.logger, "grasp worker started.")
            while not self._worker_stop.is_set():
                frame = self._ui_frame
                if frame is None:
                    time.sleep(0.005)
                    continue

                if frame is not self._worker_last_frame:
                    self.yolo_seg.predict(frame.color)
                    self._worker_display = self.yolo_seg.draw_detections(None)
                    self._worker_last_frame = frame

                job = self._take_job()
                if job is not None:
                    self.run_grasp_job(job, frame)
                else:
                    time.sleep(0.003)
        except Exception as e:
            self._ui_stop.set()
            aimrt.error(self.logger, f"VisionGraspModule worker error: {e}")
        finally:
            self._worker_exited.set()

    def run_grasp_job(self, job, frame):
        try:
            idx = self.yolo_seg.select_target(job.target_class, job.target_color)
            if idx is None:
                aimrt.warn(self.logger, "grasp event skipped: no target")
                raise GraspServiceError(
                    ERR_NO_TARGET,
                    f"no target detected: class={job.target_class!r} color={job.target_color!r}",
                )

            viz_enabled = self._ui_grasp_vis is not None
            boxes = self.yolo_seg.get_boxes_xyxy()
            grasps = self.get_graspnet_candidates(
                frame.color, frame.depth, boxes, idx, job.max_candidates,
                detect_collision=job.detect_collision,
                build_o3d=job.build_o3d and viz_enabled,
                max_grasp_width_m=job.max_grasp_width_m,
            )

            candidates = []
            # 手眼变换：相机 -> 法兰
            for g in grasps:
                xyz, quat = self.grasp_pose(g)
                candidates.append({
                    "score": float(g.score),
                    "width": float(g.width),
                    "position": [float(v) for v in xyz],
                    "orientation": [float(v) for v in quat],
                })

            if job.max_candidates > 0 and not candidates:
                raise GraspServiceError(ERR_NO_CANDIDATE, "no grasp candidate after width filter")

            job.result = candidates

            if self.grasp_log:
                self.log_grasp_result(grasps)

            if viz_enabled:
                cloud = self.gnet.get_o3d_cloud()
                if cloud is not None:
                    count = min(max(0, job.max_candidates), len(self.gnet.gg))
                    self.o3d_cloud = cloud
                    self.grasp_cands = self.gnet.gg[:count]
        except GraspServiceError as e:
            aimrt.warn(self.logger, f"grasp job failed: [{e.code}] {e.message}")
            job.error = e
        except Exception as e:
            aimrt.error(self.logger, f"grasp inference failed: {e}")
            job.error = GraspServiceError(ERR_INFERENCE_FAILED, f"grasp inference failed: {e}")
        finally:
            if job.event is not None:
                job.event.set()

    def log_grasp_result(self, grasps):
        c = self.gnet.counts
        aimrt.info(self.logger,
                   "\n---\ngrasp stats: \n"
                   f"  depth_ok={c.get('depth_ok', 0)} \n"
                   f"  input={c.get('input', 0)} \n"
                   f"  decoded={c.get('decoded', 0)} \n"
                   f"  after_bbox={c.get('after_bbox', 0)} \n"
                   f"  after_collision={c.get('after_collision', 0)} \n"
                   f"  after_width={c.get('after_width', 0)} \n"
                   f"  final={c.get('final', 0)}\n---")

        if grasps:
            best = grasps[0]
            aimrt.info(self.logger,
                       f"\n---\ngrasp candidate: \n"
                       f"  score={best.score:.4f} \n"
                       f"  width={best.width:.4f} \n"
                       f"  translation = {[round(float(v), 4) for v in best.translation]} \n"
                       f"  rotation    = {np.round(best.rotation_matrix, 4).tolist()} \n---")

            xyz, quat = self.grasp_pose(best)
            aimrt.info(self.logger,
                       f"\n---\ngrasp in end-effector frame (hand-eye): \n"
                       f"  xyz        = {[round(float(v), 6) for v in xyz]}  (m) \n"
                       f"  quaternion = {[round(float(v), 6) for v in quat]}  (w, x, y, z) \n---")

    def get_graspnet_candidates(self, color, depth, boxes, target_idx, max_candidates,
                                detect_collision=False, build_o3d=False,
                                max_grasp_width_m=0.09):
        """GraspNet 的共用主流程（不含选目标），RPC 与 Enter 两条路径都走这里。

        bbox/ROI -> 点云 -> 前向 -> bbox 过滤 -> (碰撞检测) -> 宽度过滤 ->
        NMS/排序取前 max_candidates。由 worker 线程调用。
        """
        bbox = tuple(int(v) for v in boxes[target_idx])
        # ROI 裁剪视野
        roi = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())

        self.gnet.build_end_points(
            color, depth, roi=roi,
            roi_expand_ratio=self.roi_expand_ratio,
            roi_margin_px=self.roi_margin_px,
            build_o3d=build_o3d,
        )
        self.gnet.decode_grasp()
        self.gnet.filter_grasps_by_bbox(
            bbox, depth.shape, self.target_margin_px, self.target_expand_ratio
        )
        if detect_collision:
            self.gnet.detect_collision()
        self.gnet.filter_grasps_by_width(max_grasp_width_m)

        gg = self.gnet.sort_grasps()
        cand_count = min(max(0, max_candidates), self.gnet.get_gg_length())

        gg_cands = [gg[i] for i in range(cand_count)]
        return gg_cands

    def grasp_pose(self, grasp):
        T_cam_grasp = np.eye(4, dtype=np.float64)
        T_cam_grasp[:3, :3] = np.asarray(grasp.rotation_matrix, dtype=np.float64)
        T_cam_grasp[:3, 3] = np.asarray(grasp.translation, dtype=np.float64).reshape(3)
        return self.camera.transform_grasp_by_hand_eye(T_cam_grasp)

    def _take_job(self):
        try:
            return self._worker_job_queue.get_nowait()
        except queue.Empty:
            return None

    def _submit_job(self, job):
        while True:
            try:
                self._worker_job_queue.put_nowait(job)
                return
            except queue.Full:
                try:
                    old = self._worker_job_queue.get_nowait()
                except queue.Empty:
                    continue
                if old.event is not None:
                    old.error = GraspServiceError(ERR_INFERENCE_FAILED, "superseded by newer request")
                    old.event.set()

    def infer_grasp_candidates(self, target_class, target_color, max_candidates,
                               detect_collision=False, build_o3d=False,
                               max_grasp_width_m=0.09):
        job = GraspJob(
            target_class=target_class,
            target_color=target_color,
            max_candidates=max(0, int(max_candidates)),
            detect_collision=detect_collision,
            build_o3d=build_o3d,
            max_grasp_width_m=float(max_grasp_width_m),
            event=threading.Event(),
        )
        self._submit_job(job)
        if not job.event.wait(JOB_TIMEOUT_S):
            raise GraspServiceError(ERR_INFERENCE_FAILED, "grasp job timeout")
        if job.error is not None:
            raise job.error
        return job.result
