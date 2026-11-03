import aimrt_py

from protocols.pb._gen.graspnet_candidate_pb2 import GraspCandidateResponse
from protocols.pb._gen.graspnet_candidate_aimrt_rpc_pb2 import GraspCandidateService


# 业务错误码
ERR_OK = 0
ERR_NO_TARGET = 1
ERR_NO_CANDIDATE = 2
ERR_INFERENCE_FAILED = 3

class GraspServiceError(Exception):
    """可预期的推理失败，携带业务错误码和给客户端看的原因。"""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class GraspCandidateServiceImpl(GraspCandidateService):
    def __init__(self, provider, logger):
        super().__init__()
        self._provider = provider
        self._logger = logger

    def GetGraspCandidates(self, ctx_ref, req):
        rsp = GraspCandidateResponse()

        requested_width = float(req.max_grasp_width_m)

        aimrt_py.info(
            self._logger,
            f"\n---\nGraspCandidateService request: \nclass={req.target_class!r} \n"
            f"color={req.target_color!r} \nmax_candidates={req.max_candidates} \n"
            f"max_grasp_width_m={requested_width:.4f} \n"
            f"detect_collision={req.detect_collision} \nbuild_o3d={req.build_o3d}\n---",
        )

        candidates, error = self._provider(
            req.target_class, req.target_color, int(req.max_candidates),
            bool(req.detect_collision), bool(req.build_o3d),
            max_grasp_width_m=requested_width,
        )

        rsp.error.code = error.code
        rsp.error.msg = error.message
        if error.code != ERR_OK:
            aimrt_py.warn(self._logger, f"GraspCandidateService: [{error.code}] {error.message}")
            return aimrt_py.RpcStatus(), rsp

        for rank, c in enumerate(candidates, start=1):
            item = rsp.candidates.add()
            item.rank = rank
            item.score = float(c["score"])
            item.width = float(c["width"])

            x, y, z = c["position"]
            item.flange_grasp_pose.position.x = float(x)
            item.flange_grasp_pose.position.y = float(y)
            item.flange_grasp_pose.position.z = float(z)

            w, qx, qy, qz = c["orientation"]
            item.flange_grasp_pose.orientation.w = float(w)
            item.flange_grasp_pose.orientation.x = float(qx)
            item.flange_grasp_pose.orientation.y = float(qy)
            item.flange_grasp_pose.orientation.z = float(qz)

        aimrt_py.info(
            self._logger,
            f"GraspCandidateService response: {len(rsp.candidates)} candidates",
        )

        return aimrt_py.RpcStatus(), rsp
