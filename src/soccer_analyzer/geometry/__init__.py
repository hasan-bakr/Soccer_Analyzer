"""Camera geometry loaded from explicit project data, without legacy classes."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import cv2
import numpy as np


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    K_homography: np.ndarray
    world_to_cam: np.ndarray

    def __post_init__(self):
        self.R = np.ascontiguousarray(self.world_to_cam[:3, :3], dtype=float)
        self.R_T = np.ascontiguousarray(self.R.T, dtype=float)
        self.t = np.ascontiguousarray(self.world_to_cam[:3, 3], dtype=float)
        self._rvec = cv2.Rodrigues(self.R)[0]
        self._cam_to_world = np.linalg.inv(self.world_to_cam)
        self._camera_center_world = self._cam_to_world[:3, 3]
        self._projection_norm = self.world_to_cam[:3]
        self._projection = self.K @ self._projection_norm

    @property
    def projection_norm(self):
        return self._projection_norm

    @property
    def projection(self):
        return self._projection

    @property
    def camera_center_world(self):
        return self._camera_center_world

    @property
    def cam_to_world(self):
        return self._cam_to_world


class CameraGeometry:
    """Raw distorted pixels ↔ the saved metric camera frame.

    Camera XYZ retains its recorded height sign; tracking modules use positive-up
    metres. No automatic pose fitting, lens recalibration or point adjustment.
    Field-display coordinates are a reversible affine display convention only.
    """
    @classmethod
    def load(cls, path):
        path = Path(path)
        data = json.loads(path.read_text())
        if data['schema'] != 'soccer_analyzer_camera_geometry_v1':
            raise ValueError('Unsupported camera geometry schema')
        g = cls()
        g.models = {}
        for name, item in data['cameras'].items():
            arrays = [np.asarray(item[k], dtype=float) for k in ('K','dist','K_undistorted','world_to_cam')]
            K, D, U, T = arrays
            if K.shape != (3,3) or U.shape != (3,3) or T.shape != (4,4) or not all(np.isfinite(a).all() for a in arrays):
                raise ValueError(f'Invalid camera arrays: {name}')
            if not np.allclose(T[3], [0,0,0,1]) or not np.allclose(T[:3,:3] @ T[:3,:3].T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(T[:3,:3]),1):
                raise ValueError(f'Invalid rigid camera transform: {name}')
            g.models[name] = Camera(K,D,U,T)
        g.z_height_sign = float(data['height_sign'])
        if g.z_height_sign not in (-1.,1.):
            raise ValueError('Height sign must be ±1')
        g.field_length_m, g.field_width_m = data['field_dimensions_m']
        g.field_x_min,g.field_x_max,g.field_y_min,g.field_y_max = data['field_display_bounds']
        if min(g.field_length_m,g.field_width_m,g.field_x_max-g.field_x_min,g.field_y_max-g.field_y_min) <= 0:
            raise ValueError('Positive field dimensions required')
        g.geometry_cfg = SimpleNamespace(epipolar_distance_px=120., triangulation_reproj_px=30., min_height=0., max_height=7.5)
        g.geometry_health = {'stereo_enabled': len(g.models)==2, 'physically_validated':False, 'status':data['status']}
        g.calibration_audit = {'source':str(path), 'automatic_refit':False, 'physically_validated':False}
        return g

    def world_z_to_height(self,z):
        return float(z)*self.z_height_sign

    def field_to_world_xy(self,xy):
        x,y=xy
        return ((x-self.field_x_min)/(self.field_x_max-self.field_x_min)*self.field_length_m,
                (y-self.field_y_min)/(self.field_y_max-self.field_y_min)*self.field_width_m)

    def world_to_field_xy(self,xy):
        x,y=xy
        return (self.field_x_min+x/self.field_length_m*(self.field_x_max-self.field_x_min),
                self.field_y_min+y/self.field_width_m*(self.field_y_max-self.field_y_min))

    def undistort_image_point(self,camera_id,xy):
        m=self.models[camera_id]
        q=cv2.undistortPointsIter(np.asarray(xy,float).reshape(1,1,2),m.K,m.dist,None,None,
                                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-12))
        return tuple(q.reshape(2))

    def undistort_image_points(self,camera_id,xy_array):
        m=self.models[camera_id]
        pts=np.asarray(xy_array,dtype=float).reshape(-1,1,2)
        q=cv2.undistortPointsIter(pts,m.K,m.dist,None,None,
                                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-12))
        return q.reshape(-1,2)

    def build_projection_matrix(self,camera_id,normalized=False):
        m=self.models[camera_id]
        return m.projection_norm if normalized else m.projection

    def project_ground_point(self,camera_id,image_xy):
        m=self.models[camera_id]
        u,v=self.undistort_image_point(camera_id,image_xy)
        direction=m.R_T @ np.array([u,v,1.])
        origin=m.camera_center_world
        if abs(direction[2]) < 1e-12:
            raise ValueError('Ground ray is parallel to the ground')
        distance=-origin[2]/direction[2]
        if distance <= 0:
            raise ValueError('Ground is behind this camera ray')
        return self.world_to_field_xy((origin+distance*direction)[:2])

    def reproject_point(self,camera_id,xyz):
        m=self.models[camera_id];xyz=np.asarray(xyz,float)
        if (m.R[2]@xyz+m.t[2]) <= 0:
            return (float('nan'),float('nan'))
        uv=cv2.projectPoints(xyz.reshape(1,3),m._rvec,m.t,m.K,m.dist)[0]
        return tuple(uv.reshape(2))

    def reproject_points(self,camera_id,xyz_array):
        m=self.models[camera_id]
        pts=np.asarray(xyz_array,dtype=float).reshape(-1,3)
        cam_z=pts@m.R[2]+m.t[2]
        uv=cv2.projectPoints(pts.reshape(-1,1,3),m._rvec,m.t,m.K,m.dist)[0].reshape(-1,2)
        behind=cam_z <= 0
        if behind.any():
            uv[behind]=np.nan
        return uv

    def triangulate_ball_point(self,one,two):
        a,b=[self.models[k] for k in ('cam1','cam2')]
        u=np.asarray(self.undistort_image_point('cam1',one)).reshape(2,1)
        v=np.asarray(self.undistort_image_point('cam2',two)).reshape(2,1)
        h=cv2.triangulatePoints(a.projection_norm,b.projection_norm,u,v).ravel()
        if not np.isfinite(h).all() or abs(h[3]) < 1e-12:
            return None
        xyz=h[:3]/h[3]
        if any((m.world_to_cam[:3,:3]@xyz+m.world_to_cam[:3,3])[2]<=0 for m in (a,b)):
            return None
        return xyz

    def triangulation_reprojection_error(self,one,two,xyz):
        errors={c:float(np.linalg.norm(np.asarray(self.reproject_point(c,xyz))-p)) for c,p in [('cam1',one),('cam2',two)]}
        return dict(errors,max=max(errors.values()),mean=float(np.mean(list(errors.values()))))

    def epipolar_distance(self,one,two):
        from ..tracking.ball_measurement_selection import epipolar_diagnostics
        result=epipolar_diagnostics(self.models,[{'camera_id':'cam1','pixel_xy':one},{'camera_id':'cam2','pixel_xy':two}])
        return result['sampson_px'] if result and result['valid'] else float('inf')
