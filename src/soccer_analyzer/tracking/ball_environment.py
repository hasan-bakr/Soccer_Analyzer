"""Physical surfaces and camera visibility are deliberately separate.

Unmarked space, a camera image edge, and a blind region never create walls.
Unknown wall heights cannot establish an airborne collision. Coordinates use
legacy z=0 for a grounded ball; radius converts to physical centre height.
"""
from dataclasses import dataclass
import numpy as np


def in_polygon(point, polygon):
    p=np.asarray(polygon,float);x,y=point;inside=False
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:inside=not inside
    return inside


@dataclass(frozen=True)
class WallSurface:
    surface_id: str
    start: tuple
    end: tuple
    inward_normal: tuple
    height_m: float | None = None
    position_sigma_m: float = .5
    restitution: float = .6
    tangential_retention: float = .9
    kind: str = 'wall'

    def __post_init__(self):
        a,b,n=map(lambda x:np.asarray(x,float),(self.start,self.end,self.inward_normal))
        if a.shape!=(2,) or b.shape!=(2,) or n.shape!=(2,) or not np.isfinite(np.r_[a,b,n]).all():raise ValueError('Finite 2-D wall geometry required')
        if np.linalg.norm(b-a)<1e-6 or abs(np.linalg.norm(n)-1)>1e-6 or abs(np.dot(b-a,n))>1e-5*np.linalg.norm(b-a):raise ValueError('Wall requires nonzero segment and perpendicular unit normal')
        if not 0<=self.restitution<=1 or not 0<=self.tangential_retention<=1:raise ValueError('Invalid retention')
        if self.position_sigma_m<0 or (self.height_m is not None and self.height_m<=0):raise ValueError('Invalid wall uncertainty/height')

    def contact(self, x, dt, radius_m=.10, gravity=0.):
        """Continuous time-to-plane proposal, NOT an automatic collision verdict."""
        if self.kind!='wall' or dt<=0:return None
        x=np.asarray(x,float);n=np.asarray(self.inward_normal);a=np.asarray(self.start);b=np.asarray(self.end)
        approach=float(x[3:5]@n)
        if approach>=-1e-9:return None
        distance=float((x[:2]-a)@n-radius_m)
        tau=-distance/approach
        if not 0<=tau<=dt:return None
        hit=x[:3]+x[3:]*tau;hit[2]-=.5*gravity*tau*tau
        u=float((hit[:2]-a)@(b-a)/np.dot(b-a,b-a))
        if not 0<=u<=1:return None
        centre_height=hit[2]+radius_m
        if self.height_m is None:
            if abs(hit[2])>.15:return None
        elif centre_height-radius_m>self.height_m:return None
        v=x[3:].copy();v[2]-=gravity*tau
        horizontal=v[:2];normal_part=float(horizontal@n)*n
        v[:2]=-self.restitution*normal_part+self.tangential_retention*(horizontal-normal_part)
        remaining=dt-tau;end=hit+v*remaining;end[2]-=.5*gravity*remaining*remaining;v[2]-=gravity*remaining
        return dict(surface_id=self.surface_id,time_to_contact_s=float(tau),contact_xyz_m=hit.tolist(),
                    proposed_x=np.r_[end,v].tolist(),position_sigma_m=self.position_sigma_m,
                    boundary=True,source='wall_contact_hypothesis',height_verified=self.height_m is not None)


class PhysicalEnvironment:
    def __init__(self, walls=(), blind_regions=None):
        self.walls=tuple(walls);self.blind_regions=blind_regions or {}
        ids=[w.surface_id for w in self.walls]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate surface IDs')

    def camera_visibility(self, camera_id, pixel):
        # No region supplied means UNKNOWN, not presumed visible.
        polygons=self.blind_regions.get(camera_id)
        if polygons is None:return 'unknown'
        return 'blind' if any(in_polygon(pixel,p) for p in polygons) else 'not_marked_blind'

    def contact_proposals(self,x,dt,radius_m=.10,gravity=0.):
        return [q for w in self.walls if (q:=w.contact(x,dt,radius_m,gravity)) is not None]
