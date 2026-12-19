"""Native DN110 elbow scene, RGB-D registration and object-frame grasp adapter.

Estimation takes only RGB-D-derived world points and a calibrated support height;
no simulator object state or spawn yaw is an estimator input. Registration
searches full rigid poses, including roll, and checks support consistency.
"""
from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
ROOT = WORKSPACE_ROOT
SOURCE = WORKSPACE_ROOT / 'guiji/dn110mm-U009_body.xml'
LIBRARY = WORKSPACE_ROOT / 'conveyor_grasp_bundle/grasp_library/library.json'
# Resting roll observed after settling the native collision body on the deck.
# This changes its world placement, never its object frame or library poses.
RESTING_ROLL_DEG = 22.0

def resting_orientation(yaw_deg):
    """World-Z yaw composed AFTER the object's stable resting roll (wxyz)."""
    y = math.radians(yaw_deg) / 2
    r = math.radians(RESTING_ROLL_DEG) / 2
    quat = np.array([math.cos(y)*math.cos(r), math.cos(y)*math.sin(r),
                     math.sin(y)*math.sin(r), math.sin(y)*math.cos(r)])
    c, s = math.cos(2*r), math.sin(2*r)
    rotation = yaw_rotation(2*y) @ np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    return quat, rotation

def resting_bounds(yaw_deg):
    vertices = geometry()[1] @ resting_orientation(yaw_deg)[1].T
    return vertices.min(axis=0), vertices.max(axis=0)

def resting_position(position, yaw_deg, support_z):
    result = np.asarray(position, dtype=float).copy()
    result[2] = support_z - resting_bounds(yaw_deg)[0][2] + .0002
    return result

def yaw_rotation(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

@lru_cache(maxsize=1)
def geometry():
    root=ET.parse(SOURCE).getroot()
    assets={x.get('name'):x for x in root.findall('asset/mesh')}
    vertices=[]
    # Git stores the XML and OBJ inputs with LF. Windows checkouts may use CRLF.
    digest=hashlib.sha256(SOURCE.read_bytes().replace(b'\r\n', b'\n'))
    for geom in root.findall('worldbody/body/geom'):
        if 'collision' not in geom.get('name',''):continue
        payload=(SOURCE.parent/assets[geom.get('mesh')].get('file')).read_bytes()
        digest.update(payload.replace(b'\r\n', b'\n'))
        v=np.array([[float(x) for x in line.split()[1:4]] for line in payload.decode().splitlines() if line.startswith('v ')])
        vertices.append(v+np.fromstring(geom.get('pos','0 0 0'),sep=' '))
    return root,np.unique(np.round(np.vstack(vertices),8),axis=0),digest.hexdigest()

def replace_scene_object(path, position, yaw_deg):
    tree=ET.parse(path); root=tree.getroot(); world=root.find('worldbody'); asset=root.find('asset')
    world.remove(world.find("body[@name='demo_pipe']"))
    asset.remove(asset.find("mesh[@name='demo_pipe_visual_mesh']"))
    source,_,_=geometry()
    for mesh in source.findall('asset/mesh'):
        if 'collision' not in mesh.get('name',''):continue
        mesh=copy.deepcopy(mesh);mesh.set('file',str((SOURCE.parent/mesh.get('file')).resolve()));asset.append(mesh)
    body=copy.deepcopy(source.find('worldbody/body'))
    body.set('name','demo_pipe');body.set('pos',' '.join(map(str,position)))
    body.set('quat',' '.join(map(str,resting_orientation(yaw_deg)[0])))
    body.find('freejoint').set('name','demo_pipe_free')
    for geom in list(body.findall('geom')):
        if 'collision' not in geom.get('name',''):body.remove(geom);continue
        geom.set('name','demo_pipe_wall_'+geom.get('name'))
        geom.attrib.update(contype='1',conaffinity='1',group='2',rgba='0.94 0.95 0.97 1',
            friction='0.6 0.005 0.0001',condim='4',solref='0.004 1',solimp='0.95 0.99 0.001')
    world.append(body);root.find('option').set('cone','elliptic')
    tree.write(path,encoding='utf-8',xml_declaration=True)

class PointTree:
    """Batch Euclidean nearest neighbors; NumPy-only KD tree, no new dependencies."""
    def __init__(self,points,leaf=48):
        self.points=np.asarray(points)
        def build(ids):
            p=self.points[ids];axis=int(np.argmax(np.ptp(p,axis=0)))
            if len(ids)<=leaf:return (ids,None,None,None)
            ids=ids[np.argsort(p[:,axis])];half=len(ids)//2
            return (axis,float(self.points[ids[half],axis]),build(ids[:half]),build(ids[half:]))
        self.root=build(np.arange(len(points)))
    def query(self,query):
        query=np.asarray(query);distance=np.full(len(query),np.inf);index=np.zeros(len(query),dtype=int)
        def visit(node,ids):
            if not len(ids):return
            axis,split,left,right=node
            if split is None:
                delta=query[ids,None,:]-self.points[axis][None,:,:]
                dist=np.einsum('ijk,ijk->ij',delta,delta);best=np.argmin(dist,axis=1);ds=dist[np.arange(len(ids)),best]
                take=ds<distance[ids];index[ids[take]]=axis[best[take]];distance[ids[take]]=ds[take];return
            side=query[ids,axis]<=split;a=ids[side];b=ids[~side]
            visit(left,a);visit(right,b)
            visit(right,a[(query[a,axis]-split)**2<distance[a]])
            visit(left,b[(query[b,axis]-split)**2<distance[b]])
        visit(self.root,np.arange(len(query)))
        return np.sqrt(distance),index

@lru_cache(maxsize=1)
def model_tree():
    _,vertices,_=geometry()
    voxels=np.floor((vertices-vertices.min(axis=0))/.004).astype(np.int32)
    _,indices=np.unique(voxels,axis=0,return_index=True)
    vertices=vertices[np.sort(indices)]
    return PointTree(vertices),vertices

@lru_cache(maxsize=1)
def dense_model_tree():
    _,vertices,_=geometry()
    return PointTree(vertices),vertices

@lru_cache(maxsize=1)
def surface_tree():
    source,_,_=geometry()
    assets={m.get('name'):m for m in source.findall('asset/mesh')}
    triangles=[]
    for geom in source.findall('worldbody/body/geom'):
        if 'collision' not in geom.get('name',''):continue
        lines=(SOURCE.parent/assets[geom.get('mesh')].get('file')).read_text().splitlines()
        v=np.array([[float(x) for x in line.split()[1:4]] for line in lines if line.startswith('v ')])
        v+=np.fromstring(geom.get('pos','0 0 0'),sep=' ')
        faces=np.array([[int(x.split('/')[0])-1 for x in line.split()[1:4]] for line in lines if line.startswith('f ')])
        triangles.append(v[faces])
    triangles=np.concatenate(triangles)
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    areas=np.linalg.norm(cross,axis=1)
    rng=np.random.default_rng(123)
    ids=rng.choice(len(triangles),250000,p=areas/areas.sum())
    uv=rng.random((len(ids),2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
    tri=triangles[ids]
    samples=tri[:,0]+uv[:,0,None]*(tri[:,1]-tri[:,0])+uv[:,1,None]*(tri[:,2]-tri[:,0])
    normals=cross[ids]/areas[ids,None]
    return PointTree(samples),samples,normals

def refine_surface(points,t,R):
    tree,samples,normals=surface_tree()
    for _ in range(80):
        local=(points-t)@R;dist,idx=tree.query(local)
        n=normals[idx];res=np.sum((local-samples[idx])*n,axis=1)
        keep=dist<min(.012,float(np.quantile(dist,.96)))
        nw=n[keep]@R.T
        J=np.column_stack((nw,np.cross(points[keep]-t,nw)))
        delta=np.linalg.lstsq(J,res[keep],rcond=None)[0]
        delta[:3]=np.clip(delta[:3],-.003,.003);delta[3:]=np.clip(delta[3:],-.035,.035)
        theta=np.linalg.norm(delta[3:]);v=delta[3:]/max(theta,1e-12)
        K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        R=(np.eye(3)+np.sin(theta)*K+(1-np.cos(theta))*(K@K))@R
        t=t+delta[:3]
        if np.linalg.norm(delta)<1e-6:break
    local=(points-t)@R;dist,idx=tree.query(local)
    res=np.sum((local-samples[idx])*normals[idx],axis=1)
    score=float(np.sqrt(np.mean(np.sort(res**2)[:int(.95*len(res))])))
    return score,t,R

def fit_elbow(points,belt_z=None,pose_prior=None,max_surface_rms=.0035):
    if len(points)<80:raise RuntimeError('Insufficient visible elbow pixels')
    points=np.asarray(points)[::max(1,len(points)//900)]
    tree,vertices=model_tree()
    center=(np.quantile(points,.01,axis=0)+np.quantile(points,.99,axis=0))/2
    starts=[]
    if pose_prior is not None:
        previous_t,previous_R=pose_prior
        com=np.fromstring(geometry()[0].find('worldbody/body/inertial').get('pos'),sep=' ')
        center_prior=np.asarray(previous_t)+np.asarray(previous_R)@com
        for roll in np.deg2rad([-24,-12,0,12,24]):
            c,s=np.cos(roll),np.sin(roll)
            R=np.asarray(previous_R)@np.array([[1,0,0],[0,c,-s],[0,s,c]])
            starts.append((center_prior-R@com,R))
    else:
        for yaw in np.arange(0,2*np.pi,np.pi/6):
            for roll in np.deg2rad([-90,-60,-30,0,30,60,90]):
                c,s=np.cos(roll),np.sin(roll)
                R=yaw_rotation(yaw)@np.array([[1,0,0],[0,c,-s],[0,s,c]])
                rotated=vertices@R.T
                t=center-(rotated.min(0)+rotated.max(0))/2
                if belt_z is None:
                    observed_bottom=float(np.quantile(points[:,2],.03))
                    t[2]=observed_bottom-rotated[:,2].min()
                else:
                    t[2]=belt_z-rotated[:,2].min()
                starts.append((t,R))
    def refine(t,R,steps):
        t,R=np.array(t,copy=True),np.array(R,copy=True)
        for _ in range(steps):
            dist,idx=tree.query((points-t)@R)
            keep=dist<=np.quantile(dist,.97)
            p=vertices[idx[keep]];q=points[keep]
            pc=p-p.mean(0);qc=q-q.mean(0)
            U,_,V=np.linalg.svd(pc.T@qc)
            D=np.eye(3);D[2,2]=np.linalg.det(V.T@U.T)
            newR=V.T@D@U.T;newt=q.mean(0)-newR@p.mean(0)
            change=np.linalg.norm(newt-t)+np.linalg.norm(newR-R)*.05
            t,R=newt,newR
            if change<1e-7:break
        dist,_=tree.query((points-t)@R)
        score=float(np.sqrt(np.mean(np.sort(dist)[:int(.97*len(dist))]**2)))
        return score,t,R
    initial=sorted([refine(t,R,15) for t,R in starts],key=lambda x:x[0])[:5]
    refined=[]
    for _,t,R in initial:
        score,t,R=refine(t,R,65)
        support=float((vertices@R.T+t)[:,2].min())
        if belt_z is None or abs(support-belt_z)<.005:
            refined.append((score,t,R))
    if not refined:raise RuntimeError(f'Elbow registration violates supplied support height {belt_z:.4f} m')
    surface_refined=[refine_surface(points,t,R) for _,t,R in sorted(refined,key=lambda x:x[0])[:3]]
    score,t,R=min(surface_refined,key=lambda x:x[0])
    if pose_prior is not None and score>.0003:
        return fit_elbow(points,belt_z,None,max_surface_rms)
    _,vertices,_=geometry()
    # This elbow is symmetric about its local X and mid-Z planes. The proper
    # half-turn about local Y is observationally equivalent, but shifts the
    # body origin by its full height. Keep the local Z axis upward so a
    # symmetry flip does not masquerade as 12 cm of translational velocity.
    if R[2,2]<0:
        t=t+R@np.array([0.,0.,float(vertices[:,2].min()+vertices[:,2].max())])
        R=R@np.diag([-1.,1.,-1.])
    if score>max_surface_rms:raise RuntimeError(f'Elbow CAD registration unreliable: {score*1000:.2f} mm (limit {max_surface_rms*1000:.2f} mm)')
    inferred_support=float((vertices@R.T+t)[:,2].min())
    return t,R,dict(pixels=len(points),surface_rms_m=score,orientation='elbow_se3',
        inferred_support_z_m=inferred_support,
        object_rotation_world=R.tolist(),yaw_deg=float(np.degrees(np.arctan2(R[1,0],R[0,0]))),
        assumption='Known geometry; multi-orientation SE3 registration; calibrated support consistency; RGB-D only')

def prepare_library(library,limit):
    _,_,fingerprint=geometry()
    if library['source_sha256']!=fingerprint:raise ValueError('Elbow source fingerprint differs from validated library')
    groups={}
    for c in sorted(library['candidates'],key=lambda c:(not c.get('robustness_test',{}).get('all_passed',False),-c.get('robustness_test',{}).get('passed',-1),-c['lift_test']['min_hold_lift_m'])):
        groups.setdefault((c['mouth_id'],c['grasp_mode']),[]).append(c)
    candidates=[]
    for group in groups.values():
        candidates.extend(group[:limit])
    return dict(library,candidates=candidates,control=candidates[0]['control'])

def world_poses(library,origin,rotation,insertion_offset=0.):
    from conveyor_library_grasp import quat_matrix
    mouths={x['id']:x for x in json.loads((WORKSPACE_ROOT/'conveyor_grasp_bundle/grasp_library/object.json').read_text(encoding='utf-8'))['mouths']}
    R=np.asarray(rotation)
    for c in library['candidates']:
        outward=R@np.array(mouths[c['mouth_id']]['outward_object'])
        position=origin+R@np.array(c['position_object_m'])
        yield dict(id=c['grasp_mode']+'/'+c['candidate_id'],source_candidate_id=c['candidate_id'],
            nominal_position=position,position=position-insertion_offset*outward,rotation=R@quat_matrix(c['quaternion_object_wxyz']),
            mouth_outward=outward,pipe_rotation=R,control=c['control'],mouth_id=c['mouth_id'])
