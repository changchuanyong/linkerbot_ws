"""Batched signed sphere-to-pipe distances on the U009 collision mesh."""

import xml.etree.ElementTree as ET
import numpy as np
import torch
import warp as wp

@wp.kernel
def query_distances(mesh: wp.uint64, points: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    point = points[i]
    query = wp.mesh_query_point_sign_winding_number(mesh,point,1.0)
    distance = float(1.0)
    if query.result:
        near = wp.mesh_eval_position(mesh,query.face,query.u,query.v)
        distance = wp.length(point-near)*query.sign
    out[i] = distance

class PipeMesh:
    def __init__(self,root,bounds):
        scene = ET.parse(root/'dn110mm-U009_body.xml')
        assets = {element.get('name'):element for element in scene.findall('.//asset/mesh')}
        verts,faces = [],[]
        n = 0
        for geom in scene.findall('.//geom'):
            if '_collision_' not in geom.get('name',''):continue
            mesh = assets[geom.get('mesh')]
            assert mesh.get('scale','1 1 1')=='1 1 1' and not any(
                geom.get(k) for k in ('quat','euler','axisangle','xyaxes','zaxis'))
            vs,fs = [],[]
            for line in (root/mesh.get('file')).read_text().splitlines():
                items = line.split()
                if not items:continue
                if items[0]=='v':
                    vs.append([float(v) for v in items[1:]])
                if items[0]=='f':
                    assert len(items)==4
                    fs.append([int(v.split('/')[0])-1+n for v in items[1:]])
            points = np.asarray(vs)+np.array(geom.get('pos').split(),dtype=float)
            local_faces = np.asarray(fs)-n
            triangles = points[local_faces]
            volume6 = (triangles[:,0]*np.cross(triangles[:,1],triangles[:,2])).sum()
            if volume6 <= 0:
                raise ValueError(f'invalid mesh orientation for {mesh.get("file")}')
            verts.append(points)
            faces.extend(fs)
            n += len(vs)
        vertices=np.concatenate(verts)
        if np.max(abs(np.stack([vertices.min(0), vertices.max(0)]) - bounds)) >= .001:
            raise ValueError('U009 collision mesh bounds differ from the supplied object bounds')
        self.mesh=wp.Mesh(points=wp.array(vertices,dtype=wp.vec3,device='cuda:0'),
            indices=wp.array(np.asarray(faces,np.int32).ravel(),dtype=wp.int32,device='cuda:0'),
            support_winding_number=True)
        self.parts=len(verts); self.faces=len(faces)

    def distance(self,local):
        points=local.reshape(-1,3).contiguous()
        out=torch.empty(len(points),device=points.device,dtype=points.dtype)
        stream=wp.stream_from_torch(torch.cuda.current_stream())
        wp.launch(query_distances,len(points),inputs=[self.mesh.id,wp.from_torch(points,dtype=wp.vec3),wp.from_torch(out)],
            stream=stream,device='cuda:0')
        return out.reshape(local.shape[:-1])
