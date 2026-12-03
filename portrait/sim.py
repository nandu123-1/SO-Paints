"""Independent MuJoCo joint-chain and paper-contact replay. Runs without OpenGL."""
import json
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring
import mujoco
import numpy as np
from PIL import Image,ImageDraw
from .model import BASE, ORIGINS, JOINTS, LIMITS, forward, resolve_tip
from .path import resolve_size, strokes, virtual_grid, trajectory

INK={'black':'#242423','green':'#45a35a','gray':'#888885','orange':'#de752a'}


def numbers(a):
    return ' '.join(f'{x:.10g}' for x in a)


def scene(tip=None, paper_pos_mm=(285.0, -18.0, -22.5), size_mm=None):
    box = resolve_size(size_mm)
    active_tip = resolve_tip() if tip is None else np.asarray(tip, dtype=float)
    root=Element('mujoco',model='SO-101 marker')
    SubElement(root,'compiler',angle='degree')
    world=SubElement(root,'worldbody')
    SubElement(world,'geom',name='paper',type='box',size=numbers([box[1]/2000, box[0]/2000, .0005]),
               pos=numbers(np.asarray(paper_pos_mm)/1000),contype='1',conaffinity='2')
    body=world
    for i,(name,matrix) in enumerate(zip(JOINTS,BASE)):
        quat=np.empty(4)
        mujoco.mju_mat2Quat(quat,np.ascontiguousarray(matrix[:3,:3]).flatten())
        body=SubElement(body,'body',name=name,pos=numbers(matrix[:3,3]/1000),quat=numbers(quat))
        SubElement(body,'joint',name=name,type='hinge',axis='0 0 1',range=numbers(LIMITS[i]))
        end=np.array(ORIGINS[i+1][0]) if i<4 else active_tip
        SubElement(body,'geom',type='capsule',size='.008',fromto='0 0 0 '+numbers(end/1000),
                   contype='0',conaffinity='0',rgba='.65 .65 .67 1')
    SubElement(body,'geom',name='nib',type='sphere',pos=numbers(active_tip/1000),size='.0008',contype='2',conaffinity='1')
    return tostring(root,encoding='unicode')


def run(directory, strokes_path=None, nib_width=6, mount='gripper', pen_extension=None, mount_angle=90.0, tip=None, size_mm=None, scale=None, offset_mm=None):
    out=Path(directory)
    out.mkdir(parents=True,exist_ok=True)
    box=resolve_size(size_mm)
    active_tip=resolve_tip(mount,pen_extension,mount_angle,tip)
    plan=strokes(strokes_path,size_mm=box,scale=scale,offset_mm=offset_mm)
    try:
        grid=virtual_grid(mount=mount,pen_extension_mm=pen_extension,mount_angle=mount_angle,tip=active_tip,size_mm=box)
        q,_,mark,ids=trajectory(plan,grid,tip=active_tip,size_mm=box)
    except ValueError as exc:
        # The simulated sheet sits at a fixed spot for each mount; a big sheet can leave its reach.
        raise ValueError(f'{exc} (simulated {box[0]:.0f} x {box[1]:.0f} mm sheet with mount={mount}: '
                         'use the mount you draw with, or a smaller --paper-size)') from exc
    xyz_grid=forward(grid.reshape(-1,5),tip=active_tip).reshape(2,3,3,3)
    paper_cx=float(xyz_grid[0,:,:,0].mean())
    paper_cy=float(xyz_grid[0,:,:,1].mean())
    paper_cz=float(xyz_grid[0,:,:,2].mean())
    xml=scene(tip=active_tip,paper_pos_mm=(paper_cx,paper_cy,paper_cz-0.5),size_mm=box)
    model=mujoco.MjModel.from_xml_string(xml)
    data=mujoco.MjData(model)
    nib=model.geom('nib').id
    tip_pos=np.empty((len(q),3)); contact=np.zeros(len(q),bool)
    for i,angles in enumerate(q):
        data.qpos[:]=np.deg2rad(angles)
        mujoco.mj_forward(model,data)
        tip_pos[i]=data.geom_xpos[nib]*1000
        contact[i]=data.ncon>0
    residual=np.linalg.norm(forward(q,tip=active_tip)-tip_pos,axis=1)
    if np.any(mark & ~contact) or residual.max()>.01:
        raise ValueError('MuJoCo contact or forward kinematics disagrees with the plan')
    # World millimetres to the printed working rectangle, with the far edge at the top.
    xy=np.column_stack([(paper_cy+box[0]/2)-tip_pos[:,1],(paper_cx+box[1]/2)-tip_pos[:,0]])
    scale=7; pad=18
    im=Image.new('RGB',tuple((box*scale+2*pad).astype(int)),'#faf9f5')
    draw=ImageDraw.Draw(im)
    points=(xy*scale+pad).round().astype(int)
    for i in np.flatnonzero(mark & contact):
        draw.line([tuple(points[i-1]),tuple(points[i])],INK[plan[ids[i]][0]],width=nib_width)
    im.save(out/'portrait.png')
    np.savez_compressed(out/'trajectory.npz',joint_degrees=q,paper_mm=xy,tip_mm=tip_pos,contact=contact,
                        drawing=mark,stroke=ids)
    (out/'so101.xml').write_text(xml+'\n')
    stats={'mount':mount,'tip_mm':np.round(active_tip,3).tolist(),'paper_mm':np.round(box,2).tolist(),
           'strokes':len(plan),'per_colour':{c:sum(s[0]==c for s in plan) for c in INK},
           'joint_poses':len(q),'confirmed_ink_segments':int((mark&contact).sum()),
           'max_model_disagreement_mm':float(residual.max())}
    (out/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
    # A GIF uses the simulated nib path for ink and the five simulated joint angles for the side view.
    board=Image.new('RGB',(300,252),'#faf9f5')
    gif_scale=min((300-24)/box[0],(252-24)/box[1])  # fit any --paper-size, not just 136 x 108 mm
    pen=ImageDraw.Draw(board); snapshots=[]; anchors=set(np.linspace(0,len(q)-1,90,dtype=int))
    chain=forward(q,links=True,tip=active_tip)
    for i in range(len(q)):
        if mark[i] and contact[i]:
            seg=(xy[i-1:i+1]*gif_scale+12).round().astype(int)
            pen.line([tuple(seg[0]),tuple(seg[1])],INK[plan[ids[i]][0]],width=2)
        if i not in anchors: continue
        frame=Image.new('RGB',(600,252),'#ebeae6');frame.paste(board)
        side=ImageDraw.Draw(frame);side.text((319,12),'SO-101  /  side view',fill='#262627')
        side.line((305,200,596,200),fill='#c6beb2',width=2)
        links=[(int(312+x*.68),int(186-z*.68)) for x,_,z in chain[i]]
        side.line(links,fill='#4d5360',width=5)
        for x,y in links[:-1]:side.ellipse((x-3,y-3,x+3,y+3),fill='#b0b1ac')
        x,y=links[-1];side.ellipse((x-3,y-3,x+3,y+3),fill=INK[plan[ids[i]][0]] if ids[i]>=0 else '#272727')
        snapshots.append(frame)
    snapshots[0].save(out/'replay.gif',save_all=True,append_images=snapshots[1:],duration=110,loop=0)
    print(json.dumps(stats,indent=2))
