"""MuJoCo implementation of :class:`~sim_adapter.base.SimAdapter` (``--sim mujoco``).

Used for MolmoSpaces assets (MJCF) and as a third physics backend for URDF scenes.

Design
------
* **One MjSpec, compiled lazily.** Loads edit ``self.spec``; the next query compiles it
  (``spec.recompile`` keeps qpos/qvel/ctrl of existing elements). So every call works before
  :meth:`build` - ``Robot.__init__`` resolves joints, resets the start pose and installs
  gains before env.py calls ``build()`` - and bodies may still be added afterwards.
* **Handles are names, never compiled ids**, so they survive recompiles:
  body = int handle, joint = ``"j:<full name>"``, link = ``"b:<full body name>"`` or
  ``"s:<full site name>"``. Every attached asset gets a unique prefix ``b<handle>/``; the
  public names (``JointInfo.name``, ``child_link_name``) have it stripped, so
  ``get_link_index_by_name(robot, "panda_hand")`` works as on the other simulators.
* **Model parameters** changed after load (friction, armature, joint friction, colour) are
  recorded as patches and re-applied after every compile, so a later recompile cannot undo
  them.
* Conventions at this boundary: quaternions xyzw, radians, plain floats, view/projection
  flat-16 column-major. Depth is metres along the optical axis (``DEPTH_LINEAR_METRIC``).
"""

import math
import os
import re

import mujoco
import numpy as np

import config
from sim_adapter import transforms
from sim_adapter.base import (
    DEPTH_LINEAR_METRIC,
    JOINT_FIXED,
    JOINT_OTHER,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    CameraFrame,
    JointInfo,
    JointState,
    SimAdapter,
)
from sim_adapter.camera_math import gl_projection_matrix, gl_view_matrix, spherical_camera_pose

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CAMERA_NAME = "lmtg_camera"
_MAX_OFFSCREEN = 1280

# Default position-servo gains for joints that get commanded without configure_motor_gains
# (passive object joints driven by a profile). Arm/finger gains come from the robot profile.
_DEFAULT_KP = 500.0
_DEFAULT_KV = 50.0


def _log(msg):
    print(f"[MuJoCoAdapter] {msg}", flush=True)


def _wxyz(q_xyzw):
    x, y, z, w = (float(v) for v in q_xyzw)
    return [w, x, y, z]


def _xyzw(q_wxyz):
    w, x, y, z = (float(v) for v in q_wxyz)
    return [x, y, z, w]


def _strip(full, prefix):
    return full[len(prefix):] if prefix and full.startswith(prefix) else full


class _Body:
    __slots__ = ("handle", "prefix", "root", "kind", "path")

    def __init__(self, handle, prefix, root, kind, path=None):
        self.handle = handle
        self.prefix = prefix      # e.g. "b3/"
        self.root = root          # full name of the root body
        self.kind = kind          # "urdf" | "mjcf" | "plane" | "shape"
        self.path = path


class MuJoCoAdapter(SimAdapter):
    name = "mujoco"
    depth_encoding = DEPTH_LINEAR_METRIC
    debug_draw_in_captures = True

    def __init__(self, dt=None, substeps=2):
        self.control_dt = float(dt or config.control_dt)
        self.substeps = max(1, int(substeps))
        self.spec = None
        self.model = None
        self.data = None
        self._dirty = True
        self._connected = False
        self._gui = False
        self._viewer = None
        self._built = False
        self._bodies = {}
        self._next_handle = 1
        self._patches = []          # callables(model) re-applied after every compile
        self._actuators = {}        # full joint name -> actuator name
        self._torque_mode = {}      # full joint name -> (kp, biasprm[:3]) saved while commanding torque
        self._asset_roots = [_REPO_ROOT]
        self._renderers = {}        # (w, h) -> mujoco.Renderer, tied to self.model
        self._renderer_model = None
        self._markers = {}
        self._next_marker = 1
        self._mount_parent = None   # (handle, body full name) for set_mount_parent
        self._warned = set()

    # ------------------------------------------------------------------ lifecycle
    def connect(self, gui=False):
        spec = mujoco.MjSpec()
        spec.modelname = "lmtg"
        spec.compiler.fusestatic = False      # keep fixed links (panda_hand, grasp targets)
        spec.compiler.discardvisual = False
        spec.compiler.balanceinertia = True
        spec.compiler.autolimits = True
        spec.option.timestep = self.control_dt / self.substeps
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10.0
        spec.visual.global_.offwidth = _MAX_OFFSCREEN
        spec.visual.global_.offheight = _MAX_OFFSCREEN
        spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5],
                                 castshadow=False)
        spec.worldbody.add_camera(name=_CAMERA_NAME, pos=[1, 1, 1], fovy=float(config.fov))
        self.spec = spec
        self._gui = bool(gui)
        self._connected = True
        self._dirty = True
        _log(f"connected (gui={self._gui}) mujoco={mujoco.__version__} "
             f"timestep={spec.option.timestep:.6f} substeps={self.substeps}")

    def disconnect(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        self._connected = False

    def is_connected(self):
        return self._connected

    def is_gui(self):
        return self._gui

    def set_gravity(self, x, y, z):
        self.spec.option.gravity = [float(x), float(y), float(z)]
        self._dirty = True

    def set_asset_search_path(self, path=None):
        roots = [path] if path else []
        for env_var in ("LMTG_ASSET_ROOT", "MOLMOSPACES_ASSETS"):
            if os.environ.get(env_var):
                roots.append(os.environ[env_var])
        for r in roots:
            if r and r not in self._asset_roots:
                self._asset_roots.append(r)

    def build(self):
        self._ensure()
        self._built = True
        m = self.model
        _log(f"built: nbody={m.nbody} njnt={m.njnt} nu={m.nu} ngeom={m.ngeom} "
             f"timestep={m.opt.timestep:.6f} substeps={self.substeps} extent={m.stat.extent:.2f}")
        if self._gui and self._viewer is None:
            try:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            except Exception as exc:
                _log(f"viewer unavailable: {exc}")

    def step(self):
        m, d = self._ensure()
        for _ in range(self.substeps):
            mujoco.mj_step(m, d)
        if self._viewer is not None:
            try:
                self._viewer.sync()
            except Exception:
                pass

    # ------------------------------------------------------------------ compile
    def _ensure(self):
        if self.spec is None:
            raise RuntimeError("MuJoCoAdapter: connect() first")
        if self._dirty or self.model is None:
            if self.model is None:
                self.model = self.spec.compile()
                self.data = mujoco.MjData(self.model)
            else:
                self.model, self.data = self.spec.recompile(self.model, self.data)
            for patch in self._patches:
                patch(self.model)
            if self._torque_mode:
                # The recompile restored the position servos from the spec; hold where we are.
                for full in self._torque_mode:
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, full)
                    aid = self._actuator_id(full)
                    if jid >= 0 and aid is not None:
                        self.data.ctrl[aid] = self.data.qpos[self.model.jnt_qposadr[jid]]
                _log(f"recompile: {len(self._torque_mode)} torque-commanded joints back to position hold")
                self._torque_mode.clear()
            mujoco.mj_forward(self.model, self.data)
            self._dirty = False
            if self._viewer is not None:
                _log("WARNING: model recompiled after the viewer opened; viewer shows the old model")
        return self.model, self.data

    def _patch(self, fn):
        """Apply a model-parameter change now and after every future recompile."""
        self._patches.append(fn)
        if self.model is not None and not self._dirty:
            fn(self.model)

    # ------------------------------------------------------------------ name helpers
    def _b(self, body):
        try:
            return self._bodies[int(body)]
        except (KeyError, TypeError, ValueError):
            raise KeyError(f"MuJoCoAdapter: unknown body handle {body!r}") from None

    def _body_id(self, full):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, full)

    def _subtree_body_ids(self, body):
        m, _ = self._ensure()
        entry = self._b(body)
        if entry.kind == "scene":
            # Whole-scene MJCF: every body attached with this handle's prefix.
            return [b for b in range(1, m.nbody) if m.body(b).name.startswith(entry.prefix)]
        root = self._body_id(entry.root)
        if root < 0:
            return []
        out = []
        for b in range(m.nbody):
            a = b
            while a > 0 and a != root:
                a = m.body_parentid[a]
            if a == root:
                out.append(b)
        return out

    def _joint_id(self, joint):
        m, _ = self._ensure()
        if isinstance(joint, str) and joint.startswith("j:"):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint[2:])
            if jid >= 0:
                return jid
        raise KeyError(f"MuJoCoAdapter: unknown joint handle {joint!r}")

    def _resolve_joint(self, body, joint):
        """Accept a joint handle or a local ordinal (index into the joint table)."""
        if isinstance(joint, str):
            return self._joint_id(joint)
        info = self._joint_table(body)[int(joint)]
        return self._joint_id(info.index)

    def _link_ref(self, body, link):
        """-> ("body", id) | ("site", id)."""
        m, _ = self._ensure()
        if link is None or (isinstance(link, (int, np.integer)) and int(link) == -1):
            return "body", self._body_id(self._b(body).root)
        if isinstance(link, str):
            kind, full = link[:2], link[2:]
            if kind == "b:":
                return "body", mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, full)
            if kind == "s:":
                return "site", mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, full)
        raise KeyError(f"MuJoCoAdapter: unknown link handle {link!r} (link indices are names on MuJoCo)")

    # ------------------------------------------------------------------ asset paths
    def _resolve_path(self, path):
        if os.path.isabs(path) and os.path.exists(path):
            return path
        for root in [os.getcwd()] + self._asset_roots:
            cand = os.path.join(root, path)
            if os.path.exists(cand):
                return os.path.abspath(cand)
        raise FileNotFoundError(f"MuJoCoAdapter: asset '{path}' not found in cwd or {self._asset_roots}")

    @staticmethod
    def _read_urdf(path):
        """Make mesh paths absolute (``package://`` and relative) so MuJoCo finds them."""
        base = os.path.dirname(os.path.abspath(path))
        with open(path, "r", encoding="utf-8") as fh:
            txt = fh.read()

        def fix(match):
            fn = match.group(2)
            if fn.startswith("package://"):
                fn = fn[len("package://"):]
            if not os.path.isabs(fn):
                fn = os.path.join(base, fn)
            return f'{match.group(1)}"{os.path.normpath(fn).replace(os.sep, "/")}"'

        return re.sub(r'(filename\s*=\s*)"([^"]+)"', fix, txt)

    @staticmethod
    def _scale_spec(child, s):
        """PyBullet ``globalScaling``: geometry, frames and inertia scale; mass does not."""
        for mesh in child.meshes:
            mesh.scale = [float(v) * s for v in mesh.scale]
        for body in child.bodies:
            body.pos = [float(v) * s for v in body.pos]
            body.ipos = [float(v) * s for v in body.ipos]
            body.inertia = [float(v) * s * s for v in body.inertia]
            body.fullinertia = [float(v) * s * s for v in body.fullinertia]
        for geom in child.geoms:
            geom.pos = [float(v) * s for v in geom.pos]
            if geom.type != mujoco.mjtGeom.mjGEOM_MESH:
                geom.size = [float(v) * s for v in geom.size]
        for site in child.sites:
            site.pos = [float(v) * s for v in site.pos]
        for joint in child.joints:
            joint.pos = [float(v) * s for v in joint.pos]

    # ------------------------------------------------------------------ bodies
    def _new_handle(self):
        h = self._next_handle
        self._next_handle += 1
        return h

    def _attach_parent(self):
        if self._mount_parent is not None:
            _h, full = self._mount_parent
            self._mount_parent = None
            return self.spec.body(full)
        return self.spec.worldbody

    def set_mount_parent(self, handle, body_name):
        """Attach the **next** loaded asset under ``body_name`` of ``handle`` (mobile base)."""
        entry = self._b(handle)
        self._mount_parent = (handle, entry.prefix + body_name)

    def load_urdf(self, path, position=None, orientation_q=None, fixed_base=False,
                  scaling=1.0, links_to_keep=None):
        if os.path.basename(str(path)).lower() == "plane.urdf":
            return self._add_ground_plane()
        if str(path).lower().endswith(".xml"):
            return self.load_mjcf(path, position, orientation_q, fixed_base=fixed_base)
        resolved = self._resolve_path(path)
        child = mujoco.MjSpec.from_string(self._read_urdf(resolved))
        return self._attach_child(child, resolved, "urdf", position, orientation_q, fixed_base, scaling)

    def load_mjcf(self, path, position=None, orientation_q=None, fixed_base=True, scaling=1.0):
        resolved = self._resolve_path(path)
        child = mujoco.MjSpec.from_file(resolved)
        return self._attach_child(child, resolved, "mjcf", position, orientation_q, fixed_base, scaling)

    def _adopt_scene_options(self, child):
        """A whole scene (e.g. iTHOR) brings tuned contact settings; attach keeps the parent's,
        so copy them (our timestep/integrator stay: they are tied to control_dt)."""
        for f in ("cone", "impratio", "noslip_iterations", "noslip_tolerance"):
            setattr(self.spec.option, f, getattr(child.option, f))
        for f in ("njmax", "nconmax"):
            if getattr(child, f, -1) > 0:
                setattr(self.spec, f, max(getattr(self.spec, f), getattr(child, f)))
        _log(f"scene options: cone={int(self.spec.option.cone)} impratio={self.spec.option.impratio} "
             f"noslip={self.spec.option.noslip_iterations} njmax={self.spec.njmax} nconmax={self.spec.nconmax}")
        for f in ("cone", "impratio", "noslip_iterations", "noslip_tolerance"):
            setattr(child.option, f, getattr(self.spec.option, f))
        child.option.gravity = self.spec.option.gravity
        child.visual.map.znear = self.spec.visual.map.znear

    def _attach_child(self, child, path, kind, position, orientation_q, fixed_base, scaling):
        h = self._new_handle()
        prefix = f"b{h}/"
        if scaling is not None and float(scaling) != 1.0:
            self._scale_spec(child, float(scaling))
        root = child.worldbody.first_body()
        if root is None:
            raise ValueError(f"MuJoCoAdapter: '{path}' has no bodies")
        if not fixed_base and not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root.joints):
            root.add_freejoint()
        if kind == "mjcf" and child.worldbody.next_body(root) is not None:
            kind = "scene"
            self._adopt_scene_options(child)
        root_name = root.name or "root"
        root.name = root_name
        parent = self._attach_parent()
        frame = parent.add_frame(pos=[float(v) for v in (position or [0, 0, 0])],
                                 quat=_wxyz(orientation_q or [0, 0, 0, 1]))
        if kind in ("mjcf", "scene"):
            # Whole worldbody (scenes keep their static geoms/lights); assets are prefixed too.
            frame_child = self.spec.attach(child, prefix=prefix, frame=frame)
            del frame_child
        else:
            frame.attach_body(root, prefix, "")
        self._bodies[h] = _Body(h, prefix, prefix + root_name, kind, path)
        self._dirty = True
        _log(f"loaded {kind} '{os.path.basename(path)}' -> body {h} root='{prefix + root_name}' "
             f"fixed={bool(fixed_base)} scale={scaling}")
        return h

    def _add_ground_plane(self):
        h = self._new_handle()
        name = f"b{h}/plane"
        body = self.spec.worldbody.add_body(name=name)
        tex = self.spec.add_texture(name=f"b{h}/grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                                    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                                    rgb1=[0.35, 0.37, 0.4], rgb2=[0.45, 0.47, 0.5],
                                    width=512, height=512)
        del tex
        mat = self.spec.add_material(name=f"b{h}/grid")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"b{h}/grid"
        mat.texrepeat = [8, 8]
        body.add_geom(name=f"b{h}/plane_geom", type=mujoco.mjtGeom.mjGEOM_PLANE,
                      size=[10, 10, 0.05], material=f"b{h}/grid")
        self._bodies[h] = _Body(h, f"b{h}/", name, "plane")
        self.ground_handle = h
        self._dirty = True
        return h

    def remove_body(self, body):
        entry = self._b(body)
        target = self.spec.body(entry.root)
        if target is not None:
            self.spec.delete(target)
        self._bodies.pop(int(body), None)
        self._dirty = True

    def get_base_pose(self, body):
        _, d = self._ensure()
        bid = self._body_id(self._b(body).root)
        return [float(v) for v in d.xpos[bid]], _xyzw(d.xquat[bid])

    def set_base_pose(self, body, position=None, orientation_q=None):
        m, d = self._ensure()
        bid = self._body_id(self._b(body).root)
        jadr = m.body_jntadr[bid]
        if jadr >= 0 and m.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
            q = m.jnt_qposadr[jadr]
            if position is not None:
                d.qpos[q:q + 3] = [float(v) for v in position]
            if orientation_q is not None:
                d.qpos[q + 3:q + 7] = _wxyz(orientation_q)
            d.qvel[m.jnt_dofadr[jadr]:m.jnt_dofadr[jadr] + 6] = 0.0
            mujoco.mj_forward(m, d)
            return
        # Fixed body: move its attachment (relative to the parent) and recompile.
        spec_body = self.spec.body(self._b(body).root)
        if position is not None:
            spec_body.pos = [float(v) for v in position]
        if orientation_q is not None:
            spec_body.quat = _wxyz(orientation_q)
        self._dirty = True

    def _geoms_of_bodies(self, body_ids):
        m = self.model
        ids = set(body_ids)
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] in ids]

    def get_aabb(self, body, link=-1):
        m, d = self._ensure()
        if link is None or (isinstance(link, (int, np.integer)) and int(link) == -1):
            bodies = self._subtree_body_ids(body)
        else:
            kind, lid = self._link_ref(body, link)
            bodies = [lid if kind == "body" else m.site_bodyid[lid]]
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for g in self._geoms_of_bodies(bodies):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            center = m.geom_aabb[g, :3]
            half = m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            c = d.geom_xpos[g] + R @ center
            ext = np.abs(R) @ half
            lo = np.minimum(lo, c - ext)
            hi = np.maximum(hi, c + ext)
        if not np.all(np.isfinite(lo)):
            p, _ = self.get_base_pose(body)
            return list(p), list(p)
        return [float(v) for v in lo], [float(v) for v in hi]

    def _link_geoms(self, body, link):
        m, _ = self._ensure()
        if link is None or (isinstance(link, (int, np.integer)) and int(link) == -1):
            bid = self._body_id(self._b(body).root)
        else:
            kind, lid = self._link_ref(body, link)
            bid = lid if kind == "body" else m.site_bodyid[lid]
        return [m.geom(g).name or g for g in self._geoms_of_bodies([bid])]

    def _geom_ids(self, m, keys):
        out = []
        for k in keys:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, k) if isinstance(k, str) else int(k)
            if gid >= 0:
                out.append(gid)
        return out

    def change_dynamics(self, body, link, **kwargs):
        keys = self._link_geoms(body, link)
        lat = kwargs.pop("lateralFriction", None)
        spin = kwargs.pop("spinningFriction", None)
        roll = kwargs.pop("rollingFriction", None)
        mass = kwargs.pop("mass", None)

        def patch(m):
            for g in self._geom_ids(m, keys):
                if lat is not None:
                    m.geom_friction[g, 0] = float(lat)
                if spin is not None:
                    m.geom_friction[g, 1] = float(spin)
                if roll is not None:
                    m.geom_friction[g, 2] = float(roll)

        if lat is not None or spin is not None or roll is not None:
            self._patch(patch)
        if mass is not None:
            _, lid = self._link_ref(body, link)
            name = self.model.body(lid).name
            self.spec.body(name).mass = float(mass)
            self._dirty = True
        if kwargs:
            key = ("change_dynamics", tuple(sorted(kwargs)))
            if key not in self._warned:
                self._warned.add(key)
                _log(f"change_dynamics: ignoring unsupported keys {sorted(kwargs)}")

    def set_visual(self, body, link, texture=None, rgba=None):
        if rgba is None:
            return
        keys = self._link_geoms(body, link)
        col = [float(v) for v in rgba]

        def patch(m):
            for g in self._geom_ids(m, keys):
                m.geom_rgba[g] = col
                m.geom_matid[g] = -1

        self._patch(patch)

    # --- primitive shapes ------------------------------------------------
    def create_visual_shape(self, shape, **kwargs):
        return {"shape": shape, "visual": True, **kwargs}

    def create_collision_shape(self, shape, **kwargs):
        return {"shape": shape, "visual": False, **kwargs}

    @staticmethod
    def _geom_kwargs(desc):
        shape = desc["shape"]
        if shape == "sphere":
            return dict(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[float(desc.get("radius", 0.05)), 0, 0])
        if shape == "box":
            he = desc.get("halfExtents", [0.05, 0.05, 0.05])
            return dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[float(v) for v in he])
        if shape == "cylinder":
            length = desc.get("length", desc.get("height", 0.1))
            return dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        size=[float(desc.get("radius", 0.05)), float(length) / 2.0, 0])
        raise ValueError(f"MuJoCoAdapter: unsupported shape '{shape}'")

    def create_body(self, mass=0.0, collision_shape=None, visual_shape=None,
                    position=None, orientation_q=None):
        h = self._new_handle()
        name = f"b{h}/body"
        body = self.spec.worldbody.add_body(name=name, pos=[float(v) for v in (position or [0, 0, 0])],
                                            quat=_wxyz(orientation_q or [0, 0, 0, 1]))
        if float(mass) > 0:
            body.add_freejoint()
        if collision_shape is not None:
            g = body.add_geom(**self._geom_kwargs(collision_shape))
            if float(mass) > 0:
                g.mass = float(mass)
            g.rgba = [0, 0, 0, 0] if visual_shape is not None else [0.6, 0.6, 0.6, 1]
        if visual_shape is not None:
            g = body.add_geom(**self._geom_kwargs(visual_shape), contype=0, conaffinity=0,
                              group=2, mass=0)
            rgba = visual_shape.get("rgbaColor")
            if rgba is not None:
                g.rgba = [float(v) for v in rgba]
        if collision_shape is None and visual_shape is None:
            body.add_site(name=f"b{h}/site")
        self._bodies[h] = _Body(h, f"b{h}/", name, "shape")
        self._dirty = True
        return h

    def create_fixed_constraint(self, parent_body, parent_link, child_body, child_link,
                                parent_frame_position, child_frame_position,
                                child_frame_orientation_q=None):
        raise NotImplementedError("MuJoCoAdapter: fixed constraints are not supported "
                                  "(only the franka robot is supported on --sim mujoco)")

    # ------------------------------------------------------------------ joints & links
    def _joint_table(self, body):
        """Genesis-style table: one entry per joint, plus one JOINT_FIXED entry per jointless
        non-root link and per site (so links and sites resolve by name)."""
        m, _ = self._ensure()
        entry = self._b(body)
        prefix = entry.prefix
        bodies = self._subtree_body_ids(body)
        root_id = self._body_id(entry.root)
        table = []
        for b in bodies:
            bname = m.body(b).name
            if b != root_id:
                jadr, jnum = m.body_jntadr[b], m.body_jntnum[b]
                if jnum == 0:
                    table.append(JointInfo(index=f"b:{bname}", name=_strip(bname, prefix) + "_fixed",
                                           joint_type=JOINT_FIXED, lower_limit=0.0, upper_limit=0.0,
                                           child_link_name=_strip(bname, prefix)))
                for j in range(jadr, jadr + jnum):
                    jt = m.jnt_type[j]
                    if jt == mujoco.mjtJoint.mjJNT_HINGE:
                        kind = JOINT_REVOLUTE
                    elif jt == mujoco.mjtJoint.mjJNT_SLIDE:
                        kind = JOINT_PRISMATIC
                    else:
                        kind = JOINT_OTHER
                    lo, hi = (float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1])) if m.jnt_limited[j] else (0.0, -1.0)
                    table.append(JointInfo(index=f"j:{m.joint(j).name}", name=_strip(m.joint(j).name, prefix),
                                           joint_type=kind, lower_limit=lo, upper_limit=hi,
                                           child_link_name=_strip(bname, prefix)))
        body_set = set(bodies)
        for s in range(m.nsite):
            if m.site_bodyid[s] in body_set and m.site(s).name:
                sname = m.site(s).name
                table.append(JointInfo(index=f"s:{sname}", name=_strip(sname, prefix) + "_site",
                                       joint_type=JOINT_FIXED, lower_limit=0.0, upper_limit=0.0,
                                       child_link_name=_strip(sname, prefix)))
        return table

    def num_joints(self, body):
        return len(self._joint_table(body))

    def get_joint_info(self, body, joint):
        table = self._joint_table(body)
        if isinstance(joint, str):
            for info in table:
                if info.index == joint:
                    return info
            raise KeyError(f"MuJoCoAdapter: unknown joint {joint!r}")
        return table[int(joint)]

    def get_movable_joints(self, body):
        return [i for i in self._joint_table(body) if i.is_movable]

    def get_joint_index_by_name(self, body, name):
        for info in self._joint_table(body):
            if info.name == name and info.index.startswith("j:"):
                return info.index
        return None

    def get_link_index_by_name(self, body, name):
        m, _ = self._ensure()
        entry = self._b(body)
        full = entry.prefix + name
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, full) >= 0:
            return f"s:{full}"
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, full) >= 0:
            return f"b:{full}"
        return None

    def get_joint_child_link(self, body, joint):
        jid = self._resolve_joint(body, joint)
        return f"b:{self.model.body(self.model.jnt_bodyid[jid]).name}"

    def list_joint_names(self, body):
        return {i.name: i.index for i in self._joint_table(body) if i.index.startswith("j:")}

    def list_link_names(self, body):
        return {i.child_link_name: (i.index if not i.index.startswith("j:") else
                                    f"b:{self._b(body).prefix}{i.child_link_name}")
                for i in self._joint_table(body)}

    def get_joint_state(self, body, joint):
        m, d = self._ensure()
        jid = self._resolve_joint(body, joint)
        dof = m.jnt_dofadr[jid]
        return JointState(position=float(d.qpos[m.jnt_qposadr[jid]]),
                          velocity=float(d.qvel[dof]),
                          applied_torque=float(d.qfrc_actuator[dof]))

    def get_joint_positions_velocities(self, body, joints):
        m, d = self._ensure()
        ids = [self._resolve_joint(body, j) for j in joints]
        return ([float(d.qpos[m.jnt_qposadr[j]]) for j in ids],
                [float(d.qvel[m.jnt_dofadr[j]]) for j in ids])

    def reset_joint_state(self, body, joint, position):
        m, d = self._ensure()
        if getattr(self, "_last_ik", None) is not None and self._last_ik[1][0] == body:
            self._last_ik = None
        jid = self._resolve_joint(body, joint)
        d.qpos[m.jnt_qposadr[jid]] = float(position)
        d.qvel[m.jnt_dofadr[jid]] = 0.0
        aid = self._actuator_id(m.joint(jid).name)
        if aid is not None:
            self._position_mode(m.joint(jid).name)
            d.ctrl[aid] = float(position)
        mujoco.mj_forward(m, d)

    def get_link_pose(self, body, link):
        _, d = self._ensure()
        kind, lid = self._link_ref(body, link)
        if lid < 0:
            raise KeyError(f"MuJoCoAdapter: link {link!r} not found")
        if kind == "site":
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.site_xmat[lid])
            return [float(v) for v in d.site_xpos[lid]], _xyzw(q)
        return [float(v) for v in d.xpos[lid]], _xyzw(d.xquat[lid])

    # --- actuation ---------------------------------------------------------
    def _actuator_id(self, joint_full):
        name = self._actuators.get(joint_full)
        if name is None or self.model is None:
            return None
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        return aid if aid >= 0 else None

    def _add_position_actuator(self, joint_full, kp, kv, force):
        name = f"{joint_full}__pos"
        act = self.spec.add_actuator(name=name, target=joint_full,
                                     trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=float(kp), kv=float(kv))
        act.ctrllimited = False
        if force is not None:
            act.forcelimited = True
            act.forcerange = [-float(force), float(force)]
        self._actuators[joint_full] = name
        self._dirty = True

    def _ensure_actuator(self, joint_full):
        if joint_full in self._actuators:
            return
        if ("noact", joint_full) not in self._warned:
            self._warned.add(("noact", joint_full))
            _log(f"joint '{joint_full}' has no actuator; adding a default position servo "
                 f"(kp={_DEFAULT_KP}, kv={_DEFAULT_KV})")
        _m, d = self._ensure()
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_full)
        current = float(d.qpos[self.model.jnt_qposadr[jid]])
        self._add_position_actuator(joint_full, _DEFAULT_KP, _DEFAULT_KV, None)
        m, d = self._ensure()
        d.ctrl[self._actuator_id(joint_full)] = current

    def configure_motor_gains(self, body, joints, kp=None, kv=None, force_range=None):
        """One position servo per joint (gains from the robot profile) + gravity
        compensation of the arm's links (the real Franka controller compensates gravity)."""
        m, d = self._ensure()
        n = len(joints)
        kp = list(kp) if kp else [2000.0] * n
        kv = list(kv) if kv else [200.0] * n
        fr = list(force_range) if force_range else [None] * n
        current = {}
        for i, j in enumerate(joints):
            jid = self._resolve_joint(body, j)
            full = m.joint(jid).name
            current[full] = float(d.qpos[m.jnt_qposadr[jid]])
            if full in self._actuators:
                continue
            self._add_position_actuator(full, kp[i], kv[i], fr[i])
        for b in self._subtree_body_ids(body):
            sb = self.spec.body(self.model.body(b).name)
            if sb is not None:
                sb.gravcomp = 1.0
        self._dirty = True
        m, d = self._ensure()
        for full, q in current.items():
            d.ctrl[self._actuator_id(full)] = q
        _log(f"motor gains: {len(current)} position servos on body {body} (+ gravity compensation)")

    def set_joint_position(self, body, joint, target, force=None, position_gain=None):
        jid = self._resolve_joint(body, joint)
        full = self.model.joint(jid).name
        self._ensure_actuator(full)
        self._position_mode(full)
        self.data.ctrl[self._actuator_id(full)] = float(target)

    # --- torque control (touch skills; libfranka-style torque interface) --------
    def supports_torque_control(self):
        return True

    def _dofs(self, body, joints):
        m, _ = self._ensure()
        return [int(m.jnt_dofadr[self._resolve_joint(body, j)]) for j in joints]

    def get_link_jacobian(self, body, link, joints, local_point=None):
        m, d = self._ensure()
        kind, lid = self._link_ref(body, link)
        if lid < 0:
            raise KeyError(f"MuJoCoAdapter: link {link!r} not found")
        if kind == "site":
            pos, R, bid = d.site_xpos[lid], d.site_xmat[lid].reshape(3, 3), int(m.site_bodyid[lid])
        else:
            pos, R, bid = d.xpos[lid], d.xmat[lid].reshape(3, 3), int(lid)
        point = np.array(pos, dtype=float)
        if local_point is not None:
            point = point + R @ np.asarray(local_point, dtype=float).reshape(3)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, jacr, point, bid)
        return np.vstack([jacp, jacr])[:, self._dofs(body, joints)]

    def get_gravity_torques(self, body, joints):
        """Gravity torque the controller must still supply at the current q (zero velocity).

        The arm's links are gravity-compensated by the simulator (``configure_motor_gains``),
        like the Franka controller that removes gravity before a user torque command, so this
        is only the uncompensated remainder (~0 for the robot itself).
        """
        m, d = self._ensure()
        s = getattr(self, "_gravity_data", None)
        if s is None or s[0] is not m:
            s = self._gravity_data = (m, mujoco.MjData(m))
        sd = s[1]
        sd.qpos[:] = d.qpos
        sd.qvel[:] = 0.0
        mujoco.mj_forward(m, sd)
        return np.asarray(sd.qfrc_bias - sd.qfrc_gravcomp, dtype=float)[self._dofs(body, joints)]

    def set_joint_torques(self, body, joints, torques):
        """Command joint torques (forces for prismatic joints) through each joint's actuator,
        switched to a pure motor (gain 1, no bias). The actuator force limit still applies.
        A later position command (``set_joint_position``) restores the servo."""
        for j, tau in zip(joints, torques):
            jid = self._resolve_joint(body, j)
            full = self.model.joint(jid).name
            self._ensure_actuator(full)
            m, d = self._ensure()
            aid = self._actuator_id(full)
            if full not in self._torque_mode:
                self._torque_mode[full] = (float(m.actuator_gainprm[aid, 0]),
                                           np.array(m.actuator_biasprm[aid, :3], dtype=float))
                m.actuator_gainprm[aid, 0] = 1.0
                m.actuator_biasprm[aid, :3] = 0.0
            d.ctrl[aid] = float(tau)

    def _position_mode(self, full):
        saved = self._torque_mode.pop(full, None)
        aid = self._actuator_id(full)
        if saved is None or aid is None:
            return
        self.model.actuator_gainprm[aid, 0] = saved[0]
        self.model.actuator_biasprm[aid, :3] = saved[1]

    def set_joint_positions(self, body, joints, targets, forces=None, position_gains=None):
        for j, t in zip(joints, targets):
            self.set_joint_position(body, j, t)

    def set_joint_velocity(self, body, joint, target_velocity, force=None):
        if float(target_velocity) == 0.0 and force is not None:
            self.set_joint_friction(body, joint, float(force))
            return
        raise NotImplementedError("MuJoCoAdapter: velocity control is not supported")

    def set_joint_friction(self, body, joint, torque):
        jid = self._resolve_joint(body, joint)
        full = self.model.joint(jid).name
        val = float(torque)

        def patch(m):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, full)
            if j >= 0:
                m.dof_frictionloss[m.jnt_dofadr[j]] = val

        self._patch(patch)

    def set_joint_armature(self, body, joint, armature):
        jid = self._resolve_joint(body, joint)
        full = self.model.joint(jid).name
        val = float(armature)

        def patch(m):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, full)
            if j >= 0:
                m.dof_armature[m.jnt_dofadr[j]] = val

        self._patch(patch)

    # --- IK -------------------------------------------------------------------
    def inverse_kinematics(self, body, link, position, orientation_q=None,
                           lower_limits=None, upper_limits=None, joint_ranges=None,
                           rest_poses=None, max_iterations=500):
        """Damped least squares on a scratch MjData; ``self.data`` is never touched.

        Solves only the joints on the kinematic chain of ``link`` (arm), returns one target
        per movable joint of ``body`` in ``get_movable_joints`` order (others = current).
        """
        m, d = self._ensure()
        movable = self.get_movable_joints(body)
        kind, lid = self._link_ref(body, link)
        link_body = lid if kind == "body" else m.site_bodyid[lid]
        ancestors = set()
        a = link_body
        while a > 0:
            ancestors.add(a)
            a = m.body_parentid[a]
        ids = [self._joint_id(i.index) for i in movable]
        chain = [k for k, j in enumerate(ids) if m.jnt_bodyid[j] in ancestors]
        qadr = np.array([m.jnt_qposadr[ids[k]] for k in chain])
        dadr = np.array([m.jnt_dofadr[ids[k]] for k in chain])
        lo = np.array([m.jnt_range[ids[k], 0] if m.jnt_limited[ids[k]] else -np.inf for k in chain])
        hi = np.array([m.jnt_range[ids[k], 1] if m.jnt_limited[ids[k]] else np.inf for k in chain])
        rest = None
        if rest_poses is not None and len(rest_poses) == len(movable):
            rest = np.array([float(rest_poses[k]) for k in chain])

        out = [float(d.qpos[m.jnt_qposadr[j]]) for j in ids]
        if not chain:
            return out
        # Robot.move issues this same target at each control tick. Preserve the chosen
        # IK branch while the arm tracks it, even while passing through a singularity.
        upstream = tuple(float(d.qpos[m.jnt_qposadr[j]]) for j in range(m.njnt)
                         if m.jnt_bodyid[j] in ancestors and j not in ids)
        key = (body, link, tuple(position), None if orientation_q is None else tuple(orientation_q),
               None if rest is None else tuple(rest), upstream, max_iterations)
        last = getattr(self, "_last_ik", None)
        current = d.qpos[qadr].copy()
        if last is not None and last[0] is m and last[1] == key:
            # Continue a limited joint move only after the servos get close to the
            # last command. Do not re-solve a stationary, infeasible pose every tick.
            if not last[4] or np.max(np.abs(current - last[2])) > 0.025:
                for k, q in zip(chain, last[2]):
                    out[k] = float(q)
                return out

        if last is None or last[0] is not m:
            self._ik_scratch = mujoco.MjData(m)
        s = self._ik_scratch
        s.qpos[:] = d.qpos
        target_p = np.asarray(position, dtype=float)
        target_R = None if orientation_q is None else np.asarray(transforms.rotation_matrix(orientation_q))
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        lam2 = 1e-4

        same_chain = last is not None and last[0] is m and last[1][:2] == key[:2] and last[1][5] == upstream
        previous_orn = last[1][3] if same_chain else None
        nearby = (
            same_chain
            and np.linalg.norm(target_p - last[1][2]) <= 0.05
            and ((orientation_q is None and previous_orn is None)
                 or (orientation_q is not None and previous_orn is not None
                     and abs(np.dot(orientation_q, previous_orn)) >= math.cos(0.1)))
        )
        reference = np.clip(last[2] if nearby else current, lo, hi)
        # A small Cartesian change should stay on the same joint branch. A new,
        # distant request may need more joint travel, but not for a poor solution.
        local_radius = 0.2 if nearby else 0.8
        local_lo = np.maximum(lo, reference - local_radius)
        local_hi = np.minimum(hi, reference + local_radius)

        def accurate(candidate):
            return candidate[1] < 0.005 and candidate[2] < 0.05

        def solve(seed, lower, upper):
            s.qpos[qadr] = np.clip(seed, lower, upper)
            best = (np.inf, np.inf, np.inf, s.qpos[qadr].copy())
            best_valid = None
            stagnant = 0
            limit = max(0, int(max_iterations))
            for iteration in range(limit + 1):
                mujoco.mj_kinematics(m, s)
                mujoco.mj_comPos(m, s)
                if kind == "site":
                    cur_p, cur_R = s.site_xpos[lid], s.site_xmat[lid].reshape(3, 3)
                    mujoco.mj_jacSite(m, s, jacp, jacr, lid)
                else:
                    cur_p, cur_R = s.xpos[lid], s.xmat[lid].reshape(3, 3)
                    mujoco.mj_jacBody(m, s, jacp, jacr, lid)
                ep = target_p - cur_p
                if target_R is not None:
                    er = np.asarray(transforms.log_so3(target_R @ cur_R.T))
                    err = np.concatenate([ep, er])
                    J = np.vstack([jacp[:, dadr], jacr[:, dadr]])
                    re = float(np.linalg.norm(er))
                else:
                    err = ep
                    J = jacp[:, dadr]
                    re = 0.0
                pe = float(np.linalg.norm(ep))
                score = pe + 0.1 * re
                stagnant = 0 if score < best[0] - 1e-6 else stagnant + 1
                if score < best[0]:
                    best = (score, pe, re, s.qpos[qadr].copy())
                if accurate((score, pe, re)) and (best_valid is None or score < best_valid[0]):
                    best_valid = (score, pe, re, s.qpos[qadr].copy())
                if (pe < 1e-4 and re < 1e-3) or iteration >= limit or stagnant >= 16:
                    break
                JJt = J @ J.T + lam2 * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(JJt, err)
                if rest is not None:
                    J_pinv = J.T @ np.linalg.inv(JJt)
                    null = np.eye(len(chain)) - J_pinv @ J
                    dq += null @ (0.05 * (rest - s.qpos[qadr]))
                step = np.max(np.abs(dq))
                if step > 0.2:
                    dq *= 0.2 / step
                s.qpos[qadr] = np.clip(s.qpos[qadr] + dq, lower, upper)
            return best if best_valid is None else best_valid

        def joint_jump(candidate):
            return float(np.max(np.abs(candidate[3] - reference)))

        selected = solve(current, local_lo, local_hi)
        if not accurate(selected):
            rng = np.random.default_rng(0)
            candidates = [selected, solve(reference, local_lo, local_hi)]
            for scale in (0.25, 0.75):
                seed = reference + rng.normal(0, scale * local_radius, size=len(chain))
                candidates.append(solve(seed, local_lo, local_hi))
            valid = [candidate for candidate in candidates if accurate(candidate)]
            if not valid and not nearby:
                # Never drive an inaccurate global result through the scene.
                seeds = [reference]
                if rest is not None:
                    seeds.append(rest)
                global_rng = np.random.default_rng(0)
                flo, fhi = np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)
                seeds.extend(global_rng.uniform(flo, fhi) for _ in range(6))
                valid = [candidate for seed in seeds if accurate(candidate := solve(seed, lo, hi))]
            selected = (min(valid, key=joint_jump) if valid
                        else min(candidates, key=lambda candidate: candidate[0]))

        _, pe, re, best_q = selected
        degraded = not accurate(selected)
        jump = joint_jump(selected)
        if degraded and (not same_chain or not last[3]):
            _log(f"IK degraded: position error={pe * 100:.1f} cm, rotation error={re:.2f} rad, "
                 f"max joint target change={jump:.2f} rad; using local solution")
        self._last_ik = (m, key, best_q, degraded, degraded and jump >= local_radius - 1e-6)
        for k, q in zip(chain, best_q):
            out[k] = float(q)
        return out

    # ------------------------------------------------------------------ transforms
    def quat_from_euler(self, euler):
        return transforms.quat_from_euler(euler)

    def euler_from_quat(self, quat_xyzw):
        return transforms.euler_from_quat(quat_xyzw)

    def matrix_from_quat(self, quat_xyzw):
        return transforms.matrix_from_quat(quat_xyzw)

    def quat_from_axis_angle(self, axis, angle):
        return transforms.quat_from_axis_angle(axis, angle)

    # ------------------------------------------------------------------ cameras
    def compute_projection_matrix(self, fov, aspect, near, far):
        return gl_projection_matrix(fov, aspect, near, far)

    def compute_view_matrix(self, eye, target, up):
        return gl_view_matrix(eye, target, up)

    def compute_view_matrix_from_yaw_pitch_roll(self, target, distance, yaw_deg, pitch_deg,
                                                roll_deg=0.0, up_axis_index=2):
        eye, _ = spherical_camera_pose(target, distance, yaw_deg, pitch_deg)
        return self.compute_view_matrix(eye, target, [0.0, 0.0, 1.0])

    def reserve_camera(self, width, height, fov=None, near=None, far=None):
        if max(int(width), int(height)) > _MAX_OFFSCREEN:
            raise ValueError(f"MuJoCoAdapter: render size {width}x{height} exceeds {_MAX_OFFSCREEN}")

    def _renderer(self, width, height):
        if self._renderer_model is not self.model:
            for r in self._renderers.values():
                try:
                    r.close()
                except Exception:
                    pass
            self._renderers = {}
            self._renderer_model = self.model
        key = (int(width), int(height))
        r = self._renderers.get(key)
        if r is None:
            r = mujoco.Renderer(self.model, height=key[1], width=key[0], max_geom=20000)
            self._renderers[key] = r
            _log(f"renderer created {key[0]}x{key[1]}")
        return r

    @staticmethod
    def _decompose_projection(projection_matrix):
        mtx = np.asarray(projection_matrix, dtype=np.float64).reshape(4, 4, order="F")
        f = float(mtx[1, 1])
        fovy = 2.0 * math.degrees(math.atan(1.0 / f))
        aspect = f / float(mtx[0, 0])
        c, dd = float(mtx[2, 2]), float(mtx[2, 3])
        near = dd / (c - 1.0)
        far = dd / (c + 1.0)
        return fovy, aspect, near, far

    def render_camera(self, width, height, view_matrix, projection_matrix):
        m, d = self._ensure()
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, _CAMERA_NAME)
        view = np.asarray(view_matrix, dtype=np.float64).reshape(4, 4, order="F")
        cam_to_world = np.linalg.inv(view)
        # MuJoCo cameras look along -Z with +Y up, exactly the OpenGL eye frame.
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, cam_to_world[:3, :3].flatten())
        m.cam_pos[cid] = cam_to_world[:3, 3]
        m.cam_quat[cid] = q
        fovy, aspect, near, far = self._decompose_projection(projection_matrix)
        m.cam_fovy[cid] = fovy
        if abs(aspect - float(width) / float(height)) > 1e-3 and "aspect" not in self._warned:
            self._warned.add("aspect")
            _log(f"WARNING: projection aspect {aspect:.4f} != image aspect {width / height:.4f}; "
                 f"MuJoCo renders with the image aspect")
        extent = float(m.stat.extent) or 1.0
        m.vis.map.znear = near / extent
        m.vis.map.zfar = far / extent
        mujoco.mj_camlight(m, d)

        r = self._renderer(width, height)
        r.update_scene(d, camera=cid)
        self._inject_markers(r.scene)
        rgb = np.array(r.render(), dtype=np.uint8, copy=True)
        r.enable_depth_rendering()
        r.update_scene(d, camera=cid)
        depth = np.array(r.render(), dtype=np.float32, copy=True)
        r.disable_depth_rendering()
        return CameraFrame(width=int(width), height=int(height), rgb=rgb, depth=depth, segmentation=None)

    # ------------------------------------------------------------------ viewer & markers
    def get_viewer_camera(self):
        return {"available": False, "tuple_len": None}

    def _add_marker(self, kind, **params):
        h = self._next_marker
        self._next_marker += 1
        life = float(params.pop("life_time", 0.0) or 0.0)
        expires = (self.data.time + life) if (life > 0 and self.data is not None) else None
        self._markers[h] = (kind, params, expires)
        return h

    def _inject_markers(self, scn):
        now = self.data.time
        for h in [h for h, (_k, _p, exp) in self._markers.items() if exp is not None and exp < now]:
            self._markers.pop(h, None)
        eye = np.eye(3).flatten()
        for kind, p, _exp in self._markers.values():
            items = p["points"] if kind == "points" else [None]
            for i, item in enumerate(items):
                if scn.ngeom >= scn.maxgeom:
                    return
                g = scn.geoms[scn.ngeom]
                if kind == "sphere" or kind == "points":
                    pos = np.asarray(item if kind == "points" else p["position"], dtype=float)
                    rgba = np.asarray((p["colors"][i] if kind == "points" else p["color"]), dtype=np.float32)
                    if rgba.shape[0] == 3:
                        rgba = np.append(rgba, 1.0).astype(np.float32)
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([p["radius"], 0, 0]),
                                        pos, eye, rgba)
                else:
                    rgba = np.asarray(p["color"], dtype=np.float32)
                    if rgba.shape[0] == 3:
                        rgba = np.append(rgba, 1.0).astype(np.float32)
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye, rgba)
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(p["radius"]),
                                         np.asarray(p["start"], dtype=float), np.asarray(p["end"], dtype=float))
                g.category = mujoco.mjtCatBit.mjCAT_DECOR
                scn.ngeom += 1

    def draw_debug_line(self, start, end, color, line_width=1.0, life_time=0.0):
        return self._add_marker("cylinder", start=list(start), end=list(end), color=list(color),
                                radius=0.002 * max(1.0, float(line_width)) / 2.0, life_time=life_time)

    def draw_debug_points(self, points, colors, point_size=5.0, life_time=0.0):
        pts = [list(p) for p in points]
        cols = [list(c) for c in colors] if colors else [[1, 0, 0]] * len(pts)
        if len(cols) == 1 and len(pts) > 1:
            cols = cols * len(pts)
        return self._add_marker("points", points=pts, colors=cols,
                                radius=0.001 * float(point_size), life_time=life_time)

    def draw_marker_sphere(self, position, radius, color):
        return self._add_marker("sphere", position=list(position), radius=float(radius), color=list(color))

    def draw_marker_cylinder(self, start, end, radius, color):
        return self._add_marker("cylinder", start=list(start), end=list(end), radius=float(radius),
                                color=list(color))

    def remove_marker(self, handle):
        self._markers.pop(handle, None)

    def clear_debug_markers(self):
        self._markers.clear()
