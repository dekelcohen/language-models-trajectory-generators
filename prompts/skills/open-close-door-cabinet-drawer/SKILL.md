---
name: open-close-door-cabinet-drawer
scope: subtask
description: >
  Open/Close a hinged or sliding door (inc house-door, cabinet, drawer ...) 

license: MIT
metadata:
  category: manipulation
  tags: [door, cabinet, drawer, handle, lever, hinge, articulated]
---

# Opening doors, cabinets and drawers

For manual grasps where the handle can rotate or slip in the jaws, use `verify-precision-grasp`:
observe the handle cross-section, check the measured closure, then verify vision follows a short
guarded pull. This does not replace the door controller or infer hinge geometry.

Articulated openings fail for two different reasons: a **bad grasp on the handle** (the arm
never really holds it) or a **bad opening direction** (it holds the handle and pulls the
wrong way). Everything below is organised so you can tell those apart.

## 1. Locate and classify the opening (do this first)

From the SCENE ANALYSIS, the affordance points (prefer the top-ranked point) and
`detect_object` on the handle/door part:

- **Handle type**
  - *hinged lever* - a bar that rotates downward to unlatch (room doors, some fridges).
  - *fixed bar / D-handle* - rigid, nothing to press; grasp and pull. Note whether it is
    mounted **horizontally** (grasp top-down as usual) or **vertically** (`Height` much
    larger than its footprint) - a vertical bar needs the side approach in section 2b.
  - *knob* - round, small; grasp across it.
  - *recessed lip / edge* - no handle; hook the gripper on the lip.
- **Mechanism**
  - *hinged* - the panel swings about a vertical (or horizontal, e.g. a microwave) hinge.
  - *sliding* - the panel translates sideways in a track (to the left or right)
  - *drawer* - the panel translates straight toward you.
- **Geometry** - from the printed `detect_object` output for the handle, keep its position,
  `angle_long` (orientation along its longer side) and `angle_short` (along its shorter side).
  Note which edge of the door the handle sits near: the hinge is on the **opposite** edge.
  Frames have a post on BOTH edges: a "hinge" detection within ~0.3 m of the handle is the
  latch-side jamb, not the hinge (task-text claims about the hinge side may be wrong too).
- **Hinged door with a LEVER (a room / passage door): call `r = open_door(handle_xyz)` first** (any point on the handle, the
  arm out of view, occluders cleared). It does the measuring, grasping, pulling/pushing and the
  depth angle check below in one deterministic call. With touch available (`open_with_touch` listed)
  its pull is the compliant touch pull (force-limited, the hinge steers the hand, no hinge guess);
  otherwise it probes the hinge and runs `guarded_pull`. Print `r`.
  `"opened"` -> done; `"partly_open"` / `"grasp_failed"` -> call it again once; `"no_door_face"` ->
  something still hides the door. Only script the steps below yourself if it is not available.
  NOT for cabinets with a fixed bar / knob, sliding panels or drawers, and not when you are unsure
  whether the panel swings or slides: `open_door` assumes a lever and a swing (on a sliding cabinet it
  returned `grasp_failed` 3x and its "0 deg" swing reading later misled the reviewer).
- **Mechanism unknown (swing or slide?)**: let the panel tell you. Grasp the handle, then make a
  short guarded test motion (~3-4 cm) under `guard_motion(on_trip="return")`, first along the
  mechanism the task text / scene suggests ("slide ... to the right" = a slide; a track, overlapping
  panels or a gap between panels = a slide); if the hand stalls / the handle slips while holding,
  try the other one (straight out along the face normal vs. sideways along the face). Then open
  fully along the direction that moved.
- **Measure the door, don't guess it** (hinged doors): with the arm out of view and occluders
  cleared, `p = estimate_door_plane(handle_xyz)` (any point on the handle; it finds the rose - where
  the handle meets the door - in depth). It fits the door face in head depth and returns
  `p["pull_dir"]` (the door normal toward the robot) and `p["hinge"]`, which beat box detections.
  `p["hinge"]` is only a HYPOTHESIS (the visible panel end far from the handle): where the axis really
  is differs between doors (frame gaps, hinge hardware), so never assume a gap or offset. Measure it
  by moving the door: after grasping the lever, `h = probe_door_hinge()` pulls straight out a little
  and finds where the swung panel meets the closed face in depth (works for either hinge side), then
  `guarded_pull(direction=p["pull_dir"], hinge=h["hinge"], start_deg=h["open_deg"])`.
  `None` = no door face visible (something still occludes it).
  `p["lever_grasp"]` (when not None) = `{"xyz", "rotation"}`: a top-down grasp at the lever's middle
  and centre line, fingers across the bar, measured from depth (~1.5 cm from the true middle).
  Use it as the grasp target (above it at +0.10 m, descend, close) instead of the box centre /
  the shifted-xy recipe below (door:hidden r7: hand-placed grasps closed on nothing 3 times).
  If the close still misses, lift, re-run `estimate_door_plane` with the arm out of view and
  try +-0.02 m along the bar.

Then follow exactly one of sections 2, 3 or 4, and check section 2b for the approach
direction.

## 2. Hinged door with a hinged lever handle (the long case)

Start from this procedure, verbatim:

> 1. Calc the pos to push down and pull level - in the middle of the door handle lever.
> 2. Safely approach from high above.
> 3. Rotate the end-effector so the fingers themselves are parallel to the lever's long axis,
>    i.e. the jaws close ACROSS the bar. `rotation` is the CLOSING direction and the fingers
>    are perpendicular to it, so this means **`rotation = handle angle_short`**.
> 4. Calculate a small horizontal offset along the lever's short-axis vector toward the door,
>    so that when the gripper moves down, 1 jaw slides into the gap between the lever and the
>    door itself.
> 5. Descend to the lever's MID-HEIGHT so the jaws straddle its thickness, close to grasp the
>    lever thickness, apply a small downward pressure to unlatch, and pull a large dist using
>    perpendicular vector math to fully open the door.

- **Grasp the bar's mid-height, not the point you were given** - an affordance point's `z` is the depth-camera hit on the TOP of the bar, so subtract ~half its thickness (or use the detected handle's centre `z`) for the jaws to straddle it.
- **Detect with the arm out of view**: if the arm may hide the handle (e.g. right after a previous subtask), first move it up and back toward the base, then `detect_object`. After `closed_on_nothing`, the position was wrong - clear the arm and detect again; never reuse it.
- **Grasp mid-bar**, half-way between the rose/spindle and the free tip: jaws near the rose hit its disc, at the tip they slip off on the pull. The handle detection's centre is pulled toward the rose, so shift ~0.05 m toward the tip. The rose sits near the door's latch EDGE; the tip points inward across the panel. Compute the sign, don't guess it - the tip points toward the door's FAR (hinge) edge:
  ```python
  axis = (math.cos(handle_angle_long), math.sin(handle_angle_long))
  d = (math.cos(door_angle_long), math.sin(door_angle_long))      # detect_object("door") - the panel, not a jamb
  door_width = max(door_w, door_l)                                  # the panel's long side
  edges = [(door_x + s * door_width / 2 * d[0], door_y + s * door_width / 2 * d[1]) for s in (1, -1)]
  far = max(edges, key=lambda e: math.hypot(e[0] - handle_x, e[1] - handle_y))
  tip_dir = axis if axis[0] * (far[0] - handle_x) + axis[1] * (far[1] - handle_y) > 0 else (-axis[0], -axis[1])
  ```
  Print `tip_dir` and the shifted grasp xy. Derive it from your own detect_object; a coordinate quoted in the task text is only a hint - discard it if it disagrees.
- **Keep the unlatch press small (~0.02-0.03 m).** If the lever resists, pull anyway - pressing deeper frees nothing and just levers the jaws off the bar. Run the press under `guard_motion(on_trip="return")`: a `jam` verdict there only means a stiff lever (not a failure); then restore `guard_motion("hold")` and pull.
- **Hold that z for the whole pull arc** - rising peels the jaws off. "That z" = the MEASURED hand z after the press (`m = execute_trajectory(press)`; `m["pose"][2]`, trajectory frame - NOT `m["eef_pos"]`, the fingertips 6 cm lower), never the commanded press target: a stalled press leaves the hand above it, and an arc planned from the target drives the hand down into the lever (fingers forced open, grip lost). Same after any stalled arc segment: re-plan the next one from `m["pose"]`.
- **Pull along the hinge arc and turn the wrist with the door**: at swept angle `a`, top-down `rotation += a`, side `approach_yaw += a` (same sign as the arc). A fixed wrist twists the lever out of the jaws after ~20 deg. The hinge is the far door edge the lever's free tip points toward; do not trust a hinge box detection; measure the hinge with `probe_door_hinge()` (or let `guarded_pull` fit it from a straight pull) - too far is safer than too near. **Open WIDE: >= 60 deg is required for a room / passage door** (a mobile robot must pass through; a door left at 10-30 deg is a failure; a cabinet door only needs to be clearly open) - plan the arc to ~75-80 deg. If the hand stops short (reach / IK stall, lever slipping out at a large angle) below 60 deg: release, move the hand around the panel's free (latch) edge, and push that edge further along the same arc (fingers closed, pushing the panel face from the inside, the hand following the arc about the hinge) until >= 60 deg.
- **Lever parallel to the door face, ~0.1 m out:** stay top-down - step 4's short-axis offset drops one jaw into the lever-door gap. This is NOT a 2b trigger; go to the side only on 2b trigger 3 (a top-down attempt on this lever already failed geometrically).
  If the `touch-guided-pull` skill is listed: grasp + press as above, then open with `open_with_touch()` instead of scripting the arc.
  Otherwise, for a top-down grasp, prefer `r = guarded_pull(direction=<pull normal>, hinge=[hx, hy])` over a hand-written arc: it holds the measured z, turns the wrist, mirrors the hinge after an early slip/jam (wrong side), re-grasps after a late slip and stops at the end stop. Check `r["outcome"]` in ("opened", "end_stop"); on a hinged door it pushes the rest of the way by itself after the pull stalls (outcomes "push_stalled": check the camera, often already wide open; "push_blocked": re-grasp the handle and call it again; "swung_shut": depth shows the panel fell back closed - grasp and pull again; "partly_open": depth shows < 55 deg; `r["vision_deg"]` is the depth-measured door angle) - do not hand-write the push; for a hand-written arc, at least call `guard_motion(on_trip="return")` and react to `motion["guard"]`.

- **Pull vs push** - pull is the common case. Push only when the door face (not its edge) is
  toward the robot and nothing affords pulling. Decide from: which side the hinge/frame is on,
  which side of the door the handle is on, and which face of the door you can see.

## 2b. Vertical handles: side approach (orthogonal to sections 2-4)

Sections 2-4 decide *what* motion opens the thing. This section decides *from which
direction the gripper arrives*, and it applies on top of whichever of those you picked.

**The default is top-down and you must keep it.** Build every pose as
`[x, y, z, rotation]` exactly as you always have. A top-down gripper works for levers,
D-handles mounted horizontally, knobs, drawer lips and every tabletop grasp.

**Switch to a side approach only if at least one trigger below is true**, and when you do,
`print` one line naming the trigger before you generate any trajectory:

1. **Vertical bar.** The handle part's printed `Height` is more than ~1.5x its larger
   footprint dimension (`Width` / `Length`). A top-down gripper would have to close on the
   bar's small end cap, which is not a grasp.
2. **No top access.** The part's top face is blocked or unreachable from above (shelf,
   overhang, the panel above it).
3. **Proven infeasible.** A previous top-down attempt on this exact part failed for a
   geometric reason (gripper closed on air, or could not descend).

If none of these hold, stay top-down. Do not switch because a side approach "seems more
natural" - the extra freedom costs you reachability and is the usual source of failed IK.

### The helper

```python
side_grasp_pose(x, y, z, rotation, approach_yaw) -> pose
```

- `approach_yaw` - azimuth in radians of the horizontal direction the gripper **points
  toward the target**: `math.atan2(handle_y - ee_y, handle_x - ee_x)`. For a door, this is
  the inward normal of the door face; prefer the door normal when you have detected the
  door panel, since it keeps the wrist square to the panel.
- `rotation` - roll about that approach axis. **`0` closes the fingers horizontally, which
  is what a vertical bar needs.** Use `math.pi / 2` only for a *horizontal* bar that you
  are forced to reach from the side.

Never write orientation angles by hand. The pose this returns is **longer than 4** - that is
deliberate, and it overrides the "each pose should be of length 4" rule in the main prompt
for these poses only. `generate_linear_trajectory` and `execute_trajectory` accept either
length. You may chain a top-down hover straight into a side pose - the orientation is
interpolated for you - but do that **away from the door**, never while the fingers are near
the panel.

### Procedure for a vertical bar handle

> 1. Stand off: hover at the handle's height but backed off ~0.20 m along `-approach_yaw`
>    (away from the door), already in the side orientation. This is where the wrist rotates,
>    in free space.
> 2. Advance horizontally along `+approach_yaw` until the open fingers straddle the bar.
>    Straight line, no vertical component.
> 3. `close_gripper()`.
> 4. Perform the section 2 / 3 / 4 motion (arc about the hinge, slide along the track, or
>    straight pull), keeping the same side orientation throughout.
> 5. `open_gripper()`, then retreat backwards along `-approach_yaw` before doing anything else.

Check the bar's thickness (its smaller footprint dimension) is < 0.08 before committing.

### Worked example - vertical bar handle on a hinged cabinet door

Given `detect_object("cabinet door handle")` printed Position `[0.35, 0.62, 0.95]`,
Width `0.03`, Length `0.04`, Height `0.24`, and `detect_object("cabinet door")` printed
Position `[0.10, 0.70, 0.95]`, Width `0.60`, Length `0.03`:

```python
import math

handle_pos = [0.35, 0.62, 0.95]
handle_w, handle_l, handle_h = 0.03, 0.04, 0.24       # detect_object("cabinet door handle")
door_center = [0.10, 0.70, 0.95]
door_w, door_l = 0.60, 0.03                            # detect_object("cabinet door")

# Trigger 1: height 0.240 > 1.5 * max(0.030, 0.040) -> vertical bar, top-down not feasible.
print(f"Side approach: trigger 1 - vertical bar (height {handle_h:.3f} vs footprint "
      f"{handle_w:.3f} x {handle_l:.3f}).")
assert min(handle_w, handle_l) < 0.08, "Bar too thick for the gripper"

# The gripper must travel along the panel's FACE NORMAL, never along the panel.
# The normal is the panel's thin horizontal axis (here Length 0.03 << Width 0.60 -> the y
# axis), and it points from the handle toward the panel centre (handle y=0.62, panel
# y=0.70 -> the gripper travels in +y).
if door_l < door_w:
    normal = [0.0, math.copysign(1.0, door_center[1] - handle_pos[1])]
else:
    normal = [math.copysign(1.0, door_center[0] - handle_pos[0]), 0.0]
approach_yaw = math.atan2(normal[1], normal[0])        # = +pi/2 for this panel

# rotation=0 -> fingers close horizontally, across the vertical bar.
grasp = side_grasp_pose(handle_pos[0], handle_pos[1], handle_pos[2], 0.0, approach_yaw)

standoff = 0.20
standoff_pose = side_grasp_pose(handle_pos[0] - standoff * normal[0],
                                handle_pos[1] - standoff * normal[1],
                                handle_pos[2], 0.0, approach_yaw)

open_gripper()

# T1: get to the stand-off pose, rotating into the side orientation in free space.
current_pose = [0.00, 0.60, 0.55, 0.0]                 # the EE position from ENVIRONMENT SET-UP, top-down
t1 = generate_linear_trajectory("T1: rotate to side approach, backed off from the door",
                                current_pose, standoff_pose, 20)
execute_trajectory(t1)

# T2: advance along the face normal onto the bar. No vertical component.
t2 = generate_linear_trajectory("T2: advance onto the vertical handle", standoff_pose, grasp, 10)
execute_trajectory(t2)

close_gripper()
```

The opening motion (T3 onward) is then whichever of sections 2 / 3 / 4 applies, with every
waypoint built by `side_grasp_pose(..., 0.0, approach_yaw)` so the wrist keeps its
orientation while the hand follows the hinge arc or the slide axis.

## 3. Sliding cabinet or sliding door (short - do NOT use the lever procedure)

No lever, no unlatching, no arc.

- Grasp / Touch the handle, bar or recessed lip; 
- Pull **laterally along the slide axis**, in a straight line, parallel to the door face.
- **The direction is left or right depending on where the handle sits on the door.** The panel
  travels toward its free side: a handle near one edge means the panel slides away from that
  edge's stop and toward the open track. Confirm with the visible track/frame and the gap
  between panels, e.g. "open the right cabinet by sliding it from left to right".
- Travel the full visible track length; stop before the end stop.

## 4. Drawer (short)

- Grasp the handle/lip, then pull **straight along the drawer face normal**, i.e. directly away
  from the cabinet face, with no rotation and no arc.
- Keep the pull axis perpendicular to the drawer front; a skewed pull jams the slides.

## 5. Failure triage: is the direction wrong, or the pose?

Before changing anything on a retry, decide which of the two failures happened. Change the
**opening DIRECTION only when all three hold**:

1. The grasp was stable - the gripper closed on the handle and still held it at the end of the
   motion (it did not slip off, and it did not close on air).
2. The door/drawer did **not** move at all.
3. The executed pull/push trajectory was geometrically sensible for the mechanism (correct
   plane, sane length, no collision that stopped it early).

Otherwise treat it as a **miscalculation and fix the current direction** instead - re-check, in
this order: handle position, the `rotation` used, whether the handle is a
vertical bar that needs the section 2b side approach, the short-axis offset into the
lever/door gap, the descent depth, the unlatch pressure, phase separation of the approach,
hinge position, arc radius, and travel distance.

Write the subtask's success criteria so the reviewer can tell these apart, e.g. for a room door
"Success = the door is WIDE open (swung >= ~60 deg, wide enough for a mobile robot to pass; a small
gap is not enough)", for a cabinet / drawer "Success = it is clearly open (moved well from its closed
position, interior visible)". If it is not, report
whether the gripper was still holding the handle at the end."

