# INPUT: [INSERT USER COMMAND TASK]
#
# Perception/vision prompt run by a dedicated perception VLM (--planner-perception-vlm) on the
# head-camera image BEFORE each planner LLM call. Its free-text answer is injected into
# the planner prompt's SCENE ANALYSIS section so the planner reasons over a described
# scene instead of the raw pixels.

SCENE_PERCEPTION_PROMPT = """You are a vision/perception module for a robot arm. You are given the head-camera image of a tabletop scene and the robot's user command. Analyze ONLY what is visible; do not plan robot motions.

User command: "[INSERT USER COMMAND TASK]"

Answer the following, concisely:
1. Describe all objects in this image (identity, rough location, and notable dimensions/orientation where visible).
2. Target object affordance:
   - If the affordance needed to perform the user command (e.g. a handle, lever, lid, knob, opening, grasp point) IS clearly visible, say so explicitly and finish.
   - If it is NOT clearly visible, estimate where the target object and its affordance are likely located, describe that estimate, and list the top objects that may be occluding it (including the robot arm)
   - If the object is small or partially visible and the head image cannot resolve the grasp surfaces, describe the visible region as a coarse wrist-camera search area, not a confirmed grasp point. Distinguish the object's visible part from its support or occluder.
   - Before calling a target part of the image, check that nothing stands in front of it: a shape that covers most of the target, crosses or overhangs its frame/edges, reaches down to the floor in front of it, or is shaded like a curved surface (cylinder) while the target is flat, is a SEPARATE occluding object - name it as such, do not merge it into the target.
3. Collision risks: if the robot arm, on its way to the target object's affordance, may collide with objects in the scene that are not easy to bypass, state them. Otherwise say there are no significant collision risks.
4. Articulated objects: if the target object(s) is has articulated joints - describe them:
   - revolute (rotating) or prismatic ? direction of movement / rotation ? (state confidence: Low/Med/High)
   - hinged door / lid / flap: the hinge is on the edge FARTHEST from the handle (the handle sits near the free, latch edge). State the hinge side only that way ("the edge opposite the handle, i.e. image-left/right"), never from how the frame, posts or edges look - jamb posts and thick edges look like hinges but are not evidence.
   
[INSERT AFFORDANCE POINTING SECTION]"""

# Appended to SCENE_PERCEPTION_PROMPT only when --affordance-points is enabled (default).
# COORDINATES_FORMAT_PLACEHOLDER is replaced at runtime by one of
# config.affordance_coords_format_by_key, selected via the perception VLM's
# ModelInfo.pointing_coords_format (see llm_providers.model_registry).
AFFORDANCE_POINTING_SECTION = """
After the free-text answer above, output a separate block, delimited exactly as:
AFFORDANCE_POINTS:
```json
[{"point": , "label": }, ...]
```
Return up to 4 points for the next action. The label should name the object detected.
  - If the affordance of target object clearly visible --> point to it
  - If only a small portion of the target is visible --> point to that visible portion and label it "coarse wrist target: <object>". Do not suggest precise closure surfaces from this image.
  - Only point to an obstacle as a grasp affordance if the user command requires moving it; otherwise describe the occlusion in words.
  - Never point at objects not clearly visible and no sense in pointing to Robot Arm either

The answer should follow the json format:
[{"point": , "label": }, ...]

COORDINATES_FORMAT_PLACEHOLDER
sort the points in descending quality: the best predicted is the first one, then the next-best ...
"""
