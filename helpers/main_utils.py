import traceback
import math 
import os
import re
import sys
import tempfile
import numpy as np
import common_utils
from tracking import monitors as tracking_monitors
from touch.grasp_check import plan_grasp
from config import OK, PROGRESS, WARNING, FAIL, ENDC, FINGER_PAD_HALF_WIDTH


def _touch_recovery():
    from touch import recovery

    return recovery

def _face_normal_from_touches(p1, p2, outward_hint):
    from touch.face_normal import face_normal_from_touches
    n = face_normal_from_touches(p1, p2, outward_hint)
    print(f"face_normal_from_touches: {n}")
    return n


def _plan_grasp(jaw_points, *, require_feature_clearance=False, **kwargs):
    if require_feature_clearance:
        kwargs.setdefault("feature_clearance_m", FINGER_PAD_HALF_WIDTH)
    return plan_grasp(jaw_points, **kwargs)


def _estimate_opening(logger):
    from touch.opening_estimate import estimate_opening, format_estimate

    def estimate_opening_logged(candidates, edge_candidates=None, axis=(1, 0, 0), **kw):
        est = estimate_opening(candidates, edge_candidates=edge_candidates, axis=axis, **kw)
        text = format_estimate(est)
        logger.info(PROGRESS + "[opening] " + text + ENDC)
        print(text)
        return est

    return estimate_opening_logged


def get_exec_locals(api, logger):
    """Returns the local variables dictionary for the exec environment."""
    # Assuming math and numpy (as np) are imported globally in main.py
    return {
        "detect_object": api.detect_object,
        "get_grasp_poses": api.get_grasp_poses,
        "visualize_grasp_pose": api.visualize_grasp_pose,
        "execute_trajectory": api.execute_trajectory,
        "track_objects": api.track_objects,
        # Built-in invariants the model can pass to track_objects without importing them.
        "attached_to_gripper": tracking_monitors.attached_to_gripper,
        "object_not_lost": tracking_monitors.object_not_lost,
        "stays_within": tracking_monitors.stays_within,
        "moved_at_least": tracking_monitors.moved_at_least,
        "combine": tracking_monitors.combine,
        "open_gripper": api.open_gripper,
        "close_gripper": api.close_gripper,
        "task_completed": api.task_completed,
        "generate_linear_trajectory": api.generate_linear_trajectory,
        # Top-down poses stay plain `[x, y, z, rotation]` lists - no helper, because the
        # prompt's own worked examples bind the name `grasp_pose` to a list. Only the side
        # approach gets a builder, and only a loaded SKILL tells the model it exists.
        "side_grasp_pose": common_utils.side_grasp_pose,
        # Tilt-to-pour pose for a held object; documented only by the pour skill.
        "pour_pose": common_utils.pour_pose,
        # Force-feedback insertion of a held part; documented only by the touch skill.
        "insert_with_touch": api.insert_with_touch,
        "scan_opening": api.scan_opening,
        "inspect_views": api.inspect_views,
        "watch_target": api.watch_target,
        "seat_scanned_opening": api.seat_scanned_opening,
        # Force-guarded move (stop on contact); documented by the touch skills.
        "move_until_contact": api.move_until_contact,
        "get_grasp_info": api.get_grasp_info,
        "plan_grasp": _plan_grasp,
        "check_grasp": api.check_grasp,
        "verify_grasp": api.verify_grasp,
        # Wrist-camera pointing -> 3D candidates; documented only by the touch skill.
        "locate_with_wrist_camera": api.locate_with_wrist_camera,
        "fingertip_to_command_pose": api.fingertip_to_command_pose,
        "focus_wrist_camera": api.focus_wrist_camera,
        # Robust aggregation of those candidates (median height, outlier rejection); touch skill.
        "estimate_opening": _estimate_opening(logger),
        # Force-feedback pull / open of a grasped handle; documented only by the touch-pull skill.
        "pull_with_touch": api.pull_with_touch,
        # Opt-in contact guard + guarded pull with real-time correction; documented in main_prompt.
        "guard_motion": api.guard_motion,
        "guarded_pull": api.guarded_pull,
        "estimate_door_plane": api.estimate_door_plane,
        "measure_door_angle": api.measure_door_angle,
        "grasp_door_lever": api.grasp_door_lever,
        "open_door": api.open_door,
        "probe_door_hinge": api.probe_door_hinge,
        "find_hinge_from_depth": api.find_hinge_from_depth,
        # Outward normal of a vertical device face from head depth (insertion axis = -normal); touch skill.
        "estimate_face_normal": api.estimate_face_normal,
        "face_normal_from_touches": _face_normal_from_touches,
        # Proprioception (EE pose, finger width / holding); named by the touch skills.
        "get_robot_state": api.get_robot_state,
        "gripper_holding": api.gripper_holding,
        "open_with_touch": lambda *a, **k: _touch_recovery().open_with_touch(api, *a, **k),
        "api": api,
        "math": math,
        "np": np,
        "logger" : logger,
    }

def execute_blocks_from_log(log_path, api, logger):
    """
    Reads a log file, extracts all python blocks, cleans out log prefixes, 
    and executes them sequentially.
    """
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        logger.error(FAIL + f"Failed to read replay log file '{log_path}': {e}" + ENDC)
        return

    # Only consider content after the first 'assistant:' occurrence
    assistant_marker = content.find('assistant:')
    content_after_assistant = content[assistant_marker:] if assistant_marker != -1 else ""

    # Extract all content between ```python and ```
    pattern = re.compile(r'```python(.*?)```', re.DOTALL)
    raw_blocks = pattern.findall(content_after_assistant)

    if not raw_blocks:
        logger.info(WARNING + "No python blocks found in the provided log file." + ENDC)
        return

    logger.info(PROGRESS + f"Found {len(raw_blocks)} python block(s) to replay." + ENDC)

    # Set up the execution environment locals exactly like the main loop
    exec_locals = get_exec_locals(api, logger)
    # Combine globals and our custom locals into a single environment
    exec_env = globals().copy()
    exec_env.update(exec_locals)
    # Optional: Log prefix pattern to clean up lines like "16/06 01:11 | INFO      | "
    log_prefix_pattern = re.compile(r'^\d{2}/\d{2} \d{2}:\d{2} \| \w+\s+\| ')

    for i, block in enumerate(raw_blocks, start=1):
        logger.info(PROGRESS + f"--- Executing Block {i}/{len(raw_blocks)} ---" + ENDC)
        
        # Clean the block: remove log prefixes from the start of any line
        cleaned_lines = []
        for line in block.split('\n'):
            clean_line = log_prefix_pattern.sub('', line)
            cleaned_lines.append(clean_line)
        
        code = '\n'.join(cleaned_lines).strip()
        
        if not code:
            continue
            
        # 1. Write the code to a physical temporary file so pdb can read it
        fd, temp_path = tempfile.mkstemp(prefix=f"replay_block_{i}_", suffix=".py", text=True)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(code)
            
        try:
            # Combine globals and locals
            exec_env = globals().copy()
            exec_env.update(exec_locals)
            
            # 2. Compile the code and associate it with the real file path!
            compiled_code = compile(code, temp_path, 'exec')
            
            # 3. Execute the compiled code
            exec(compiled_code, exec_env)
            
        except Exception as e:
            error_message = traceback.format_exc()
            logger.error(FAIL + f"Error executing block {i}:\n{error_message}" + ENDC)
            logger.info(WARNING + "Halting replay due to execution error." + ENDC)
            break
        finally:
            # 4. Clean up the temporary file (optional: comment this out if you want to inspect them)
            try:
                os.remove(temp_path)
            except Exception:
                pass
            
    logger.info(OK + "Finished replaying log blocks!" + ENDC)


def learn_from_past_trajs(client, args, coords_section, logger):
    """Learn improved in-context examples from past trajectory logs via LLM.

    Reads past trajectories from the file given in args.learn_from_trajs,
    fills in the LEARN_IN_CONTEXT_PROMPT placeholders, optionally appends an
    interactive user prompt, calls the LLM, and returns.  Caller should exit
    after this function returns (no regular agent flow).
    """
    import models
    from prompts.learn_in_context_examples_from_past_attempts import LEARN_IN_CONTEXT_PROMPT

    # Read past trajectories file
    try:
        with open(args.learn_from_trajs, "r", encoding="utf-8") as f:
            past_trajs = f.read()
    except Exception as e:
        logger.error(FAIL + f"Failed to read --learn-from-trajs file '{args.learn_from_trajs}': {e}" + ENDC)
        return
    
    # Fill in prompt placeholders
    prompt = LEARN_IN_CONTEXT_PROMPT \
        .replace("[INSERT PAST TRAJS]", past_trajs) \
        .replace("[INSERT 3D COORDINATES PROMPT SECTION]", coords_section)        

    # Optional additional user instructions appended interactively
    extra = input("Additional instructions (press Enter to skip): ").strip()
    if extra:
        prompt = prompt + "\n" + extra

    # Call LLM
    messages = []
    logger.info(PROGRESS + "Calling LLM to learn in-context examples from past trajectories..." + ENDC)
    messages = models._call_llm_provider_wrapper(
        client, args.language_model, prompt, messages,
        role="user",
        options={
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
        },
    )
    logger.info(OK + "Finished learning from past trajectories!" + ENDC)
    # Print the last assistant response
    last = next((m["content"] for m in reversed(messages) if m.get("role") == "assistant"), None)
    if last:
        print(last)