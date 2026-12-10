"""Per-(sub)task mutable state for the robot agent.

The long-lived `API` owns hardware/model/connection handles and the continuous
trajectory image counter. Everything that must be *fresh per subtask* lives here,
so each subtask gets an independent conversation, attempt counter, review outcome
and segmentation bookkeeping while the physical robot/sim state and continuous
`trajectory_step` numbering (held on API) carry over between subtasks.
"""
import uuid


class TaskState:
    def __init__(self, command=None, max_attempts=None, start_trajectory_step=1):
        # Identity / config for this task
        self.command = command
        self.max_attempts = max_attempts

        # Conversation for this task
        self.conversation_messages = []
        # Logical id of this task's conversation, kept distinct from the planner's
        # (they interleave). Providers that hold conversation state outside the
        # messages list - the Copilot CLI, which replays turns into a `copilot`
        # session - use it to keep the two conversations in separate sessions.
        self.conversation_key = f"task-{uuid.uuid4().hex[:8]}"

        # Attempt bookkeeping
        self.attempt_number = 0
        # First trajectory image index of the current attempt (VLM review frame sampling)
        self.start_attempt_trajectory_step = start_trajectory_step
        # First trajectory step of the whole subtask (displacement snapshots only before any motion)
        self.start_trajectory_step = start_trajectory_step

        # Namespace the LLM's ```python blocks run in. It is the exec() globals dict itself
        # (module globals + injected tool handles + whatever the LLM defined), reused across
        # this task's turns so a value computed in an earlier response stays usable with
        # ordinary Python semantics. Lifetime is ONE ATTEMPT: execute_python_blocks() clears
        # it whenever attempt_number moves on (a retry starts a brand-new conversation, so
        # its namespace must start empty too), and every subtask gets a fresh TaskState.
        self.exec_env = {}
        # attempt_number the above dict belongs to; drives that clear-on-new-attempt check.
        self.exec_env_attempt = 0

        # Terminal flags
        self.completed_task = False
        self.failed_task = False

        # Review outcome
        self.review_succeeded = False
        self.review_reason = ""
        self.review_improvement_steps = ""
        self.accepted_without_review = False
        self.require_insertion_grasp = False
        # Measured pull bookkeeping (helpers.pull_proprio): pull directions of earlier
        # attempts whose held part did not move, and the direction hint for the next retry.
        self.failed_pull_dirs = []
        self.retry_direction_hint = None
        # Per-attempt trajectory clips (head, wrist mp4) built by task_completed() and
        # attached to the reviewer when the review model supports video input.
        self.review_clips = []

        # Perception / trajectory bookkeeping for this task
        self.segmentation_texts = []
        self.segmentation_count = 0
        self.trajectory_length = 0
        # helpers.object_displacement: first-detection snapshot per label (head RGB-D + mask)
        # and the previous attempt's verdict per label ("left_place" before a retry).
        self.displacement_snaps = {}
        self.displacement_prev = {}
        # insert_with_touch / pull_with_touch results ({"kind", "step", "result"}) -> reviewer
        self.touch_results = []

        # Scene analysis (perception VLM) this task started from, plus the exact head
        # image it was computed from. Shown to the reviewer VLM so it knows the
        # start-of-attempt scene, separately from the trajectory frames.
        self.scene_analysis = ""
        self.scene_analysis_image_path = None

        # Lazily-loaded skills for this task (skill_registry.SkillSession). Holds the
        # scope-filtered index shown in the prompt plus the bodies loaded so far, which
        # are re-injected when a retry attempt rebuilds the conversation from scratch.
        self.skills = None

    def title(self, max_len=90):
        """Short single-line task name for log lines."""
        text = " ".join(str(self.command or "(no task)").split())
        return text if len(text) <= max_len else text[:max_len - 3] + "..."
