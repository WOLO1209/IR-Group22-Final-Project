# Advisory output of the thermal shadow supervisor for ONE comparison mode.
#
# Advisory only: it commands nothing and carries no position, range, identity
# or risk. NO_REQUEST says nothing about clearance. One processed event (a
# finalized thermal frame, a tick, a preview or a session start) produces one
# message per mode that has a result, all with the same session and
# event_sequence. Score FINALIZED and TICK messages only; PROVISIONAL messages
# are previews that never vote and never start an episode.
#
# All *_ns times are integer ROS (simulation) nanoseconds. Zero is a valid
# time; a value is meaningful only when its has_* flag is true.

# stamp: the decision time (same instant as decision_time_ns). frame_id: ''.
std_msgs/Header header

uint8 EVENT_SESSION_START=1  # new session (startup or reset): initial no-evidence advice
uint8 EVENT_FINALIZED=2      # one finalized thermal observation (a decision opportunity)
uint8 EVENT_TICK=3           # time passed or odometry arrived; never votes or promotes
uint8 EVENT_PROVISIONAL=4    # PREVIEW ONLY of a frame still waiting for its rays
uint8 event_kind

# session: increases at every reset (backward ROS time, clock-source change);
# the first session of a node is 1. event_sequence: increases by one for every
# processed event of the node, published or not (ticks that change nothing are
# not published, see the supervisor). previous_published_sequence: the
# event_sequence of the previous published event (0 for none), so a gap that
# is not explained by it is message loss. event_message_count: how many
# messages (modes) this event published.
uint32 session
uint64 event_sequence
uint64 previous_published_sequence
uint8 event_message_count

# Comparison mode and the policy's decision, using the policy's enum values.
string MODE_DETECTION="detection"
string MODE_MOTION="motion"
string MODE_MOTION_DIRECTION="motion_direction"
string mode

int64 decision_time_ns
# Latest accepted acquisition time behind this advice.
bool has_source_time
int64 source_time_ns
# First decision time at which this advice no longer holds unless renewed by
# a later message. Consumers must honour it however long the next message takes.
bool has_expiry
int64 expires_at_ns

string EVIDENCE_NONE="none"
string EVIDENCE_FRESH_EMPTY="fresh_empty"
string EVIDENCE_FRESH_POSITIVE="fresh_positive"
string EVIDENCE_STALE="stale"
string evidence

string RECOMMENDATION_NO_REQUEST="no_request"
string RECOMMENDATION_MONITOR="monitor"
string RECOMMENDATION_REQUEST_REASSESSMENT="request_reassessment"
string recommendation

# hazard_awareness Reason values, in the policy's reporting order, e.g.
# "off_axis", "motion_stopped", "persistence_pending", "request_ended".
string[] reasons

# True only on the message that entered REQUEST_REASSESSMENT.
bool episode_onset
# Representative region: a position in the source frame only, not an identity.
bool has_region_index
uint32 region_index

# Event inputs, identical for every mode of the event.
# frame_time_ns: acquisition stamp of the observation that was finalized or
# previewed (FINALIZED and PROVISIONAL only).
bool has_frame_time
int64 frame_time_ns
# FINALIZED only: "matched", "empty", "no_rays" (join deadline passed),
# "rays_inconsistent", "ambiguous" (conflicting duplicate input) or
# "capacity" (finalized early, without rays, under buffer pressure).
string join_outcome
# Header stamps of the odometry samples given to the policy.
bool has_acquisition_motion_time
int64 acquisition_motion_time_ns
bool has_decision_motion_time
int64 decision_motion_time_ns
