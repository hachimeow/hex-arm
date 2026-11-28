use crate::{Result, invalid};
use std::time::{Duration, Instant};

/// Source of movement intent during hand guiding. Torque is measured externally
/// in physical joint N·m, positive in the model joint's positive direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandGuidingSource {
    EncoderMotion,
    ExternalTorque,
}

/// Parameters for a single bounded application of the drive's calibrated
/// breakaway torque. Velocities and positions are output-joint SI quantities.
#[derive(Debug, Clone, Copy)]
pub struct FrictionOptions {
    /// Fraction of the calibrated static torque, from zero through one.
    pub scale: f64,
    /// Minimum reference or hand-guided encoder velocity indicating intent.
    pub velocity_deadband_rad_s: f64,
    /// Measured speed at which breakaway assistance has finished.
    pub movement_velocity_rad_s: f64,
    /// Minimum tracking error or hand-guided encoder displacement indicating intent.
    pub position_deadband_rad: f64,
    /// Time to ramp from zero to full assistance.
    pub ramp_time: Duration,
    /// Maximum duration of one attempt, including its ramps.
    pub max_assist_time: Duration,
    /// Minimum magnitude of signed external joint torque indicating intent.
    pub external_torque_deadband_nm: f64,
    /// Maximum age of the external sensor sample at the servo tick.
    pub external_torque_max_age: Duration,
}

impl Default for FrictionOptions {
    fn default() -> Self {
        Self {
            scale: 0.25,
            velocity_deadband_rad_s: 0.01,
            movement_velocity_rad_s: 0.05,
            position_deadband_rad: 0.003,
            ramp_time: Duration::from_millis(30),
            max_assist_time: Duration::from_millis(200),
            external_torque_deadband_nm: 0.1,
            external_torque_max_age: Duration::from_millis(50),
        }
    }
}

impl FrictionOptions {
    pub(super) fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.scale)
            || !self.velocity_deadband_rad_s.is_finite()
            || self.velocity_deadband_rad_s <= 0.
            || !self.movement_velocity_rad_s.is_finite()
            || self.movement_velocity_rad_s <= self.velocity_deadband_rad_s
            || !self.position_deadband_rad.is_finite()
            || self.position_deadband_rad <= 0.
            || self.ramp_time.is_zero()
            || self.ramp_time > self.max_assist_time
            || !self.external_torque_deadband_nm.is_finite()
            || self.external_torque_deadband_nm <= 0.
            || self.external_torque_max_age.is_zero()
        {
            return Err(invalid("invalid breakaway friction parameters"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum FrictionIntent {
    Trajectory {
        reference_velocity_rad_s: f64,
        position_error_rad: f64,
    },
    EncoderMotion,
    ExternalTorque {
        torque_nm: f64,
        sampled_at: Instant,
    },
}

#[derive(Debug, Clone, Copy, Default)]
enum Attempt {
    #[default]
    Idle,
    Assisting {
        direction: i8,
        since: Instant,
    },
    Finished(i8),
}

fn direction(value: f64, deadband: f64) -> i8 {
    if value > deadband {
        1
    } else if value < -deadband {
        -1
    } else {
        0
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct AxisFriction {
    attempt: Attempt,
    last_feedback: Option<(u64, f64)>,
    encoder_direction: i8,
    encoder_origin: f64,
    encoder_samples: u8,
    encoder_reached_motion_speed: bool,
    last_amplitude: f64,
}

impl AxisFriction {
    pub(super) fn feedback_interrupted(&mut self) {
        self.finish_attempt();
        self.last_feedback = None;
        self.encoder_direction = 0;
        self.encoder_samples = 0;
        self.encoder_reached_motion_speed = false;
    }

    fn finish_attempt(&mut self) {
        if let Attempt::Assisting { direction, .. } = self.attempt {
            self.attempt = Attempt::Finished(direction);
        }
        self.last_amplitude = 0.;
    }

    fn encoder_intent(
        &mut self,
        options: &FrictionOptions,
        fresh: bool,
        previous_position: f64,
        position_rad: f64,
        velocity: f64,
    ) -> (i8, bool) {
        if fresh {
            let from_speed = direction(velocity, options.velocity_deadband_rad_s);
            let travelled = direction(position_rad - previous_position, 0.);
            let observed = if travelled == from_speed {
                from_speed
            } else {
                0
            };
            if observed != self.encoder_direction {
                self.encoder_origin = previous_position;
                self.encoder_direction = observed;
                self.encoder_samples = 0;
                self.encoder_reached_motion_speed = false;
            }
            if observed != 0 || from_speed == 0 {
                self.encoder_samples = self.encoder_samples.saturating_add(1);
            } else {
                self.encoder_samples = 0;
            }
            if observed != 0 && velocity.abs() >= options.movement_velocity_rad_s {
                self.encoder_reached_motion_speed = true;
            }
        }
        let displacement = f64::from(self.encoder_direction) * (position_rad - self.encoder_origin);
        (
            self.encoder_direction,
            self.encoder_samples >= 2 && displacement > options.position_deadband_rad,
        )
    }

    /// Returns the signed fraction of the static torque in joint coordinates.
    /// Only a new TPDO1 can start an attempt or increase its assistance.
    pub(super) fn update(
        &mut self,
        options: &FrictionOptions,
        intent: FrictionIntent,
        now: Instant,
        generation: u64,
        position_rad: f64,
        velocity_rad_s: Option<f64>,
    ) -> f64 {
        let Some(velocity) = velocity_rad_s.filter(|v| v.is_finite() && position_rad.is_finite())
        else {
            self.feedback_interrupted();
            return 0.;
        };
        let fresh = self
            .last_feedback
            .is_none_or(|(last, _)| last != generation);
        let previous_position = self.last_feedback.map_or(position_rad, |(_, q)| q);
        if fresh {
            self.last_feedback = Some((generation, position_rad));
        }
        let (dir, confirmed) = match intent {
            FrictionIntent::Trajectory {
                reference_velocity_rad_s,
                position_error_rad,
            } => {
                if !reference_velocity_rad_s.is_finite() || !position_error_rad.is_finite() {
                    (0, false)
                } else {
                    let requested =
                        direction(reference_velocity_rad_s, options.velocity_deadband_rad_s);
                    let ahead = direction(position_error_rad, options.position_deadband_rad);
                    (requested, requested != 0 && requested == ahead)
                }
            }
            FrictionIntent::EncoderMotion => {
                self.encoder_intent(options, fresh, previous_position, position_rad, velocity)
            }
            FrictionIntent::ExternalTorque {
                torque_nm,
                sampled_at,
            } => {
                if torque_nm.is_finite()
                    && now
                        .checked_duration_since(sampled_at)
                        .is_some_and(|age| age <= options.external_torque_max_age)
                {
                    let from_torque = direction(torque_nm, options.external_torque_deadband_nm);
                    (from_torque, from_torque != 0)
                } else {
                    // Only a sensor reading can confirm release or reversal.
                    self.finish_attempt();
                    return 0.;
                }
            }
        };

        if dir == 0 {
            // A trajectory retains its spent attempt through zero velocity or
            // tracking error. A new trajectory explicitly resets this state.
            self.finish_attempt();
            if matches!(intent, FrictionIntent::ExternalTorque { .. })
                || (matches!(intent, FrictionIntent::EncoderMotion) && self.encoder_samples >= 2)
            {
                self.attempt = Attempt::Idle;
            }
            return 0.;
        }

        if matches!(intent, FrictionIntent::EncoderMotion) && !confirmed {
            self.finish_attempt();
            return 0.;
        }
        if matches!(self.attempt, Attempt::Assisting { direction: d, .. } | Attempt::Finished(d) if d != dir)
        {
            if !confirmed {
                self.finish_attempt();
                return 0.;
            }
            self.attempt = Attempt::Idle;
            self.last_amplitude = 0.;
        }
        let along_intent = f64::from(dir) * velocity;
        if along_intent >= options.movement_velocity_rad_s
            || (matches!(intent, FrictionIntent::EncoderMotion)
                && self.encoder_reached_motion_speed)
        {
            self.attempt = Attempt::Finished(dir);
        }
        if matches!(self.attempt, Attempt::Finished(d) if d == dir) {
            return 0.;
        }
        // An opposing command during deceleration can start its new attempt
        // when the joint has slowed into the velocity deadband.
        if !confirmed || along_intent < -options.velocity_deadband_rad_s {
            self.finish_attempt();
            return 0.;
        }

        let since = match self.attempt {
            Attempt::Assisting { direction, since } if direction == dir => since,
            _ if fresh => {
                self.attempt = Attempt::Assisting {
                    direction: dir,
                    since: now,
                };
                self.last_amplitude = 0.;
                now
            }
            _ => {
                self.attempt = Attempt::Idle;
                self.last_amplitude = 0.;
                return 0.;
            }
        };
        let elapsed = now.saturating_duration_since(since);
        if elapsed >= options.max_assist_time {
            self.attempt = Attempt::Finished(dir);
            return 0.;
        }
        let remaining = options.max_assist_time - elapsed;
        let envelope =
            (elapsed.min(remaining).as_secs_f64() / options.ramp_time.as_secs_f64()).min(1.);
        let speed_weight = ((options.movement_velocity_rad_s - velocity.abs())
            / (options.movement_velocity_rad_s - options.velocity_deadband_rad_s))
            .clamp(0., 1.);
        let amplitude = options.scale * envelope * speed_weight;
        self.last_amplitude = if fresh {
            amplitude
        } else {
            self.last_amplitude.min(amplitude)
        };
        f64::from(dir) * self.last_amplitude
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ticks {
        axis: AxisFriction,
        options: FrictionOptions,
        start: Instant,
    }

    impl Ticks {
        fn new() -> Self {
            Self {
                axis: AxisFriction::default(),
                options: FrictionOptions::default(),
                start: Instant::now(),
            }
        }

        fn tick(
            &mut self,
            ms: u64,
            generation: u64,
            q: f64,
            v: Option<f64>,
            intent: FrictionIntent,
        ) -> f64 {
            self.axis.update(
                &self.options,
                intent,
                self.start + Duration::from_millis(ms),
                generation,
                q,
                v,
            )
        }
    }

    fn trajectory(speed: f64, error: f64) -> FrictionIntent {
        FrictionIntent::Trajectory {
            reference_velocity_rad_s: speed,
            position_error_rad: error,
        }
    }

    #[test]
    fn reversal_without_matching_error_keeps_original_direction_spent() {
        let mut run = Ticks::new();
        let forward = trajectory(0.1, 0.02);
        assert_eq!(run.tick(0, 1, 0., Some(0.), forward), 0.);
        assert!(run.tick(30, 2, 0., Some(0.), forward) > 0.);
        assert_eq!(run.tick(200, 3, 0., Some(0.), forward), 0.);
        let unconfirmed = trajectory(-0.1, 0.02);
        assert_eq!(run.tick(210, 4, 0., Some(-0.05), unconfirmed), 0.);
        assert_eq!(run.tick(220, 5, 0., Some(0.), forward), 0.);
        assert_eq!(run.tick(250, 6, 0., Some(0.), forward), 0.);
        let reverse = trajectory(-0.1, -0.02);
        assert_eq!(run.tick(260, 7, 0., Some(0.), reverse), 0.);
        assert!(run.tick(290, 8, 0., Some(0.), reverse) < 0.);
    }

    #[test]
    fn same_stalled_command_times_out_once_even_when_feedback_repeats() {
        let mut run = Ticks::new();
        let intent = trajectory(0.1, 0.01);
        assert_eq!(run.tick(0, 1, 0., Some(0.), intent), 0.);
        assert_eq!(run.tick(20, 1, 0., Some(0.), intent), 0.);
        let fraction = run.tick(21, 2, 0., Some(0.), intent);
        assert!(fraction > 0. && fraction < run.options.scale);
        assert_eq!(run.tick(40, 2, 0., Some(0.), intent), fraction);
        assert_eq!(run.tick(41, 3, 0., Some(0.), intent), run.options.scale);
        assert!(run.tick(190, 3, 0., Some(0.), intent) < fraction);
        assert_eq!(run.tick(200, 3, 0., Some(0.), intent), 0.);
        assert_eq!(run.tick(300, 4, 0., Some(0.), intent), 0.);
        assert_eq!(run.tick(350, 5, 0., Some(0.), intent), 0.);
        // A new command with the opposite sign can start its own attempt.
        let reverse = trajectory(-0.2, -0.01);
        assert_eq!(run.tick(351, 6, 0., Some(0.), reverse), 0.);
        assert!(run.tick(360, 7, 0., Some(0.), reverse) < 0.);
    }

    #[test]
    fn movement_finishes_attempt_until_new_trajectory_or_reversal() {
        let mut run = Ticks::new();
        let intent = trajectory(0.1, 0.01);
        assert_eq!(run.tick(0, 1, 0., Some(0.), intent), 0.);
        let slow = run.tick(10, 2, 0., Some(0.01), intent);
        let fast = run.tick(11, 3, 0., Some(0.04), intent);
        assert!(fast > 0. && fast < slow);
        assert_eq!(run.tick(12, 4, 0., Some(0.05), intent), 0.);
        assert_eq!(run.tick(100, 5, 0., Some(0.), intent), 0.);
        assert_eq!(run.tick(101, 5, 0., Some(0.), trajectory(0., 0.)), 0.);
        assert_eq!(run.tick(102, 6, 0., Some(0.), intent), 0.);
        assert_eq!(run.tick(108, 7, 0., Some(0.), intent), 0.);
        run.axis = AxisFriction::default();
        assert_eq!(run.tick(109, 8, 0., Some(-0.03), intent), 0.);
        assert_eq!(run.tick(110, 9, 0., Some(-0.005), intent), 0.);
        assert!(run.tick(115, 10, 0., Some(0.), intent) > 0.);
    }

    #[test]
    fn trajectory_requires_velocity_and_position_error_in_the_same_direction() {
        let mut run = Ticks::new();
        for (i, intent) in [
            trajectory(0., 0.1),
            trajectory(0.1, 0.),
            trajectory(0.1, -0.1),
            trajectory(-0.1, 0.1),
            trajectory(0.005, 0.1),
            trajectory(0.1, 0.002),
        ]
        .into_iter()
        .enumerate()
        {
            let generation = i as u64 * 2;
            assert_eq!(
                run.tick(generation * 10, generation, 0., Some(0.), intent),
                0.
            );
            assert_eq!(
                run.tick((generation + 1) * 10, generation + 1, 0., Some(0.), intent),
                0.
            );
        }
        let lag = trajectory(0.1, 0.02);
        assert_eq!(run.tick(125, 13, 0., Some(0.), lag), 0.);
        assert!(run.tick(150, 14, 0., Some(0.), lag) > 0.);
        // Losing the tracking error immediately cuts the effort and consumes the attempt.
        assert_eq!(run.tick(151, 14, 0., Some(0.), trajectory(0.1, 0.)), 0.);
        assert_eq!(run.tick(156, 15, 0., Some(0.), lag), 0.);
        assert_eq!(run.tick(180, 16, 0., Some(0.), lag), 0.);
    }

    #[test]
    fn interrupted_feedback_preserves_spent_trajectory_direction() {
        let mut run = Ticks::new();
        let intent = trajectory(0.1, 0.02);
        assert_eq!(run.tick(0, 1, 0., Some(0.), intent), 0.);
        assert!(run.tick(30, 2, 0., Some(0.), intent) > 0.);
        run.axis.feedback_interrupted();
        assert_eq!(run.tick(40, 3, 0., None, intent), 0.);
        assert_eq!(run.tick(50, 4, 0., Some(0.), intent), 0.);
        assert_eq!(run.tick(80, 5, 0., Some(0.), intent), 0.);
        let reverse = trajectory(-0.1, -0.02);
        assert_eq!(run.tick(90, 6, 0., Some(0.), reverse), 0.);
        assert!(run.tick(110, 7, 0., Some(0.), reverse) < 0.);
    }

    #[test]
    fn encoder_requires_displacement_and_remeasures_it_on_reversal() {
        let mut run = Ticks::new();
        let intent = FrictionIntent::EncoderMotion;
        assert_eq!(run.tick(0, 1, 1., Some(0.), intent), 0.);
        assert_eq!(run.tick(20, 2, 1.001, Some(0.03), intent), 0.);
        assert_eq!(run.tick(100, 3, 1.004, Some(0.03), intent), 0.);
        assert!(run.tick(130, 4, 1.005, Some(0.03), intent) > 0.);
        assert_eq!(run.tick(160, 5, 1.004, Some(-0.03), intent), 0.);
        assert_eq!(run.tick(260, 6, 1., Some(-0.03), intent), 0.);
        assert!(run.tick(290, 7, 0.999, Some(-0.03), intent) < 0.);
        assert_eq!(run.tick(300, 8, 0.999, Some(0.), intent), 0.);
    }

    #[test]
    fn encoder_requires_two_distinct_frames_in_one_direction() {
        let mut run = Ticks::new();
        let intent = FrictionIntent::EncoderMotion;
        assert_eq!(run.tick(0, 1, 0., Some(0.), intent), 0.);
        for frame in 2..10 {
            let (position, speed) = if frame % 2 == 0 {
                (0.004, 0.04)
            } else {
                (0., -0.04)
            };
            assert_eq!(
                run.tick(frame * 100, frame, position, Some(speed), intent),
                0.
            );
            assert_eq!(
                run.tick(frame * 100 + 30, frame, position, Some(speed), intent),
                0.
            );
        }
    }

    #[test]
    fn interrupted_torque_samples_cannot_rearm_a_sustained_push() {
        let mut run = Ticks::new();
        let start = run.start;
        let sensor = |ms, torque_nm| FrictionIntent::ExternalTorque {
            torque_nm,
            sampled_at: start + Duration::from_millis(ms),
        };
        assert_eq!(run.tick(0, 1, 0., Some(0.), sensor(0, 1.)), 0.);
        assert!(run.tick(30, 2, 0., Some(0.), sensor(0, 1.)) > 0.);
        assert_eq!(run.tick(51, 2, 0., Some(0.), sensor(0, 1.)), 0.);
        assert_eq!(run.tick(60, 3, 0., Some(0.), sensor(60, 1.)), 0.);
        assert_eq!(run.tick(90, 4, 0., Some(0.), sensor(60, 1.)), 0.);
        assert_eq!(run.tick(120, 5, 0., Some(0.), sensor(120, f64::NAN)), 0.);
        assert_eq!(run.tick(121, 6, 0., Some(0.), sensor(121, 1.)), 0.);
        assert_eq!(run.tick(150, 7, 0., Some(0.), sensor(121, 1.)), 0.);
        assert_eq!(run.tick(151, 7, 0., Some(0.), sensor(151, 0.)), 0.);
        assert_eq!(run.tick(160, 8, 0., Some(0.), sensor(160, 1.)), 0.);
        assert!(run.tick(190, 9, 0., Some(0.), sensor(160, 1.)) > 0.);
    }

    #[test]
    fn external_torque_must_be_recent_and_can_be_released_between_encoder_frames() {
        let mut run = Ticks::new();
        let start = run.start;
        let external = |ms, torque_nm| FrictionIntent::ExternalTorque {
            torque_nm,
            sampled_at: start + Duration::from_millis(ms),
        };
        assert_eq!(run.tick(0, 1, 0., Some(0.), external(4, 1.)), 0.);
        assert_eq!(run.tick(4, 2, 0., Some(0.), external(4, 1.)), 0.);
        assert!(run.tick(30, 3, 0., Some(0.), external(4, 1.)) > 0.);
        assert_eq!(run.tick(55, 3, 0., Some(0.), external(4, 1.)), 0.);
        assert_eq!(run.tick(56, 4, 0., Some(0.), external(56, -1.)), 0.);
        assert!(run.tick(68, 5, 0., Some(0.), external(56, -1.)) < 0.);
        assert_eq!(run.tick(69, 5, 0., Some(0.), external(69, 0.)), 0.);
        assert_eq!(run.tick(70, 6, 0., None, external(69, -1.)), 0.);
    }

    #[test]
    fn options_require_finite_scale_and_distinct_speed_thresholds() {
        let defaults = FrictionOptions::default();
        assert!(defaults.validate().is_ok());
        for invalid in [
            FrictionOptions {
                scale: 1.01,
                ..defaults
            },
            FrictionOptions {
                scale: f64::NAN,
                ..defaults
            },
            FrictionOptions {
                movement_velocity_rad_s: defaults.velocity_deadband_rad_s,
                ..defaults
            },
            FrictionOptions {
                ramp_time: Duration::ZERO,
                ..defaults
            },
            FrictionOptions {
                max_assist_time: Duration::ZERO,
                ..defaults
            },
            FrictionOptions {
                external_torque_max_age: Duration::ZERO,
                ..defaults
            },
        ] {
            assert!(invalid.validate().is_err());
        }
    }
}
